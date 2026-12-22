//! The lineage table: a row for each write, recording what the write wrote and where its data
//! came from. A row is keyed by `write_id`, the id that marks the write's commits and names
//! it in the transaction log, and is committed after the write's data and metadata, so a
//! write that fails leaves none.
//!
//! Feature metadata rows record the `write_id` and `created_at` of the write that created
//! them. Lakes created before these columns existed gain them on their next write; their
//! older rows read them as null.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{
    new_null_array, ArrayRef, AsArray, Int64Array, ListBuilder, StringArray, StringBuilder,
    TimestampMicrosecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use serde_json::{Map, Value};

use crate::error::{Error, Result};
use crate::lake::Lake;
use crate::runtime::block_on;
use crate::store::{now_micros, CreateOptions, StoredTable};
use crate::write::{assemble, backoff, Action, Commits};
use crate::BatchStream;

/// Attempts at appending a lineage row while other writers' appends conflict with it.
const ATTEMPTS: u32 = 10;

/// Columns of a lineage row holding JSON documents that the caller supplies.
const JSON_KEYS: [&str; 6] = [
    "sources",
    "code",
    "run",
    "parameters",
    "tags",
    "environment",
];
/// Columns of a lineage row holding strings that the caller supplies.
const STRING_KEYS: [&str; 3] = ["description", "user", "host"];

fn time(name: &str) -> Field {
    Field::new(
        name,
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        true,
    )
}

fn strings(name: &str) -> Field {
    Field::new(
        name,
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        true,
    )
}

/// Schema of a new lineage table, for a lake whose primary sort key is of type `pk`.
pub(crate) fn schema(pk: &DataType) -> SchemaRef {
    let string = |name| Field::new(name, DataType::Utf8, true);
    let mut fields = vec![
        string("write_id"),
        time("written_at"),
        string("operation"),
        string("signal_type"),
        string("owner"),
        strings("feature_names"),
        strings("table_addrs"),
        Field::new("row_count", DataType::Int64, true),
        Field::new("range_start", pk.clone(), true),
        Field::new("range_end", pk.clone(), true),
        time("knowledge_time"),
        string("description"),
        strings("upstream_snapshots"),
        string("user"),
        string("host"),
        string("inputs"),
    ];
    fields.extend(JSON_KEYS.iter().map(|k| string(k)));
    Arc::new(Schema::new(fields))
}

/// Feature metadata columns that name the write that created a row.
pub(crate) fn stamp_fields() -> [Field; 2] {
    [
        time("created_at"),
        Field::new("write_id", DataType::Utf8, true),
    ]
}

/// The columns of [`stamp_fields`] for `n` rows written by the write marked `write_id`.
pub(crate) fn stamp(n: usize, write_id: &str) -> [(&'static str, ArrayRef); 2] {
    [
        (
            "created_at",
            Arc::new(TimestampMicrosecondArray::from(vec![now_micros(); n]).with_timezone("UTC")),
        ),
        ("write_id", Arc::new(StringArray::from(vec![write_id; n]))),
    ]
}

/// The feature metadata `schema` with [`stamp_fields`] appended where it lacks them, as a
/// lake created before they existed does, or `None` when it has them.
pub(crate) fn stamped_schema(schema: &SchemaRef) -> Option<SchemaRef> {
    let missing: Vec<Field> = stamp_fields()
        .into_iter()
        .filter(|f| schema.field_with_name(f.name()).is_err())
        .collect();
    if missing.is_empty() {
        return None;
    }
    let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    fields.extend(missing);
    Some(Arc::new(Schema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    )))
}

/// An append of feature metadata `columns` (`n` rows) to `table`, stamped with `write_id`, that
/// adds the stamp columns to tables that lack them.
pub(crate) fn metadata_action(
    addr: &str,
    table: Box<dyn StoredTable>,
    mut columns: HashMap<&str, ArrayRef>,
    n: usize,
    write_id: &str,
) -> Result<Action> {
    columns.extend(stamp(n, write_id));
    let current = table.schema();
    match stamped_schema(&current) {
        None => Ok(Action::Append {
            addr: addr.to_string(),
            batch: assemble(&current, columns, n, addr)?,
            table,
        }),
        Some(wider) => Ok(Action::Extend {
            addr: addr.to_string(),
            batch: assemble(&wider, columns, n, addr)?,
            table,
        }),
    }
}

/// Checks `lineage`, the caller's part of a lineage row: a JSON object whose `description`,
/// `user` and `host` are strings, `knowledge_time` microseconds since the Unix epoch,
/// `upstream_snapshots` a list of strings and `sources`, `code`, `run`, `parameters`, `tags`
/// and `environment` any JSON, stored as JSON text. Every key is optional.
pub(crate) fn parse(lineage: Option<&str>) -> Result<Map<String, Value>> {
    let invalid = |why: String| Error::InvalidArgument(format!("lineage {why}"));
    let Some(lineage) = lineage else {
        return Ok(Map::new());
    };
    let Ok(Value::Object(map)) = serde_json::from_str(lineage) else {
        return Err(invalid("must be a JSON object".into()));
    };
    for (key, value) in &map {
        let ok = match key.as_str() {
            k if STRING_KEYS.contains(&k) => value.is_string() || value.is_null(),
            k if JSON_KEYS.contains(&k) => true,
            "knowledge_time" => value.is_i64() || value.is_null(),
            "upstream_snapshots" => value
                .as_array()
                .is_some_and(|items| items.iter().all(Value::is_string)),
            _ => return Err(invalid(format!("has unknown key {key:?}"))),
        };
        if !ok {
            return Err(invalid(format!("has an invalid {key:?}: {value}")));
        }
    }
    Ok(map)
}

/// The facts of a write that its lineage row records.
pub(crate) struct Record {
    pub(crate) operation: &'static str,
    pub(crate) signal_type: Option<String>,
    pub(crate) owner: Option<String>,
    pub(crate) feature_names: Vec<String>,
    pub(crate) table_addrs: Vec<String>,
    pub(crate) row_count: Option<i64>,
    /// The smallest and largest primary sort keys written, as arrays of one row.
    pub(crate) range: Option<(ArrayRef, ArrayRef)>,
    /// The tables and feature versions the write read, as JSON.
    pub(crate) inputs: Option<Value>,
    /// From [`parse`].
    pub(crate) lineage: Map<String, Value>,
}

fn list(values: &[String]) -> ArrayRef {
    let mut builder = ListBuilder::new(StringBuilder::new());
    builder.append_value(values.iter().map(Some));
    Arc::new(builder.finish())
}

impl Record {
    fn columns(self, write_id: &str, pk: &DataType) -> HashMap<&'static str, ArrayRef> {
        let string = |s: Option<&str>| Arc::new(StringArray::from(vec![s])) as ArrayRef;
        let sorted = |mut v: Vec<String>| {
            v.sort();
            v.dedup();
            v
        };
        let (start, end) = self.range.unwrap_or_else(|| {
            let null = new_null_array(pk, 1);
            (null.clone(), null)
        });
        let mut columns: HashMap<&'static str, ArrayRef> = HashMap::from([
            ("write_id", string(Some(write_id))),
            (
                "written_at",
                Arc::new(TimestampMicrosecondArray::from(vec![now_micros()]).with_timezone("UTC"))
                    as ArrayRef,
            ),
            ("operation", string(Some(self.operation))),
            ("signal_type", string(self.signal_type.as_deref())),
            ("owner", string(self.owner.as_deref())),
            ("feature_names", list(&sorted(self.feature_names))),
            ("table_addrs", list(&sorted(self.table_addrs))),
            (
                "row_count",
                Arc::new(Int64Array::from(vec![self.row_count])),
            ),
            ("range_start", start),
            ("range_end", end),
            (
                "inputs",
                string(self.inputs.map(|v| v.to_string()).as_deref()),
            ),
        ]);
        let lineage = self.lineage;
        let text = |key: &str| lineage.get(key).filter(|v| !v.is_null());
        for key in STRING_KEYS {
            columns.insert(key, string(text(key).and_then(Value::as_str)));
        }
        for key in JSON_KEYS {
            columns.insert(key, string(text(key).map(Value::to_string).as_deref()));
        }
        let knowledge = text("knowledge_time").and_then(Value::as_i64);
        columns.insert(
            "knowledge_time",
            Arc::new(TimestampMicrosecondArray::from(vec![knowledge]).with_timezone("UTC")),
        );
        let snapshots: Vec<String> = text("upstream_snapshots")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        columns.insert("upstream_snapshots", list(&snapshots));
        columns
    }
}

impl Lake {
    fn pk_type(&self) -> Result<DataType> {
        Ok(self
            .index_schema
            .field_with_name(&self.options.primary_sort_key)?
            .data_type()
            .clone())
    }

    /// Creates the empty lineage table where it is missing, as in a lake created before it
    /// existed. A write creates it before committing anything, so that the rollback of a
    /// failed write, which leaves created tables in place, undoes its lineage row too.
    pub(crate) async fn ensure_lineage(&self) -> Result<()> {
        let path = &self.options.lineage_path;
        if self.store.open(path).await?.is_some() {
            return Ok(());
        }
        let empty = arrow::array::RecordBatch::new_empty(schema(&self.pk_type()?));
        match self
            .store
            .create(path, empty, &CreateOptions::default())
            .await
        {
            // Another writer may have created it first.
            Err(_) if self.store.open(path).await?.is_some() => Ok(()),
            result => result,
        }
    }

    /// Appends the lineage row of `record`, a write whose commits `commits` marks, retrying
    /// while other writers' appends conflict with it, as the lineage table is append-only.
    /// The commit is counted in `commits`, so that the write's rollback undoes it.
    pub(crate) async fn append_lineage(&self, record: Record, commits: &Commits) -> Result<()> {
        let path = &self.options.lineage_path;
        self.ensure_lineage().await?;
        let columns = record.columns(commits.tag(), &self.pk_type()?);
        let mut attempt = 1;
        loop {
            let table = commits.tagged(self.table(path).await?);
            let read = table.version();
            let batch = assemble(&table.schema(), columns.clone(), 1, path)?;
            match commits.count(path, read, table.append(batch).await) {
                Err(Error::Conflict { .. }) if attempt < ATTEMPTS => {
                    tokio::time::sleep(backoff(attempt)).await;
                    attempt += 1;
                }
                result => return result,
            }
        }
    }

    /// The earliest `written_at` of the lineage table, in microseconds since the Unix epoch,
    /// or `None` when it has no rows.
    pub(crate) async fn first_lineage_write(&self) -> Result<Option<i64>> {
        let batch = self.read_batch(&self.options.lineage_path).await?;
        let Some(written) = batch.column_by_name("written_at") else {
            return Ok(None);
        };
        let written = arrow::compute::cast(written, &DataType::Int64)?;
        Ok(arrow::compute::min(
            written.as_primitive::<arrow::datatypes::Int64Type>(),
        ))
    }

    /// Rows of the lineage table matching `dnf`: none when the lake has no lineage table yet.
    pub fn lineage(&self, dnf: &crate::Dnf) -> Result<BatchStream> {
        block_on(async {
            match self.store.open(&self.options.lineage_path).await? {
                Some(table) => self.scan_table(table, dnf).await,
                None => Ok(BatchStream::from_batches(schema(&self.pk_type()?), vec![])),
            }
        })?
    }

    /// Schema of [`Lake::lineage`].
    pub fn lineage_schema(&self) -> Result<SchemaRef> {
        block_on(async {
            let table = self.store.open(&self.options.lineage_path).await?;
            match table {
                Some(t) => Ok(t.schema()),
                None => Ok(schema(&self.pk_type()?)),
            }
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_accepts_known_keys_and_rejects_others() {
        let ok = r#"{"description": "d", "knowledge_time": 5, "upstream_snapshots": ["s"],
                     "sources": [{"uri": "u"}], "tags": {"a": "b"}, "user": null}"#;
        assert_eq!(parse(Some(ok)).unwrap().len(), 6);
        assert!(parse(None).unwrap().is_empty());
        for bad in [
            "[]",
            "nope",
            r#"{"what": 1}"#,
            r#"{"description": 1}"#,
            r#"{"knowledge_time": "2024"}"#,
            r#"{"upstream_snapshots": [1]}"#,
        ] {
            assert!(
                matches!(parse(Some(bad)), Err(Error::InvalidArgument(_))),
                "{bad}"
            );
        }
    }

    #[test]
    fn stamped_schema_appends_missing_columns_only() {
        let old = Arc::new(Schema::new(vec![Field::new(
            "feature_name",
            DataType::Utf8,
            true,
        )]));
        let wider = stamped_schema(&old).unwrap();
        let names: Vec<&str> = wider.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, ["feature_name", "created_at", "write_id"]);
        assert!(stamped_schema(&wider).is_none());
    }
}
