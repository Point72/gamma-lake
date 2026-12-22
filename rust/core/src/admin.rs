//! Annotations, restore and consolidation.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, PoisonError};

use arrow::array::{
    Array, ArrayRef, AsArray, Int64Array, ListBuilder, RecordBatch, StringArray, StringBuilder,
    TimestampMicrosecondArray, UInt32Array,
};
use arrow::compute::{cast, concat, concat_batches, take_record_batch, unary};
use arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
use arrow::record_batch::RecordBatchReader;
use arrow::row::{RowConverter, SortField};
use futures::{StreamExt, TryStreamExt};

use crate::error::{after, integrity, Error, Result};
use crate::lake::{feature_rows, latest, FeatureRow, Lake, SelectedFeature};
use crate::lineage::{self, Record};
use crate::lock::write_lock;
use crate::predicate::{Dnf, Op, Term};
use crate::runtime::block_on;
use crate::sort::in_key_order;
use crate::store::{now_micros, StoredTable};
use crate::write::{
    assemble, cast_into, commit, coverage_values, new_table_addr, Action, Commits, SignalType,
    RUNTIME_COMPUTED,
};

const COMMENT: &str = "comment";
const TAGS: &str = "tags";

/// Metadata updates per column, as `StoredTable::set_columns_metadata` takes them.
type ColumnUpdates = Vec<(String, HashMap<String, String>)>;

/// A comment and tags for one version of a feature.
///
/// They are stored as the `comment` and `tags` (a JSON list of strings) metadata of the
/// feature's column in its table, so every version stored in that table shares them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Annotation {
    pub feature_name: String,
    /// The table holding the annotated version; `None` for the latest version.
    pub table_addr: Option<String>,
    /// Replaces the stored comment; `None` keeps it.
    pub comment: Option<String>,
    /// Replace the stored tags; `None` keeps them.
    pub tags: Option<Vec<String>>,
}

/// Columns of [`Lake::annotations`].
fn annotations_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("feature_name", DataType::Utf8, false),
        Field::new("table_addr", DataType::Utf8, false),
        Field::new(COMMENT, DataType::Utf8, true),
        tags_field(),
    ]))
}

fn tags_field() -> Field {
    Field::new(
        TAGS,
        DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
        false,
    )
}

/// Whether `row` describes a feature stored in a table: not runtime-computed, with an address.
fn stored(row: &FeatureRow) -> Option<&str> {
    match (&row.table_addr, row.signal_type.as_deref()) {
        (_, Some(RUNTIME_COMPUTED)) => None,
        (Some(addr), _) if addr != "n/a" => Some(addr),
        _ => None,
    }
}

/// The latest row of each of `features`, without repeats, given the [`latest`] rows `best`.
fn latest_rows<'a>(
    rows: &'a [FeatureRow],
    best: &HashMap<String, usize>,
    features: &[&str],
) -> Result<Vec<&'a FeatureRow>> {
    let mut seen = HashSet::new();
    let names: Vec<&str> = features
        .iter()
        .copied()
        .filter(|n| seen.insert(*n))
        .collect();
    let missing: Vec<String> = names
        .iter()
        .filter(|n| !best.contains_key(**n))
        .map(|n| n.to_string())
        .collect();
    if !missing.is_empty() {
        return Err(Error::MissingFeatures(missing));
    }
    Ok(names.iter().map(|n| &rows[best[*n]]).collect())
}

impl Lake {
    /// Sets comments and tags of feature versions.
    ///
    /// Annotations without a comment or tags are skipped. Every annotation is checked before
    /// the first one is stored; a later failure is an [`Error::Write`]. Each annotated table
    /// gets one commit, and annotations of one column are applied in order. When every commit
    /// fails with a conflict, so that none is stored, the annotations are checked and stored
    /// again, as [`Lake::add`] retries a write.
    pub fn annotate(&self, annotations: &[Annotation]) -> Result<()> {
        self.retrying(|| block_on(self.annotate_locked(annotations, vec![], &Commits::default()))?)
    }

    /// [`Lake::annotate`] with the write lock held, after `committed` tables were written,
    /// counting its commits in `commits`.
    pub(crate) async fn annotate_locked(
        &self,
        annotations: &[Annotation],
        mut committed: Vec<String>,
        commits: &Commits,
    ) -> Result<()> {
        let annotations: Vec<&Annotation> = annotations
            .iter()
            .filter(|a| a.comment.is_some() || a.tags.is_some())
            .collect();
        if annotations.is_empty() {
            return Ok(());
        }
        let plan = async {
            let fm = self.read_batch(&self.options.feature_metadata_path).await?;
            let rows = feature_rows(&fm)?;
            let best = latest(&rows);
            let mut missing = vec![];
            // Updates per table and column, in first-appearance order.
            let mut tables: Vec<(String, ColumnUpdates)> = vec![];
            for a in &annotations {
                let name = &a.feature_name;
                let addr = match &a.table_addr {
                    Some(addr) => {
                        if !rows
                            .iter()
                            .any(|r| &r.name == name && r.table_addr.as_ref() == Some(addr))
                        {
                            missing.push(format!("{name} in table {addr}"));
                            continue;
                        }
                        addr.clone()
                    }
                    None => match best.get(name).map(|&i| &rows[i]) {
                        None => {
                            missing.push(name.clone());
                            continue;
                        }
                        Some(row) => stored(row)
                            .ok_or_else(|| {
                                Error::InvalidArgument(format!(
                                    "feature {name:?} is not stored in a table, so it cannot \
                                     be annotated"
                                ))
                            })?
                            .to_string(),
                    },
                };
                let mut update = HashMap::new();
                if let Some(comment) = &a.comment {
                    update.insert(COMMENT.to_string(), comment.clone());
                }
                if let Some(tags) = &a.tags {
                    update.insert(TAGS.to_string(), serde_json::to_string(tags).unwrap());
                }
                let i = match tables.iter().position(|(t, _)| *t == addr) {
                    Some(i) => i,
                    None => {
                        tables.push((addr, vec![]));
                        tables.len() - 1
                    }
                };
                let columns = &mut tables[i].1;
                match columns.iter_mut().find(|(c, _)| c == name) {
                    Some((_, metadata)) => metadata.extend(update),
                    None => columns.push((name.clone(), update)),
                }
            }
            if !missing.is_empty() {
                return Err(Error::MissingFeatures(missing));
            }
            let opens: Vec<_> = tables.iter().map(|(addr, _)| self.table(addr)).collect();
            let opened: Vec<_> = futures::stream::iter(opens)
                .buffered(16)
                .try_collect()
                .await?;
            for ((addr, columns), table) in tables.iter().zip(&opened) {
                let schema = table.schema();
                if let Some((column, _)) = columns
                    .iter()
                    .find(|(c, _)| schema.field_with_name(c).is_err())
                {
                    return Err(Error::InvalidArgument(format!(
                        "table {addr} has no column {column:?}"
                    )));
                }
            }
            Ok(tables.into_iter().zip(opened))
        };
        let opened = match plan.await {
            Ok(opened) => opened,
            Err(e) => return Err(after("annotating features".into(), committed, e)),
        };
        let annotate = |((addr, columns), table): ((String, _), Box<dyn StoredTable>)| async move {
            let table = commits.tagged(table);
            let read = table.version();
            let result = table.set_columns_metadata(columns).await;
            let result = commits.count(&addr, read, result);
            (addr, result)
        };
        let mut failure = None;
        let annotated = futures::stream::iter(opened).map(annotate).buffered(16);
        for (addr, result) in annotated.collect::<Vec<_>>().await {
            match result {
                Ok(()) => committed.push(addr),
                Err(e) => {
                    // Other failures are reported ahead of conflicts, as `commit` does, so
                    // that only a write whose every failure was a conflict is retried.
                    let conflicted = matches!(failure, Some((_, Error::Conflict { .. })));
                    if failure.is_none() || (conflicted && !matches!(e, Error::Conflict { .. })) {
                        failure = Some((addr, e));
                    }
                }
            }
        }
        match failure {
            None => Ok(()),
            Some((addr, e)) => Err(after(format!("annotating table {addr}"), committed, e)),
        }
    }

    /// The comment and tags of each `(feature_name, table_addr)`, one row per pair in order,
    /// with columns `feature_name`, `table_addr`, `comment` and `tags`. Unannotated features
    /// have a null comment and no tags.
    pub fn annotations(&self, features: &[(&str, &str)]) -> Result<RecordBatch> {
        block_on(async {
            let pairs: Vec<_> = features.iter().copied().map(Some).collect();
            let [comments, tags] = self.annotation_columns(&pairs).await?;
            Ok(RecordBatch::try_new(
                annotations_schema(),
                vec![
                    Arc::new(StringArray::from_iter_values(features.iter().map(|f| f.0))),
                    Arc::new(StringArray::from_iter_values(features.iter().map(|f| f.1))),
                    comments,
                    tags,
                ],
            )?)
        })?
    }

    /// The `comment` and `tags` columns of `features`, one row each: the annotation of each
    /// `(feature_name, table_addr)`, or a null comment and no tags for `None`.
    async fn annotation_columns(&self, features: &[Option<(&str, &str)>]) -> Result<[ArrayRef; 2]> {
        let mut seen = HashSet::new();
        let addrs: Vec<&str> = features
            .iter()
            .flatten()
            .map(|&(_, addr)| addr)
            .filter(|addr| seen.insert(*addr))
            .collect();
        let opens: Vec<_> = addrs.iter().map(|addr| self.table(addr)).collect();
        let tables: Vec<_> = futures::stream::iter(opens)
            .buffered(16)
            .try_collect()
            .await?;
        let schemas: HashMap<&str, SchemaRef> = addrs
            .into_iter()
            .zip(tables.iter().map(|t| t.schema()))
            .collect();
        let mut comments = StringBuilder::new();
        let mut tags = ListBuilder::new(StringBuilder::new());
        for &feature in features {
            let Some((name, addr)) = feature else {
                comments.append_null();
                tags.append(true);
                continue;
            };
            let metadata = schemas[addr]
                .field_with_name(name)
                .map(|f| f.metadata())
                .ok();
            let get = |key: &str| metadata.and_then(|m| m.get(key));
            comments.append_option(get(COMMENT));
            if let Some(json) = get(TAGS) {
                let values: Vec<String> = serde_json::from_str(json).map_err(|e| {
                    integrity(
                        addr,
                        format!("tags of column {name:?} are not a JSON list of strings: {e}"),
                    )
                })?;
                for v in values {
                    tags.values().append_value(v);
                }
            }
            tags.append(true);
        }
        Ok([Arc::new(comments.finish()), Arc::new(tags.finish())])
    }

    /// The latest feature metadata rows of `features`, in order, or of every feature when
    /// empty, with the `comment` and `tags` of each version. Runtime-computed features have
    /// a null comment and no tags.
    pub fn describe(&self, features: &[&str]) -> Result<RecordBatch> {
        block_on(async {
            let fm = self.read_batch(&self.options.feature_metadata_path).await?;
            let rows = feature_rows(&fm)?;
            let best = latest(&rows);
            let chosen: Vec<&FeatureRow> = if features.is_empty() {
                let mut all: Vec<usize> = best.into_values().collect();
                all.sort_unstable_by_key(|&i| rows[i].row);
                all.into_iter().map(|i| &rows[i]).collect()
            } else {
                latest_rows(&rows, &best, features)?
            };
            let pairs: Vec<_> = chosen
                .iter()
                .map(|r| stored(r).map(|addr| (r.name.as_str(), addr)))
                .collect();
            let [comments, tags] = self.annotation_columns(&pairs).await?;
            let metadata = take_record_batch(
                &fm,
                &UInt32Array::from_iter_values(chosen.iter().map(|r| r.row as u32)),
            )?;
            let mut fields = metadata.schema().fields().to_vec();
            fields.push(Arc::new(Field::new(COMMENT, DataType::Utf8, true)));
            fields.push(Arc::new(tags_field()));
            let mut columns = metadata.columns().to_vec();
            columns.extend([comments, tags]);
            Ok(RecordBatch::try_new(
                Arc::new(Schema::new(fields)),
                columns,
            )?)
        })?
    }

    /// Restores the lake to how it was at `at`, in microseconds since the Unix epoch.
    ///
    /// The index, the metadata tables and the lineage table are restored first, then every table the restored
    /// feature metadata refers to. A table with no commit after `at` is left as it is.
    /// Tables created after `at` are left in place, unreferenced. Restore is not atomic: a
    /// failure after the first table was restored is an [`Error::Write`].
    pub fn restore(&self, at: i64) -> Result<()> {
        let lock = write_lock(self.store.location())?;
        let _guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        block_on(async {
            let mut committed = vec![];
            let restore = |addr: String, mut committed: Vec<String>| async move {
                match async { self.table(&addr).await?.restore(at).await }.await {
                    Ok(true) => committed.push(addr),
                    Ok(false) => {}
                    Err(e) => return Err(after(format!("restoring table {addr}"), committed, e)),
                }
                Ok(committed)
            };
            for addr in [
                &self.options.index_path,
                &self.options.table_metadata_path,
                &self.options.feature_metadata_path,
            ] {
                committed = restore(addr.clone(), committed).await?;
            }
            // Lakes created before the lineage table existed gain it on their first write.
            let lineage = &self.options.lineage_path;
            let exists = match self.store.open(lineage).await {
                Ok(table) => table.is_some(),
                Err(e) => return Err(after(format!("restoring table {lineage}"), committed, e)),
            };
            if exists {
                committed = match restore(lineage.clone(), committed.clone()).await {
                    // A lineage table created after `at`, by the first write to an older lake,
                    // goes back to its empty first version, committed before its first row.
                    Err(_) if !committed.contains(lineage) => {
                        let first = self.first_lineage_write().await;
                        match first {
                            Ok(Some(first)) => {
                                let restore =
                                    async { self.table(lineage).await?.restore(first - 1).await };
                                match restore.await {
                                    Ok(true) => [committed, vec![lineage.clone()]].concat(),
                                    Ok(false) => committed,
                                    Err(e) => {
                                        return Err(after(
                                            format!("restoring table {lineage}"),
                                            committed,
                                            e,
                                        ))
                                    }
                                }
                            }
                            Ok(None) => committed,
                            Err(e) => {
                                return Err(after(
                                    format!("restoring table {lineage}"),
                                    committed,
                                    e,
                                ))
                            }
                        }
                    }
                    result => result?,
                };
            }
            let read = async {
                feature_rows(&self.read_batch(&self.options.feature_metadata_path).await?)
            };
            let rows = match read.await {
                Ok(rows) => rows,
                Err(e) => return Err(after("reading feature metadata".into(), committed, e)),
            };
            let addrs: BTreeSet<&str> = rows.iter().filter_map(stored).collect();
            for addr in addrs {
                committed = restore(addr.to_string(), committed).await?;
            }
            Ok(())
        })?
    }

    /// Rewrites the index and each table of features or targets whose rows a scan in key order
    /// does not return in key order, so that reads need not sort them, and returns the
    /// addresses of the tables rewritten. Rows go out of order when files written outside the
    /// lake, a Delta merge, or writes inside a table's range leave files whose key ranges
    /// overlap or whose rows are out of order.
    ///
    /// Each table is checked by scanning its keys and rewritten in one commit that changes no
    /// values; under [`LakeOptions::memory_limit`](crate::LakeOptions::memory_limit), its sort
    /// spills beyond that limit. Like [`Lake::restore`], this is not atomic across tables: a failure after the
    /// first table was rewritten is an [`Error::Write`]. Stores whose tables
    /// [`StoredTable::rewrite_ordered`] does not rewrite are left as they are.
    pub fn sort_tables(&self) -> Result<Vec<String>> {
        let lock = write_lock(self.store.location())?;
        let _guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        block_on(async {
            let rows = feature_rows(&self.read_batch(&self.options.feature_metadata_path).await?)?;
            let dense = rows.iter().filter(|row| {
                let kind = row.signal_type.as_deref().and_then(SignalType::parse);
                kind.is_some_and(|kind| kind.dense())
            });
            let tables: BTreeSet<&str> = dense.filter_map(stored).collect();
            let mut rewritten = vec![];
            for addr in std::iter::once(self.options.index_path.as_str()).chain(tables) {
                let sort = async {
                    let table = self.table(addr).await?;
                    let keys = &self.sort_keys;
                    let scan = table
                        .scan_ordered(Some(keys), &Dnf::default(), self.options.batch_size, keys)
                        .await?;
                    if in_key_order(scan, keys.len()).await? {
                        return Ok(false);
                    }
                    table.rewrite_ordered(keys, self.options.memory_limit).await
                };
                match sort.await {
                    Ok(true) => rewritten.push(addr.to_string()),
                    Ok(false) => {}
                    Err(e) => return Err(after(format!("sorting table {addr}"), rewritten, e)),
                }
            }
            Ok(rewritten)
        })?
    }

    /// Moves the latest versions of `features` into one new table and returns its address,
    /// or `None` when they already share a table.
    ///
    /// Only `feature` and `target` signals can be consolidated. The new table holds the
    /// index rows up to the newest coverage of the tables merged, and each feature keeps
    /// its comment and tags. Each feature gets a new version that differs only in its
    /// table; reads return the same values.
    ///
    /// The metadata tables are committed to through the versions read, as in [`Lake::add`].
    /// When the table metadata conflicts, the new table is left unreferenced and the
    /// consolidation is planned and run again, as [`Lake::add`] retries a write. A conflict
    /// on the feature metadata, after the table metadata was committed, is an [`Error::Write`].
    pub fn consolidate(&self, features: &[&str]) -> Result<Option<String>> {
        self.consolidate_with_lineage(features, None)
    }

    /// [`Lake::consolidate`], recording `lineage` as [`AddOptions::lineage`] does, with the
    /// feature versions consolidated as the lineage row's `inputs`. The lineage row is
    /// committed after the feature metadata; a failure to commit it is an [`Error::Write`].
    ///
    /// [`AddOptions::lineage`]: crate::AddOptions::lineage
    pub fn consolidate_with_lineage(
        &self,
        features: &[&str],
        lineage: Option<String>,
    ) -> Result<Option<String>> {
        let lineage = lineage::parse(lineage.as_deref())?;
        self.retrying(|| self.consolidate_locked(features, &lineage))
    }

    /// One attempt at [`Lake::consolidate`], with the write lock held.
    fn consolidate_locked(
        &self,
        features: &[&str],
        lineage: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<Option<String>> {
        let plan = block_on(self.consolidation(features))??;
        let Some(plan) = plan else {
            return Ok(None);
        };
        let pk = &self.options.primary_sort_key;
        let dnf = Dnf(vec![vec![Term {
            column: pk.clone(),
            op: Op::LtEq,
            values: plan.coverage.clone(),
        }]]);
        let read = self.read_selected(&plan.selected, &dnf)?;
        let schema = read.schema();
        let batches = read.collect::<std::result::Result<Vec<_>, _>>()?;
        let read = concat_batches(&schema, &batches)?;
        let addr = new_table_addr(&self.options.table_name_prefix);
        let columns = plan
            .schema
            .fields()
            .iter()
            .map(|f| {
                let values = read
                    .column_by_name(f.name())
                    .ok_or_else(|| integrity(&addr, format!("read lacks column {:?}", f.name())))?;
                cast_into(values, f, &addr)
            })
            .collect::<Result<Vec<_>>>()?;
        let batch = RecordBatch::try_new(plan.schema.clone(), columns)?;
        let Consolidation { tm, fm, .. } = plan;
        let commits = Commits::default();
        let inputs = feature_rows(&plan.base)?
            .into_iter()
            .map(|r| {
                serde_json::json!({
                    "feature_name": r.name, "version": r.version, "table_addr": r.table_addr
                })
            })
            .collect();
        let record = Record {
            operation: "consolidate",
            signal_type: None,
            owner: None,
            feature_names: plan.selected.iter().map(|f| f.name.clone()).collect(),
            table_addrs: vec![addr.clone()],
            row_count: Some(batch.num_rows() as i64),
            range: None,
            inputs: Some(serde_json::Value::Array(inputs)),
            lineage: lineage.clone(),
        };
        let committed = block_on(async {
            let tm_batch = assemble(
                &tm.schema(),
                HashMap::from([
                    (
                        "table_addr",
                        Arc::new(StringArray::from(vec![addr.as_str()])) as ArrayRef,
                    ),
                    ("last_updated", plan.coverage.clone()),
                    (
                        "update_timestamp",
                        Arc::new(
                            TimestampMicrosecondArray::from(vec![now_micros()])
                                .with_timezone("UTC"),
                        ),
                    ),
                ]),
                1,
                &self.options.table_metadata_path,
            )?;
            let fm_schema = fm.schema();
            let n = plan.base.num_rows();
            let versions = cast(
                plan.base
                    .column_by_name("version")
                    .ok_or_else(|| integrity("feature_metadata", "missing column \"version\""))?,
                &DataType::Int64,
            )?;
            let versions: Int64Array = unary(versions.as_primitive::<Int64Type>(), |v| v + 1);
            let mut columns: HashMap<&str, ArrayRef> = HashMap::new();
            for field in fm_schema.fields() {
                if let Some(values) = plan.base.column_by_name(field.name()) {
                    columns.insert(field.name().as_str(), values.clone());
                }
            }
            columns.insert("version", Arc::new(versions));
            columns.insert(
                "table_addr",
                Arc::new(StringArray::from_iter_values(std::iter::repeat_n(
                    addr.as_str(),
                    n,
                ))),
            );
            columns.retain(|name, _| !matches!(*name, "created_at" | "write_id"));
            let fm_path = &self.options.feature_metadata_path;
            let fm_action = lineage::metadata_action(fm_path, fm, columns, n, commits.tag())?;
            let committed = commit(
                self,
                vec![Action::Create {
                    addr: addr.clone(),
                    batch,
                }],
                None,
                vec![
                    Action::Append {
                        addr: self.options.table_metadata_path.clone(),
                        table: tm,
                        batch: tm_batch,
                    },
                    fm_action,
                ],
                &commits,
            )
            .await?;
            let path = &self.options.lineage_path;
            self.append_lineage(record, &commits)
                .await
                .map_err(|e| after(format!("writing table {path}"), committed, e))
        })?;
        match committed {
            Ok(_) => Ok(Some(addr)),
            // Only the new table was written, and nothing refers to it.
            Err(Error::Write {
                committed, source, ..
            }) if committed == [addr.as_str()] && matches!(*source, Error::Conflict { .. }) => {
                Err(*source)
            }
            Err(e) => Err(e),
        }
    }

    async fn consolidation(&self, features: &[&str]) -> Result<Option<Consolidation>> {
        // The metadata tables are committed to through the handles read here, so the commit
        // fails if another writer changed them in between.
        let all = Dnf::default();
        let ((fm_table, fm), (tm_table, tm)) = futures::try_join!(
            self.read_table(&self.options.feature_metadata_path, &all),
            self.read_table(&self.options.table_metadata_path, &all),
        )?;
        let rows = feature_rows(&fm)?;
        let chosen = latest_rows(&rows, &latest(&rows), features)?;
        let bad: Vec<(&str, &str)> = chosen
            .iter()
            .map(|r| {
                (
                    r.name.as_str(),
                    r.signal_type.as_deref().unwrap_or_default(),
                )
            })
            .filter(|(_, t)| !SignalType::parse(t).is_some_and(|t| t.dense()))
            .collect();
        if !bad.is_empty() {
            return Err(Error::InvalidArgument(format!(
                "only features and targets can be consolidated; non-consolidatable signal \
                 types: {bad:?}"
            )));
        }
        let mut addrs: Vec<&str> = vec![];
        for r in &chosen {
            let addr = r
                .table_addr
                .as_deref()
                .ok_or_else(|| integrity("feature_metadata", format!("{} has no table", r.name)))?;
            if !addrs.contains(&addr) {
                addrs.push(addr);
            }
        }
        if addrs.len() <= 1 {
            return Ok(None);
        }

        let coverages = coverage_values(&tm)?;
        let mut values = vec![];
        for addr in &addrs {
            values.push(
                coverages
                    .get(*addr)
                    .ok_or_else(|| integrity(addr, "the table has no table metadata row"))?
                    .clone(),
            );
        }
        let converter = RowConverter::new(vec![SortField::new(values[0].data_type().clone())])?;
        let encoded = converter.convert_columns(&[concat(
            &values.iter().map(|v| v.as_ref()).collect::<Vec<_>>(),
        )?])?;
        let newest = (0..encoded.num_rows())
            .max_by(|&a, &b| encoded.row(a).cmp(&encoded.row(b)))
            .unwrap();
        let coverage = values[newest].clone();

        let opens: Vec<_> = addrs.iter().map(|addr| self.table(addr)).collect();
        let (index, tables) = futures::try_join!(
            self.table(&self.options.index_path),
            futures::stream::iter(opens)
                .buffered(16)
                .try_collect::<Vec<_>>(),
        )?;
        let index = index.schema();
        let mut fields: Vec<Field> = self
            .sort_keys
            .iter()
            .map(|k| {
                index
                    .field_with_name(k)
                    .map(|f| Field::new(k, f.data_type().clone(), true))
            })
            .collect::<std::result::Result<_, _>>()
            .map_err(|e| integrity(&self.options.index_path, e.to_string()))?;
        let schemas: HashMap<&str, SchemaRef> = addrs
            .into_iter()
            .zip(tables.iter().map(|t| t.schema()))
            .collect();
        for r in &chosen {
            let addr = r.table_addr.as_deref().unwrap();
            let field = schemas[addr]
                .field_with_name(&r.name)
                .map_err(|e| integrity(addr, e.to_string()))?;
            let metadata: HashMap<String, String> = field
                .metadata()
                .iter()
                .filter(|(k, _)| *k == COMMENT || *k == TAGS)
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            fields
                .push(Field::new(&r.name, field.data_type().clone(), true).with_metadata(metadata));
        }
        let selected = chosen
            .iter()
            .map(|r| SelectedFeature {
                name: r.name.clone(),
                table_addr: r.table_addr.clone().unwrap(),
                signal_type: r.signal_type.clone().unwrap_or_default(),
                feature_params: r.feature_params.clone(),
            })
            .collect();
        let base = take_record_batch(
            &fm,
            &UInt32Array::from_iter_values(chosen.iter().map(|r| r.row as u32)),
        )?;
        Ok(Some(Consolidation {
            selected,
            coverage,
            schema: Arc::new(Schema::new(fields)),
            base,
            tm: tm_table,
            fm: fm_table,
        }))
    }
}

/// What [`Lake::consolidate`] writes, planned before anything is read or written.
struct Consolidation {
    selected: Vec<SelectedFeature>,
    /// Coverage of the new table: the newest coverage of the tables merged.
    coverage: ArrayRef,
    /// The sort keys, then the features with their comments and tags.
    schema: SchemaRef,
    /// The latest feature metadata row of each feature, in `selected` order.
    base: RecordBatch,
    /// The table and feature metadata tables, at the versions read.
    tm: Box<dyn StoredTable>,
    fm: Box<dyn StoredTable>,
}
