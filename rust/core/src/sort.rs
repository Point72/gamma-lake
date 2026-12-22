//! Sorting read inputs with DataFusion.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::compute::SortOptions;
use arrow::datatypes::{Schema, SchemaRef};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::common::Column;
use datafusion::dataframe::DataFrame;
use datafusion::datasource::MemTable;
use datafusion::execution::memory_pool::FairSpillPool;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::SessionStateBuilder;
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{execute_stream, SendableRecordBatchStream};
use datafusion::prelude::SessionContext;
use futures::{StreamExt, TryStreamExt};

use crate::error::Result;
use crate::store::TableScan;

/// The most runs of ordered rows that [`ordered_stream`] merges. Rows in more runs, as after a
/// Z-order, are sorted.
const MERGED_RUNS: usize = 64;

static SORTED: AtomicUsize = AtomicUsize::new(0);

/// Number of scans [`ordered_stream`] has sorted or merged in this process because their rows
/// arrived out of key order, so that tests can tell reads that took the fast path from reads
/// that lost it.
#[doc(hidden)]
pub fn sorted_scans() -> usize {
    SORTED.load(Ordering::Relaxed)
}

/// [`sorted_stream`] for a `frame` whose rows may already be in order, as scans through
/// [`StoredTable::scan_ordered`](crate::store::StoredTable::scan_ordered) usually return them.
///
/// The rows are collected in the order the frame returns them, and sorted only when they are
/// out of order, so ordered rows are neither sorted nor copied. Rows in up to [`MERGED_RUNS`]
/// runs that are each in order, as when a few files' key ranges overlap, are merged instead.
/// With a `budget`, the rows are sorted by [`sorted_stream`] without collecting them first.
pub(crate) async fn ordered_stream(
    frame: DataFrame,
    keys: usize,
    keep_keys: bool,
    budget: Option<usize>,
) -> Result<SendableRecordBatchStream> {
    if budget.is_some() {
        return sorted_stream(frame, keys, keep_keys, budget).await;
    }
    let (state, plan) = frame.into_parts();
    // One partition, so that the batches come in the order the scan returns them.
    let one = SessionStateBuilder::new_from_existing(state.clone())
        .with_config(state.config().clone().with_target_partitions(1))
        .build();
    let mut stream = DataFrame::new(one, plan).execute_stream().await?;
    let schema = stream.schema();
    let mut order = KeyOrder::new(&schema, keys)?;
    let mut batches = vec![];
    // The batch and row at which each run but the first starts.
    let mut starts = vec![];
    while let Some(batch) = stream.try_next().await? {
        if let Some(o) = order.as_mut() {
            let rows = o.extend(&batch)?;
            starts.extend(rows.into_iter().map(|row| (batches.len(), row)));
            if starts.len() >= MERGED_RUNS {
                order = None;
            }
        }
        batches.push(batch);
    }
    if order.is_none() || !starts.is_empty() {
        SORTED.fetch_add(1, Ordering::Relaxed);
        let runs = match order {
            None => vec![batches],
            Some(_) => runs(batches, &starts),
        };
        let frame = SessionContext::new_with_state(state)
            .read_table(Arc::new(ordered_table(schema, keys, runs)?))?;
        return sorted_stream(frame, keys, keep_keys, None).await;
    }
    let columns: Vec<usize> = (if keep_keys { 0 } else { keys }..schema.fields().len()).collect();
    let schema = Arc::new(schema.project(&columns)?);
    let batches = batches
        .into_iter()
        .map(move |batch| Ok(batch.project(&columns)?));
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::iter(batches),
    )))
}

/// Whether the rows of `scan` are in ascending order of its first `keys` columns, nulls
/// first, as [`ordered_stream`] checks them, without keeping them. Rows with keys the row
/// format cannot compare count as out of order.
pub(crate) async fn in_key_order(mut scan: TableScan, keys: usize) -> Result<bool> {
    let Some(mut order) = KeyOrder::new(&scan.schema, keys)? else {
        return Ok(false);
    };
    while let Some(batch) = scan.stream.try_next().await? {
        if !order.extend(&batch)?.is_empty() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether batches are in ascending order of their first `keys` columns, nulls first, as
/// [`sorted_stream`] sorts them, compared in Arrow's row format.
struct KeyOrder {
    converter: RowConverter,
    keys: usize,
    last: Option<OwnedRow>,
}

impl KeyOrder {
    /// `None` when the key columns have types the row format cannot compare.
    fn new(schema: &Schema, keys: usize) -> Result<Option<Self>> {
        let fields: Vec<_> = schema.fields()[..keys]
            .iter()
            .map(|f| {
                SortField::new_with_options(f.data_type().clone(), SortOptions::new(false, true))
            })
            .collect();
        if !RowConverter::supports_fields(&fields) {
            return Ok(None);
        }
        Ok(Some(Self {
            converter: RowConverter::new(fields)?,
            keys,
            last: None,
        }))
    }

    /// The rows of `batch` that are before the row preceding them, in this batch or the
    /// batches before it. Each starts a new run of rows in order.
    fn extend(&mut self, batch: &RecordBatch) -> Result<Vec<usize>> {
        if batch.num_rows() == 0 {
            return Ok(vec![]);
        }
        let rows = self
            .converter
            .convert_columns(&batch.columns()[..self.keys])?;
        let first = self
            .last
            .as_ref()
            .is_some_and(|last| last.row() > rows.row(0));
        let starts = first
            .then_some(0)
            .into_iter()
            .chain((1..rows.num_rows()).filter(|&i| rows.row(i - 1) > rows.row(i)))
            .collect();
        self.last = Some(rows.row(rows.num_rows() - 1).owned());
        Ok(starts)
    }
}

/// `batches` split into runs at `starts`, the batch and row at which each run but the first
/// starts, in order. The runs slice the batches without copying them.
fn runs(batches: Vec<RecordBatch>, starts: &[(usize, usize)]) -> Vec<Vec<RecordBatch>> {
    let mut runs = vec![vec![]];
    let mut starts = starts.iter().peekable();
    for (index, batch) in batches.into_iter().enumerate() {
        let mut offset = 0;
        while let Some(&(_, row)) = starts.next_if(|(b, _)| *b == index) {
            if row > offset {
                runs.last_mut()
                    .unwrap()
                    .push(batch.slice(offset, row - offset));
            }
            runs.push(vec![]);
            offset = row;
        }
        let rest = batch.num_rows() - offset;
        runs.last_mut().unwrap().push(batch.slice(offset, rest));
    }
    runs
}

/// A table of one partition per element of `runs`. With several, each partition is declared
/// to be in order of the first `keys` columns, as [`KeyOrder`] checked, so that DataFusion
/// merges the partitions instead of sorting their rows.
fn ordered_table(schema: SchemaRef, keys: usize, runs: Vec<Vec<RecordBatch>>) -> Result<MemTable> {
    let order = (runs.len() > 1).then(|| {
        schema.fields()[..keys]
            .iter()
            .map(|f| Expr::Column(Column::new_unqualified(f.name())).sort(true, true))
            .collect()
    });
    let table = MemTable::try_new(schema, runs)?;
    Ok(match order {
        Some(order) => table.with_sort_order(vec![order]),
        None => table,
    })
}

/// `frame` sorted by its first `keys` columns (ascending, nulls first), without the key
/// columns unless `keep_keys`. With a `budget`, the sort is limited to that many bytes and
/// spills to disk.
///
/// DataFusion produces the first batch only after sorting the complete scan. It is polled
/// before returning, so callers awaiting one sort at a time materialize one scan at a time.
pub(crate) async fn sorted_stream(
    frame: DataFrame,
    keys: usize,
    keep_keys: bool,
    budget: Option<usize>,
) -> Result<SendableRecordBatchStream> {
    let mut stream = sort(frame, keys, keep_keys, budget).await?;
    let first = stream.next().await.transpose()?;
    let schema = stream.schema();
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::iter(first.map(Ok)).chain(stream),
    )))
}

async fn sort(
    frame: DataFrame,
    keys: usize,
    keep_keys: bool,
    budget: Option<usize>,
) -> Result<SendableRecordBatchStream> {
    let columns = frame.schema().columns();
    let mut frame = frame.sort(
        columns[..keys]
            .iter()
            .map(|column| Expr::Column(column.clone()).sort(true, true))
            .collect(),
    )?;
    if !keep_keys {
        frame = frame.select(columns[keys..].iter().cloned().map(Expr::Column))?;
    }
    let task = frame.task_ctx();
    let plan = frame.create_physical_plan().await?;
    let task = match budget {
        None => task,
        Some(budget) => {
            let row_bytes: usize = frame
                .schema()
                .fields()
                .iter()
                .map(|field| field.data_type().primitive_width().unwrap_or(32))
                .sum();
            let config = task.session_config().clone();
            // A batch is reserved whole before the sort can spill, so keep batches to an
            // eighth of the budget.
            let batch_size = config
                .batch_size()
                .min(budget / 8 / row_bytes.max(1))
                .max(1);
            let mut config = config.with_batch_size(batch_size);
            config.options_mut().execution.sort_spill_reservation_bytes =
                (budget / 8).min(10 << 20);
            let runtime = RuntimeEnvBuilder::from_runtime_env(&task.runtime_env())
                .with_memory_pool(Arc::new(FairSpillPool::new(budget)))
                .build_arc()?;
            task.with_session_config(config).with_runtime(runtime)
        }
    };
    Ok(execute_stream(plan, Arc::new(task))?)
}

#[cfg(test)]
mod tests {
    use arrow::array::Int64Array;
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use datafusion::datasource::MemTable;
    use datafusion::prelude::{SessionConfig, SessionContext};
    use futures::TryStreamExt;

    use super::*;

    fn frame(values: Vec<i64>) -> DataFrame {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from(values.clone())),
                Arc::new(Int64Array::from(values)),
            ],
        )
        .unwrap();
        let context = SessionContext::new_with_config(SessionConfig::new().with_batch_size(2));
        context
            .read_table(Arc::new(
                MemTable::try_new(schema, vec![vec![batch]]).unwrap(),
            ))
            .unwrap()
    }

    #[test]
    fn datafusion_sorts_and_projects() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let batches = runtime.block_on(async {
            let stream = sorted_stream(frame(vec![3, 1, 2]), 1, false, None)
                .await
                .unwrap();
            stream.try_collect::<Vec<_>>().await.unwrap()
        });
        let values = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        assert_eq!(values, [1, 2, 3]);
    }

    #[test]
    fn spilling_sort_stays_ordered() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let batches = runtime.block_on(async {
            let frame = frame((0..10_000).rev().collect());
            let stream = sorted_stream(frame, 1, true, Some(1 << 20)).await.unwrap();
            stream.try_collect::<Vec<_>>().await.unwrap()
        });
        let values = batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        assert_eq!(values, (0..10_000).collect::<Vec<_>>());
    }

    /// A frame of `k` and an equal `v`, with one batch per element of `batches`.
    fn batches_frame(batches: Vec<Vec<Option<i64>>>) -> DataFrame {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let batches = batches
            .into_iter()
            .map(|values| {
                let column = Arc::new(Int64Array::from(values)) as _;
                RecordBatch::try_new(schema.clone(), vec![Arc::clone(&column), column]).unwrap()
            })
            .collect();
        let table = MemTable::try_new(schema, vec![batches]).unwrap();
        SessionContext::new().read_table(Arc::new(table)).unwrap()
    }

    fn ordered(batches: Vec<Vec<Option<i64>>>) -> Vec<RecordBatch> {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let stream = ordered_stream(batches_frame(batches), 1, false, None)
                .await
                .unwrap();
            stream.try_collect::<Vec<_>>().await.unwrap()
        })
    }

    fn values(batches: &[RecordBatch]) -> Vec<Option<i64>> {
        batches
            .iter()
            .flat_map(|batch| {
                let column = batch.column(0).as_any().downcast_ref::<Int64Array>();
                column.unwrap().iter().collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn rows_in_order_are_not_sorted() {
        let batches = ordered(vec![vec![Some(1)], vec![Some(2), Some(3)]]);
        // The batches as scanned, without the key column.
        let rows: Vec<_> = batches.iter().map(RecordBatch::num_rows).collect();
        assert_eq!(rows, [1, 2]);
        assert_eq!(batches[0].schema().field(0).name(), "v");
        assert_eq!(values(&batches), [Some(1), Some(2), Some(3)]);
    }

    #[test]
    fn rows_out_of_order_are_sorted() {
        let cases = [
            // Each batch is in order, but not the second after the first.
            (
                vec![vec![Some(1), Some(3)], vec![Some(2)]],
                vec![Some(1), Some(2), Some(3)],
            ),
            // Nulls sort first.
            (vec![vec![Some(1), None]], vec![None, Some(1)]),
        ];
        for (input, expected) in cases {
            assert_eq!(values(&ordered(input)), expected);
        }
    }

    #[test]
    fn runs_split_batches_where_the_order_breaks() {
        let input = [
            vec![Some(1), Some(4), Some(2)],
            vec![Some(1)],
            vec![Some(5), Some(6)],
        ];
        let batches: Vec<RecordBatch> = input
            .iter()
            .map(|values| {
                let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
                RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values.clone()))])
                    .unwrap()
            })
            .collect();
        let mut order = KeyOrder::new(&batches[0].schema(), 1).unwrap().unwrap();
        let starts: Vec<_> = batches
            .iter()
            .enumerate()
            .flat_map(|(i, b)| order.extend(b).unwrap().into_iter().map(move |r| (i, r)))
            .collect();
        assert_eq!(starts, [(0, 2), (1, 0)]);
        let runs: Vec<_> = runs(batches, &starts).iter().map(|r| values(r)).collect();
        assert_eq!(
            runs,
            [
                vec![Some(1), Some(4)],
                vec![Some(2)],
                vec![Some(1), Some(5), Some(6)]
            ]
        );
    }

    #[test]
    fn a_few_runs_are_merged_without_sorting() {
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, true)]));
        let run = |values: Vec<i64>| {
            vec![
                RecordBatch::try_new(schema.clone(), vec![Arc::new(Int64Array::from(values))])
                    .unwrap(),
            ]
        };
        let table = ordered_table(schema.clone(), 1, vec![run(vec![1, 4]), run(vec![2, 3])]);
        let frame = SessionContext::new()
            .read_table(Arc::new(table.unwrap()))
            .unwrap()
            .sort(vec![
                Expr::Column(Column::new_unqualified("k")).sort(true, true)
            ])
            .unwrap();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let plan = runtime.block_on(frame.create_physical_plan()).unwrap();
        let text = datafusion::physical_plan::displayable(plan.as_ref())
            .indent(true)
            .to_string();
        assert!(text.contains("SortPreservingMergeExec"), "{text}");
        assert!(!text.contains("SortExec"), "{text}");

        let merged = ordered(vec![
            vec![Some(1), Some(4), Some(7)],
            vec![Some(2), Some(5), Some(8)],
            vec![None, Some(3), Some(6)],
        ]);
        let expected: Vec<_> = std::iter::once(None).chain((1..=8).map(Some)).collect();
        assert_eq!(values(&merged), expected);
    }

    #[test]
    fn many_runs_are_sorted() {
        let input = (0..2 * MERGED_RUNS as i64)
            .rev()
            .map(|k| vec![Some(k)])
            .collect();
        let expected: Vec<_> = (0..2 * MERGED_RUNS as i64).map(Some).collect();
        assert_eq!(values(&ordered(input)), expected);
    }
}
