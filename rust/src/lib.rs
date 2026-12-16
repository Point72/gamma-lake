//! gamma-lake: feature lakes read through DataFusion.
//!
//! A lake stores each feature table with the same sort keys and row order as its index.
//! Reads line tables up by position and concatenate them horizontally, without joins. A
//! [`Lake`] keeps its tables in a [`TableStore`]; [`MemoryStore`] keeps them in memory, and
//! [`DeltaStore`] keeps them as Delta tables on local disk or object storage.

use std::sync::Arc;

mod admin;
mod align;
mod delta;
mod error;
mod expressions;
mod joined;
mod lake;
mod lock;
mod predicate;
mod provider;
pub mod runtime;
mod scan;
mod sort;
pub mod store;
mod stream;
mod transaction;
mod write;

pub use admin::Annotation;
pub use arrow;
pub use datafusion;
#[doc(hidden)]
pub use delta::ordered_scan_fallbacks;
pub use delta::{DeltaOptions, DeltaStore};
pub use error::{Error, Result};
pub use expressions::Expression;
pub use lake::{Lake, LakeOptions, SelectedFeature};
pub use lock::{LockError, LockGuard, TableLock};
pub use predicate::{Dnf, Op, Term};
pub use provider::FeatureTable;
#[doc(hidden)]
pub use sort::sorted_scans;
pub use store::{MemoryStore, StoredTable, TableStore};
#[doc(hidden)]
pub use stream::live_streams;
pub use stream::{AsyncBatchStream, BatchStream};
pub use write::{AddOptions, OverlapMode, SignalType};

use arrow::datatypes::SchemaRef;

/// Opens a lake using the configured Delta store.
pub fn open(store: DeltaStore, options: LakeOptions) -> Result<Lake> {
    Lake::open_with_store(Arc::new(store), options)
}

/// Creates any missing index and metadata tables, then opens the lake.
pub fn create(store: DeltaStore, index_schema: SchemaRef, options: LakeOptions) -> Result<Lake> {
    Lake::create_with_store(Arc::new(store), index_schema, options)
}
