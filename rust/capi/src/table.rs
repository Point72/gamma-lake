//! Features of a lake as a DataFusion table.

use std::ffi::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use datafusion_ffi::proto::logical_extension_codec::FFI_LogicalExtensionCodec;
use datafusion_ffi::table_provider::FFI_TableProvider;
use gamma_lake::arrow::array::{ArrayRef, StringArray};
use gamma_lake::arrow::ffi::FFI_ArrowSchema;
use gamma_lake::arrow::ffi_stream::FFI_ArrowArrayStream;
use gamma_lake::arrow::record_batch::RecordBatch;
use gamma_lake::datafusion::catalog::TableProvider;
use gamma_lake::{BatchStream, Error, FeatureTable};

use crate::ffi::{export, guard, invalid, lake_ref, set_last_error, strings, GammaLake, GAMMA_LAKE_ERR_VERSION};

/// Opaque handle to the latest versions of some features and targets of a lake as a
/// DataFusion table; see gamma_lake_feature_table.
pub struct GammaLakeFeatureTable(Arc<FeatureTable>);

unsafe fn table_ref<'a>(table: *const GammaLakeFeatureTable) -> Result<&'a Arc<FeatureTable>, Error> {
    table.as_ref().map(|t| &t.0).ok_or_else(|| invalid("table is NULL"))
}

/// The latest versions of the named features and targets as a DataFusion table, for query
/// engines that load DataFusion table providers. On success *out receives a handle to free
/// with gamma_lake_feature_table_free. Queries read the versions that are latest when the
/// handle is made.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_feature_table(
    lake: *const GammaLake,
    features: *const *const c_char,
    n_features: usize,
    targets: *const *const c_char,
    n_targets: usize,
    out: *mut *mut GammaLakeFeatureTable,
) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        let features = strings(features, n_features, "features")?;
        let targets = strings(targets, n_targets, "targets")?;
        let table = lake_ref(lake)?.feature_table(&features, &targets)?;
        *out = Box::into_raw(Box::new(GammaLakeFeatureTable(Arc::new(table))));
        Ok(())
    })
}

/// Writes the table's schema to *out. The caller releases it.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_feature_table_schema(table: *const GammaLakeFeatureTable, out: *mut FFI_ArrowSchema) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        let schema = FFI_ArrowSchema::try_from(table_ref(table)?.schema().as_ref())?;
        std::ptr::write(out, schema);
        Ok(())
    })
}

/// The names of the features the table reads, as one column, name.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_feature_table_features(table: *const GammaLakeFeatureTable, out: *mut FFI_ArrowArrayStream) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        let names: ArrayRef = Arc::new(
            table_ref(table)?
                .features()
                .iter()
                .map(|f| Some(f.name.as_str()))
                .collect::<StringArray>(),
        );
        let batch = RecordBatch::try_from_iter([("name", names)])?;
        export(BatchStream::from_batches(batch.schema(), vec![batch]), out);
        Ok(())
    })
}

/// The table as a DataFusion table provider. codec points to the FFI_LogicalExtensionCodec of
/// datafusion-ffi that the session using the table supplies, and is only read. On success
/// *out receives a new FFI_TableProvider of datafusion-ffi, to free with
/// gamma_lake_table_provider_free. GAMMA_LAKE_ERR_VERSION means the codec comes from another
/// version of DataFusion.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_feature_table_provider(table: *const GammaLakeFeatureTable, codec: *const c_void, out: *mut *mut c_void) -> i32 {
    let body = || {
        if out.is_null() || codec.is_null() {
            return Err(invalid("codec and out must not be NULL"));
        }
        let table = table_ref(table)?;
        let codec = &*codec.cast::<FFI_LogicalExtensionCodec>();
        let (found, expected) = ((codec.version)(), datafusion_ffi::version());
        if found != expected {
            return Ok(Err(format!(
                "the session uses DataFusion {found}, but gamma-lake was built with DataFusion {expected}; install a datafusion package with \
                 major version {expected}"
            )));
        }
        // Queries move to the core's runtime when they execute, so no runtime is needed here.
        let provider = FFI_TableProvider::new_with_ffi_codec(table.clone(), true, None, codec.clone());
        *out = Box::into_raw(Box::new(provider)).cast();
        Ok(Ok(()))
    };
    guard_version(body)
}

/// Runs `body` like `guard`, with an inner error for GAMMA_LAKE_ERR_VERSION.
fn guard_version(body: impl FnOnce() -> Result<Result<(), String>, Error>) -> i32 {
    let mut mismatch = None;
    let status = guard(|| {
        mismatch = body()?.err();
        Ok(())
    });
    match mismatch {
        Some(message) => {
            set_last_error(GAMMA_LAKE_ERR_VERSION, &message);
            GAMMA_LAKE_ERR_VERSION
        }
        None => status,
    }
}

/// Frees a provider returned by gamma_lake_feature_table_provider. NULL is ignored.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_table_provider_free(provider: *mut c_void) {
    if !provider.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(provider.cast::<FFI_TableProvider>()))));
    }
}

/// Frees a feature table. NULL is ignored. Providers made from it remain valid.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_feature_table_free(table: *mut GammaLakeFeatureTable) {
    if !table.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(table))));
    }
}
