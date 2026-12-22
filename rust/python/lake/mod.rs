use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::ptr::NonNull;
use std::sync::Arc;

#[cfg(feature = "direct")]
use pyo3::exceptions::PyRuntimeError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

// The resolution switch picks the route at build time: `capi` calls through
// libgamma_lake_capi (bundled or external), `direct` compiles the Rust crate in.
#[cfg(feature = "capi")]
use crate::capi::{
    to_py, AddOptions, Annotation, DeltaOptions, DeltaStore, Error, Expression, FeatureTable as BaseFeatureTable, Lake as BaseLake, LakeOptions,
    OverlapMode, SelectedFeature, SignalType,
};
#[cfg(feature = "direct")]
use gamma_lake::{
    AddOptions, Annotation, BatchStream, DeltaOptions, DeltaStore, Error, Expression, FeatureTable as BaseFeatureTable, Lake as BaseLake,
    LakeOptions, LockError, LockGuard, OverlapMode, SelectedFeature, SignalType, TableLock,
};

use crate::{import_dnf, import_schema, import_stream, ArrowSchema, ArrowStream};
#[cfg(feature = "direct")]
use crate::{
    ConflictError, MissingFeaturesException, MissingOrMisregisteredSignalsException, PartialWriteError, UninitializedDeltaLakeException,
    UnsupportedError,
};

/// The exception a Python lock raised, if `error` is one.
#[cfg(feature = "direct")]
fn lock_exception(error: &Error) -> Option<PyErr> {
    let Error::Lock { source, .. } = error else {
        return None;
    };
    let error = source.downcast_ref::<PyErr>()?;
    Some(Python::attach(|py| error.clone_ref(py)))
}

/// The kind of the first I/O error in the chain from `error`.
#[cfg(feature = "direct")]
fn io_error_kind(mut error: &(dyn std::error::Error + 'static)) -> Option<std::io::ErrorKind> {
    loop {
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            return Some(io.kind());
        }
        error = error.source()?;
    }
}

#[cfg(feature = "direct")]
pub fn to_py(error: Error) -> PyErr {
    if let Some(raised) = lock_exception(&error) {
        return raised;
    }
    let message = error.to_string();
    let io = match &error {
        Error::Store(e) => io_error_kind(e.as_ref()),
        Error::DataFusion(e) => io_error_kind(e),
        _ => None,
    };
    if let Some(kind) = io {
        return std::io::Error::new(kind, message).into();
    }
    match error {
        Error::NotInitialized(_) => UninitializedDeltaLakeException::new_err(message),
        Error::MissingFeatures(_) => MissingFeaturesException::new_err(message),
        Error::MisregisteredTargets(_) => MissingOrMisregisteredSignalsException::new_err(message),
        Error::Unsupported { feature, signal_type } => UnsupportedError::new_err((message, feature, signal_type)),
        Error::UnsupportedInput(_) => UnsupportedError::new_err(message),
        Error::Conflict { table } => ConflictError::new_err((message, table)),
        // Rolled back, so raise what the write failed with, as when it commits nothing.
        Error::Write { phase, committed, source } if committed.is_empty() => {
            let error = to_py(*source);
            Python::attach(|py| {
                let note = format!("The write failed while {phase}.");
                error.value(py).call_method1("add_note", (note,)).ok();
            });
            error
        }
        // Chains any lock exception as `__cause__`.
        Error::Write { phase, committed, source } => {
            let error = PartialWriteError::new_err((message, phase, committed));
            Python::attach(|py| error.set_cause(py, lock_exception(&source)));
            error
        }
        Error::InvalidPredicate(_) | Error::InvalidArgument(_) => PyValueError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

/// A `gammalake.DeltaOptions`, read from its attributes.
#[derive(FromPyObject)]
pub struct PyDeltaOptions {
    compression: String,
    target_file_size: u64,
    storage_options: HashMap<String, String>,
}

type SelectedRow = (String, String, String, Option<String>);

fn selected(rows: Vec<SelectedRow>) -> Vec<SelectedFeature> {
    rows.into_iter()
        .map(|(name, table_addr, signal_type, feature_params)| SelectedFeature {
            name,
            table_addr,
            signal_type,
            feature_params,
        })
        .collect()
}

fn selected_rows(features: Vec<SelectedFeature>) -> Vec<SelectedRow> {
    features
        .into_iter()
        .map(|f| (f.name, f.table_addr, f.signal_type, f.feature_params))
        .collect()
}

/// `(feature_name, table_addr, comment, tags)`.
type AnnotationRow = (String, Option<String>, Option<String>, Option<Vec<String>>);

fn annotation((feature_name, table_addr, comment, tags): AnnotationRow) -> Annotation {
    Annotation {
        feature_name,
        table_addr,
        comment,
        tags,
    }
}

/// A gamma-lake opened by the native core. Every call reads the latest table versions.
#[pyclass(frozen, module = "gammalake.gammalake")]
pub struct Lake {
    inner: BaseLake,
}

#[pymethods]
impl Lake {
    /// Opens the lake at `base_path`, first creating its index and metadata tables where
    /// missing when `index_schema` is given.
    #[new]
    #[pyo3(signature = (
        base_path,
        *,
        index_schema = None,
        primary_sort_key = None,
        index_path = None,
        feature_metadata_path = None,
        table_metadata_path = None,
        batch_size = None,
        validate = false,
        table_name_prefix = None,
        delta_options = None,
        lock = None,
        memory_limit = None,
        transaction_log_path = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        base_path: String,
        index_schema: Option<Bound<'_, PyAny>>,
        primary_sort_key: Option<String>,
        index_path: Option<String>,
        feature_metadata_path: Option<String>,
        table_metadata_path: Option<String>,
        batch_size: Option<usize>,
        validate: bool,
        table_name_prefix: Option<String>,
        delta_options: Option<PyDeltaOptions>,
        lock: Option<Py<PyAny>>,
        memory_limit: Option<usize>,
        transaction_log_path: Option<String>,
    ) -> PyResult<Self> {
        let index_schema = index_schema.as_ref().map(import_schema).transpose()?;
        let options = LakeArgs {
            primary_sort_key,
            index_path,
            feature_metadata_path,
            table_metadata_path,
            batch_size,
            validate,
            table_name_prefix,
            delta_options,
            lock,
            memory_limit,
            transaction_log_path,
        };
        let inner = py.detach(|| open_lake(&base_path, index_schema, options)).map_err(to_py)?;
        Ok(Self { inner })
    }

    /// Adds the non-key columns of `data` as features or targets.
    #[pyo3(signature = (
        data,
        *,
        owner = None,
        signal_type = "feature",
        overlap_mode = "copy",
        feature_params = None,
        annotations = None,
        allow_new_index_values = true,
    ))]
    #[allow(clippy::too_many_arguments)]
    // gamma_lake's AddOptions is #[non_exhaustive], so the direct route cannot build it with a literal.
    #[allow(clippy::field_reassign_with_default)]
    fn add(
        &self,
        py: Python<'_>,
        data: Bound<'_, PyAny>,
        owner: Option<String>,
        signal_type: &str,
        overlap_mode: &str,
        feature_params: Option<String>,
        annotations: Option<Vec<AnnotationRow>>,
        allow_new_index_values: bool,
    ) -> PyResult<()> {
        let mut options = AddOptions::default();
        options.annotations = annotations.into_iter().flatten().map(annotation).collect();
        options.allow_new_index_values = allow_new_index_values;
        if let Some(owner) = owner {
            options.owner = owner;
        }
        options.signal_type = match signal_type {
            "feature" => SignalType::Feature,
            "target" => SignalType::Target,
            "as_of_feature" => SignalType::AsOf,
            "sparse_feature" => SignalType::Sparse,
            other => {
                return Err(to_py(Error::UnsupportedInput(format!(
                    "signal type {other:?}; writes accept features, targets, as-of and \
                     sparse features"
                ))))
            }
        };
        options.overlap_mode = match overlap_mode {
            "copy" => OverlapMode::Copy,
            "merge" => OverlapMode::Merge,
            other => return Err(PyValueError::new_err(format!("overlap_mode must be 'copy' or 'merge', got {other:?}"))),
        };
        options.feature_params = feature_params;
        let reader = import_stream(&data)?;
        py.detach(|| self.inner.add(reader.collect::<Result<_, _>>()?, &options)).map_err(to_py)
    }

    /// Adds the sort keys of `data` to the index without features.
    fn add_index_rows(&self, py: Python<'_>, data: Bound<'_, PyAny>) -> PyResult<()> {
        let reader = import_stream(&data)?;
        py.detach(|| self.inner.add_index_rows(reader.collect::<Result<_, _>>()?)).map_err(to_py)
    }

    /// Where the lake's tables are: a local directory or URL.
    #[getter]
    fn location(&self) -> String {
        self.inner.location().to_string()
    }

    #[getter]
    fn sort_keys(&self) -> Vec<String> {
        self.inner.sort_keys().to_vec()
    }

    #[getter]
    fn primary_sort_key(&self) -> String {
        self.inner.primary_sort_key().to_string()
    }

    #[getter]
    fn index_schema(&self) -> ArrowSchema {
        ArrowSchema {
            schema: self.inner.index_schema(),
        }
    }

    /// The latest versions of `features` and `targets` as a DataFusion table.
    #[pyo3(signature = (features, targets = None))]
    fn feature_table(&self, py: Python<'_>, features: Vec<String>, targets: Option<Vec<String>>) -> PyResult<FeatureTable> {
        let targets = targets.unwrap_or_default();
        py.detach(|| {
            let features: Vec<&str> = features.iter().map(String::as_str).collect();
            let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
            self.inner.feature_table(&features, &targets)
        })
        .map(|table| FeatureTable { inner: Arc::new(table) })
        .map_err(to_py)
    }

    /// Reads features and targets aligned to the index.
    #[pyo3(signature = (features, targets = None, predicate = None))]
    fn read(
        &self,
        py: Python<'_>,
        features: Vec<String>,
        targets: Option<Vec<String>>,
        predicate: Option<Bound<'_, PyAny>>,
    ) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        let targets = targets.unwrap_or_default();
        py.detach(|| {
            let features: Vec<&str> = features.iter().map(String::as_str).collect();
            let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
            self.inner.read(&features, &targets, &dnf)
        })
        .map(ArrowStream::new)
        .map_err(to_py)
    }

    /// The `(name, table_addr, signal_type, feature_params)` rows `read` reads, in output order.
    #[pyo3(signature = (features, targets = None))]
    fn resolve(&self, py: Python<'_>, features: Vec<String>, targets: Option<Vec<String>>) -> PyResult<Vec<SelectedRow>> {
        let targets = targets.unwrap_or_default();
        py.detach(|| {
            let features: Vec<&str> = features.iter().map(String::as_str).collect();
            let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
            self.inner.resolve_latest(&features, &targets)
        })
        .map(selected_rows)
        .map_err(to_py)
    }

    /// The rows of each `(name, version)` pair, in order.
    fn resolve_versions(&self, py: Python<'_>, features: Vec<(String, i64)>) -> PyResult<Vec<SelectedRow>> {
        py.detach(|| {
            let features: Vec<(&str, i64)> = features.iter().map(|(n, v)| (n.as_str(), *v)).collect();
            self.inner.resolve_versions(&features)
        })
        .map(selected_rows)
        .map_err(to_py)
    }

    /// Reads the features that `(name, table_addr, signal_type, feature_params)` rows of
    /// the feature metadata describe.
    #[pyo3(signature = (features, predicate = None))]
    fn read_selected(&self, py: Python<'_>, features: Vec<SelectedRow>, predicate: Option<Bound<'_, PyAny>>) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        let features = selected(features);
        py.detach(|| self.inner.read_selected(&features, &dnf))
            .map(ArrowStream::new)
            .map_err(to_py)
    }

    fn read_selected_schema(&self, py: Python<'_>, features: Vec<SelectedRow>) -> PyResult<ArrowSchema> {
        let features = selected(features);
        py.detach(|| self.inner.read_selected_schema(&features))
            .map(|schema| ArrowSchema { schema })
            .map_err(to_py)
    }

    #[pyo3(signature = (predicate = None))]
    fn index(&self, py: Python<'_>, predicate: Option<Bound<'_, PyAny>>) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.index(&dnf)).map(ArrowStream::new).map_err(to_py)
    }

    #[pyo3(signature = (predicate = None))]
    fn feature_metadata(&self, py: Python<'_>, predicate: Option<Bound<'_, PyAny>>) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.feature_metadata(&dnf)).map(ArrowStream::new).map_err(to_py)
    }

    #[pyo3(signature = (predicate = None))]
    fn table_metadata(&self, py: Python<'_>, predicate: Option<Bound<'_, PyAny>>) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.table_metadata(&dnf)).map(ArrowStream::new).map_err(to_py)
    }

    fn feature_metadata_schema(&self, py: Python<'_>) -> PyResult<ArrowSchema> {
        py.detach(|| self.inner.feature_metadata_schema())
            .map(|schema| ArrowSchema { schema })
            .map_err(to_py)
    }

    fn table_metadata_schema(&self, py: Python<'_>) -> PyResult<ArrowSchema> {
        py.detach(|| self.inner.table_metadata_schema())
            .map(|schema| ArrowSchema { schema })
            .map_err(to_py)
    }

    /// Rows of the transaction log; none when the lake has no log yet.
    #[pyo3(signature = (predicate = None))]
    fn transaction_log(&self, py: Python<'_>, predicate: Option<Bound<'_, PyAny>>) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.transaction_log(&dnf)).map(ArrowStream::new).map_err(to_py)
    }

    fn transaction_log_schema(&self, py: Python<'_>) -> PyResult<ArrowSchema> {
        py.detach(|| self.inner.transaction_log_schema())
            .map(|schema| ArrowSchema { schema })
            .map_err(to_py)
    }

    /// The latest version of every feature, one metadata row each.
    fn latest_features(&self, py: Python<'_>) -> PyResult<ArrowStream> {
        py.detach(|| self.inner.latest_features()).map(ArrowStream::new).map_err(to_py)
    }

    /// Sets comments and tags; each row is `(feature_name, table_addr, comment, tags)` and
    /// `None` keeps the stored value or, for `table_addr`, selects the latest version.
    fn annotate(&self, py: Python<'_>, annotations: Vec<AnnotationRow>) -> PyResult<()> {
        let annotations: Vec<Annotation> = annotations.into_iter().map(annotation).collect();
        py.detach(|| self.inner.annotate(&annotations)).map_err(to_py)
    }

    /// Registers runtime-computed features; each row is
    /// `(feature_name, expression, root_names)`.
    fn add_expressions(&self, py: Python<'_>, expressions: Vec<(String, String, Vec<String>)>, owner: &str) -> PyResult<()> {
        let expressions: Vec<Expression> = expressions
            .into_iter()
            .map(|(name, expression, roots)| Expression { name, expression, roots })
            .collect();
        py.detach(|| self.inner.add_expressions(&expressions, owner)).map_err(to_py)
    }

    /// The comment and tags of each `(feature_name, table_addr)`.
    fn annotations(&self, py: Python<'_>, features: Vec<(String, String)>) -> PyResult<ArrowStream> {
        py.detach(|| {
            let pairs: Vec<(&str, &str)> = features.iter().map(|(n, a)| (n.as_str(), a.as_str())).collect();
            self.inner.annotations(&pairs)
        })
        .map(batch_stream)
        .map_err(to_py)
    }

    /// The latest metadata rows of `features` (all when empty) with comments and tags.
    fn describe(&self, py: Python<'_>, features: Vec<String>) -> PyResult<ArrowStream> {
        py.detach(|| {
            let features: Vec<&str> = features.iter().map(String::as_str).collect();
            self.inner.describe(&features)
        })
        .map(batch_stream)
        .map_err(to_py)
    }

    /// Restores the lake to how it was at `at`, in microseconds since the Unix epoch.
    fn restore(&self, py: Python<'_>, at: i64) -> PyResult<()> {
        py.detach(|| self.inner.restore(at)).map_err(to_py)
    }

    /// Rewrites the index and the feature tables whose rows are out of key order; returns
    /// their addresses.
    fn sort_tables(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        py.detach(|| self.inner.sort_tables()).map_err(to_py)
    }

    /// Moves the latest versions of `features` into one new table; returns its address,
    /// or `None` when they already share one.
    fn consolidate(&self, py: Python<'_>, features: Vec<String>) -> PyResult<Option<String>> {
        py.detach(|| {
            let features: Vec<&str> = features.iter().map(String::as_str).collect();
            self.inner.consolidate(&features)
        })
        .map_err(to_py)
    }
}

/// The options of `Lake.__init__` other than the path and index schema.
struct LakeArgs {
    primary_sort_key: Option<String>,
    index_path: Option<String>,
    feature_metadata_path: Option<String>,
    table_metadata_path: Option<String>,
    batch_size: Option<usize>,
    validate: bool,
    table_name_prefix: Option<String>,
    delta_options: Option<PyDeltaOptions>,
    lock: Option<Py<PyAny>>,
    memory_limit: Option<usize>,
    transaction_log_path: Option<String>,
}

#[cfg(feature = "capi")]
fn open_lake(base_path: &str, index_schema: Option<arrow_schema::SchemaRef>, args: LakeArgs) -> Result<BaseLake, Error> {
    let options = LakeOptions {
        primary_sort_key: args.primary_sort_key,
        index_path: args.index_path,
        feature_metadata_path: args.feature_metadata_path,
        table_metadata_path: args.table_metadata_path,
        transaction_log_path: args.transaction_log_path,
        table_name_prefix: args.table_name_prefix,
        batch_size: args.batch_size,
        validate: args.validate,
        memory_limit: args.memory_limit,
        lock: args.lock,
    };
    let mut delta = DeltaOptions::default();
    if let Some(o) = args.delta_options {
        delta.compression = Some(o.compression);
        delta.target_file_size = Some(o.target_file_size);
        delta.storage_options = o.storage_options;
    }
    let store = DeltaStore::new(base_path, delta)?;
    match index_schema {
        Some(schema) => crate::capi::create(store, schema, options),
        None => crate::capi::open(store, options),
    }
}

#[cfg(feature = "direct")]
fn open_lake(base_path: &str, index_schema: Option<arrow_schema::SchemaRef>, args: LakeArgs) -> Result<BaseLake, Error> {
    let mut options = LakeOptions::default();
    options.primary_sort_key = args.primary_sort_key.unwrap_or(options.primary_sort_key);
    options.index_path = args.index_path.unwrap_or(options.index_path);
    options.feature_metadata_path = args.feature_metadata_path.unwrap_or(options.feature_metadata_path);
    options.table_metadata_path = args.table_metadata_path.unwrap_or(options.table_metadata_path);
    options.batch_size = args.batch_size.unwrap_or(options.batch_size);
    options.validate = args.validate;
    options.table_name_prefix = args.table_name_prefix.unwrap_or(options.table_name_prefix);
    options.lock = args.lock.map(|factory| Arc::new(PyLock { factory }) as Arc<dyn TableLock>);
    options.memory_limit = args.memory_limit;
    options.transaction_log_path = args.transaction_log_path.unwrap_or(options.transaction_log_path);
    let mut delta = DeltaOptions::default();
    if let Some(o) = args.delta_options {
        delta.compression = o.compression;
        delta.target_file_size = o.target_file_size;
        delta.storage_options = o.storage_options;
    }
    let store = DeltaStore::new(base_path, delta)?;
    match index_schema {
        Some(schema) => gamma_lake::create(store, schema, options),
        None => gamma_lake::open(store, options),
    }
}

#[cfg(feature = "capi")]
fn batch_stream(stream: arrow_array::ffi_stream::ArrowArrayStreamReader) -> ArrowStream {
    ArrowStream::new(stream)
}

#[cfg(feature = "direct")]
fn batch_stream(batch: arrow_array::RecordBatch) -> ArrowStream {
    ArrowStream::new(BatchStream::from_batches(batch.schema(), vec![batch]))
}

#[cfg(feature = "capi")]
fn feature_names(table: &BaseFeatureTable) -> Vec<String> {
    table.feature_names()
}

#[cfg(feature = "direct")]
fn feature_names(table: &BaseFeatureTable) -> Vec<String> {
    table.features().iter().map(|f| f.name.clone()).collect()
}

#[cfg(feature = "capi")]
fn table_schema(table: &BaseFeatureTable) -> arrow_schema::SchemaRef {
    table.schema()
}

#[cfg(feature = "direct")]
fn table_schema(table: &BaseFeatureTable) -> arrow_schema::SchemaRef {
    use gamma_lake::datafusion::catalog::TableProvider;
    table.schema()
}

#[cfg(feature = "capi")]
fn provider_capsule<'py>(
    py: Python<'py>,
    table: &Arc<BaseFeatureTable>,
    (_capsule, codec): (Bound<'py, PyCapsule>, NonNull<c_void>),
) -> PyResult<Bound<'py, PyCapsule>> {
    table.provider_capsule(py, codec)
}

#[cfg(feature = "direct")]
fn provider_capsule<'py>(
    py: Python<'py>,
    table: &Arc<BaseFeatureTable>,
    (_capsule, codec): (Bound<'py, PyCapsule>, NonNull<c_void>),
) -> PyResult<Bound<'py, PyCapsule>> {
    use datafusion_ffi::proto::logical_extension_codec::FFI_LogicalExtensionCodec;
    use datafusion_ffi::table_provider::FFI_TableProvider;
    use pyo3::exceptions::PyImportError;

    // SAFETY: the capsule name guarantees the type, and the capsule outlives this borrow.
    let codec = unsafe { codec.cast::<FFI_LogicalExtensionCodec>().as_ref() };
    let (found, expected) = (unsafe { (codec.version)() }, datafusion_ffi::version());
    if found != expected {
        return Err(PyImportError::new_err(format!(
            "the session uses DataFusion {found}, but gamma-lake was built with DataFusion {expected}; install a datafusion package with major \
             version {expected}"
        )));
    }
    // Queries move to the core's runtime when they execute, so no runtime is needed here.
    let provider = FFI_TableProvider::new_with_ffi_codec(table.clone(), true, None, codec.clone());
    PyCapsule::new_with_value(py, provider, c"datafusion_table_provider")
}

#[cfg(feature = "capi")]
pub use crate::capi::{live_streams, ordered_scan_fallbacks, sorted_scans};
#[cfg(feature = "direct")]
pub use gamma_lake::{live_streams, ordered_scan_fallbacks, sorted_scans};

/// A lock made by a Python callable that takes the table location and returns a context
/// manager.
#[cfg(feature = "direct")]
struct PyLock {
    factory: Py<PyAny>,
}

#[cfg(feature = "direct")]
struct PyGuard {
    context: Py<PyAny>,
}

#[cfg(feature = "direct")]
impl TableLock for PyLock {
    fn acquire(&self, target: &str) -> Result<Box<dyn LockGuard>, LockError> {
        Python::attach(|py| {
            let context = self.factory.call1(py, (target,))?;
            context.call_method0(py, "__enter__")?;
            Ok(Box::new(PyGuard { context }) as Box<dyn LockGuard>)
        })
        .map_err(|e: PyErr| Box::new(e) as LockError)
    }
}

#[cfg(feature = "direct")]
impl LockGuard for PyGuard {
    fn release(self: Box<Self>) -> Result<(), LockError> {
        Python::attach(|py| {
            self.context.call_method1(py, "__exit__", (py.None(), py.None(), py.None()))?;
            Ok(())
        })
        .map_err(|e: PyErr| Box::new(e) as LockError)
    }
}

/// Features of a lake as a DataFusion table, for datafusion-python's
/// `SessionContext.register_table`.
#[pyclass(frozen, module = "gammalake.gammalake")]
pub struct FeatureTable {
    inner: Arc<BaseFeatureTable>,
}

#[pymethods]
impl FeatureTable {
    #[getter]
    fn schema(&self) -> ArrowSchema {
        ArrowSchema {
            schema: table_schema(&self.inner),
        }
    }

    /// Names of the features the table reads.
    #[getter]
    fn features(&self) -> Vec<String> {
        feature_names(&self.inner)
    }

    /// The table as a `datafusion_table_provider` capsule for `session`, a datafusion-python
    /// `SessionContext` of the same DataFusion major version.
    fn __datafusion_table_provider__<'py>(&self, py: Python<'py>, session: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyCapsule>> {
        provider_capsule(py, &self.inner, session_codec(&session)?)
    }
}

/// The logical extension codec of a datafusion-python session, which the capsule keeps alive.
fn session_codec<'py>(session: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyCapsule>, NonNull<c_void>)> {
    const CODEC: &CStr = c"datafusion_logical_extension_codec";
    let capsule = session.call_method0("__datafusion_logical_extension_codec__")?.cast_into::<PyCapsule>()?;
    // SAFETY: the name is read while the capsule is alive.
    let name = capsule.name()?.map(|n| unsafe { n.as_cstr() });
    if name != Some(CODEC) {
        return Err(PyValueError::new_err(format!(
            "expected a {CODEC:?} capsule from the session, got {name:?}"
        )));
    }
    let codec = capsule.pointer_checked(Some(CODEC))?;
    Ok((capsule, codec))
}
