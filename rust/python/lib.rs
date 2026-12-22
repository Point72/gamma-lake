//! Python bindings: `gammalake.gammalake`.
//!
//! Results are exported through the Arrow PyCapsule interface, so any consumer of
//! `__arrow_c_stream__` (polars, pyarrow, nanoarrow, duckdb) can read them without a
//! dependency on this module. The Polars-facing API lives in `gammalake/native.py`.

use std::collections::HashMap;
use std::ffi::CStr;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use datafusion_ffi::proto::logical_extension_codec::FFI_LogicalExtensionCodec;
use datafusion_ffi::table_provider::FFI_TableProvider;
use gamma_lake::arrow::array::{make_array, new_empty_array, ArrayRef};
use gamma_lake::arrow::datatypes::{DataType, Schema, SchemaRef};
use gamma_lake::arrow::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use gamma_lake::arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use gamma_lake::arrow::record_batch::{RecordBatch, RecordBatchReader};
use gamma_lake::datafusion::catalog::TableProvider;
use gamma_lake::{
    AddOptions, Annotation, BatchStream, DeltaOptions, DeltaStore, Dnf, Error, Expression,
    FeatureTable as CoreFeatureTable, Lake as CoreLake, LakeOptions, LockError, LockGuard, Op,
    OverlapMode, SelectedFeature, SignalType, TableLock, Term,
};
use pyo3::exceptions::{PyImportError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pyo3::import_exception!(gammalake, MissingFeaturesException);
pyo3::import_exception!(gammalake, MissingOrMisregisteredSignalsException);
pyo3::import_exception!(gammalake, UninitializedDeltaLakeException);
pyo3::import_exception!(gammalake, UnsupportedError);
pyo3::import_exception!(gammalake, ConflictError);
pyo3::import_exception!(gammalake, PartialWriteError);

/// The exception a Python lock raised, if `error` is one.
fn lock_exception(error: &Error) -> Option<PyErr> {
    let Error::Lock { source, .. } = error else {
        return None;
    };
    let error = source.downcast_ref::<PyErr>()?;
    Some(Python::attach(|py| error.clone_ref(py)))
}

/// The kind of the first I/O error in the chain from `error`.
fn io_error_kind(mut error: &(dyn std::error::Error + 'static)) -> Option<std::io::ErrorKind> {
    loop {
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            return Some(io.kind());
        }
        error = error.source()?;
    }
}

fn to_py(error: Error) -> PyErr {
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
        Error::Unsupported {
            feature,
            signal_type,
        } => UnsupportedError::new_err((message, feature, signal_type)),
        Error::UnsupportedInput(_) => UnsupportedError::new_err(message),
        Error::Conflict { table } => ConflictError::new_err((message, table)),
        // Rolled back, so raise what the write failed with, as when it commits nothing.
        Error::Write {
            phase,
            committed,
            source,
        } if committed.is_empty() => {
            let error = to_py(*source);
            Python::attach(|py| {
                let note = format!("The write failed while {phase}.");
                error.value(py).call_method1("add_note", (note,)).ok();
            });
            error
        }
        // Chains any lock exception as `__cause__`.
        Error::Write {
            phase,
            committed,
            source,
        } => {
            let error = PartialWriteError::new_err((message, phase, committed));
            Python::attach(|py| error.set_cause(py, lock_exception(&source)));
            error
        }
        Error::InvalidPredicate(_) | Error::InvalidArgument(_) => PyValueError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

/// An Arrow schema exported through `__arrow_c_schema__`.
#[pyclass(frozen, module = "gammalake.gammalake")]
struct ArrowSchema {
    schema: SchemaRef,
}

fn export_schema<'py>(py: Python<'py>, schema: &SchemaRef) -> PyResult<Bound<'py, PyCapsule>> {
    let ffi = FFI_ArrowSchema::try_from(schema.as_ref())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    PyCapsule::new_with_value(py, ffi, c"arrow_schema")
}

#[pymethods]
impl ArrowSchema {
    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        export_schema(py, &self.schema)
    }

    fn __repr__(&self) -> String {
        format!("ArrowSchema({})", self.schema)
    }
}

/// A single-use stream of record batches exported through `__arrow_c_stream__`.
#[pyclass(frozen, module = "gammalake.gammalake")]
struct ArrowStream {
    schema: SchemaRef,
    stream: Mutex<Option<BatchStream>>,
}

impl ArrowStream {
    fn new(stream: BatchStream) -> Self {
        Self {
            schema: stream.schema(),
            stream: Mutex::new(Some(stream)),
        }
    }
}

#[pymethods]
impl ArrowStream {
    /// Schema of the batches, available without consuming the stream.
    #[getter]
    fn schema(&self) -> ArrowSchema {
        ArrowSchema {
            schema: self.schema.clone(),
        }
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        export_schema(py, &self.schema)
    }

    /// Hands the stream to the consumer. `requested_schema` is ignored.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let stream = self
            .stream
            .lock()
            .map_err(|_| PyRuntimeError::new_err("stream lock poisoned"))?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("stream already consumed"))?;
        let ffi = FFI_ArrowArrayStream::new(Box::new(stream));
        PyCapsule::new_with_value(py, ffi, c"arrow_array_stream")
    }

    /// Whether `__arrow_c_stream__` has already been called.
    #[getter]
    fn consumed(&self) -> bool {
        self.stream.lock().map(|s| s.is_none()).unwrap_or(true)
    }
}

/// Imports a predicate given as `[[(column, op, values_or_None), ...], ...]`.
fn import_dnf(predicate: Option<&Bound<'_, PyAny>>) -> PyResult<Dnf> {
    let Some(predicate) = predicate else {
        return Ok(Dnf::default());
    };
    let mut conjunctions = vec![];
    for conjunction in predicate.try_iter()? {
        let mut terms = vec![];
        for term in conjunction?.try_iter()? {
            let (column, op, values): (String, String, Option<Bound<'_, PyAny>>) =
                term?.extract()?;
            let op = op.parse::<Op>().map_err(to_py)?;
            let values = match values {
                Some(values) => import_array(&values)?,
                None => new_empty_array(&DataType::Null),
            };
            terms.push(Term { column, op, values });
        }
        conjunctions.push(terms);
    }
    Ok(Dnf(conjunctions))
}

/// Imports an object implementing `__arrow_c_array__`, taking ownership of its data.
fn import_array(values: &Bound<'_, PyAny>) -> PyResult<ArrayRef> {
    if !values.hasattr("__arrow_c_array__")? {
        return Err(PyTypeError::new_err(format!(
            "predicate values must implement __arrow_c_array__ (e.g. pyarrow.Array), got {}",
            values.get_type().name()?
        )));
    }
    let (schema_capsule, array_capsule) = values
        .call_method0("__arrow_c_array__")?
        .extract::<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)>()
        .map_err(|_| {
            PyTypeError::new_err("__arrow_c_array__ must return a (schema, array) capsule pair")
        })?;
    let schema_ptr: NonNull<FFI_ArrowSchema> = schema_capsule
        .pointer_checked(Some(c"arrow_schema"))?
        .cast();
    let array_ptr: NonNull<FFI_ArrowArray> =
        array_capsule.pointer_checked(Some(c"arrow_array"))?.cast();
    // SAFETY: the capsule names guarantee the pointee types. Both structs are moved out
    // and replaced by released ones, so the capsule destructors only free the allocations.
    unsafe {
        if schema_ptr.as_ref().release.is_none() || array_ptr.as_ref().is_released() {
            return Err(PyValueError::new_err(
                "__arrow_c_array__ returned a released schema or array",
            ));
        }
        let schema = std::ptr::replace(schema_ptr.as_ptr(), FFI_ArrowSchema::empty());
        let array = std::ptr::replace(array_ptr.as_ptr(), FFI_ArrowArray::empty());
        let data = from_ffi(array, &schema).map_err(|e| to_py(Error::Arrow(e)))?;
        Ok(make_array(data))
    }
}

/// Imports an object implementing `__arrow_c_stream__` as a reader of its batches.
fn import_stream(data: &Bound<'_, PyAny>) -> PyResult<ArrowArrayStreamReader> {
    if !data.hasattr("__arrow_c_stream__")? {
        return Err(PyTypeError::new_err(format!(
            "input must implement __arrow_c_stream__ (e.g. polars.DataFrame), got {}",
            data.get_type().name()?
        )));
    }
    let capsule = data
        .call_method0("__arrow_c_stream__")?
        .cast_into::<PyCapsule>()?;
    let ptr: NonNull<FFI_ArrowArrayStream> =
        capsule.pointer_checked(Some(c"arrow_array_stream"))?.cast();
    // SAFETY: the capsule name guarantees the pointee type. The stream is moved out and
    // replaced by a released one, so the capsule destructor only frees the allocation.
    unsafe {
        if ptr.as_ref().release.is_none() {
            return Err(PyValueError::new_err(
                "__arrow_c_stream__ returned a released stream",
            ));
        }
        ArrowArrayStreamReader::from_raw(ptr.as_ptr()).map_err(|e| to_py(Error::Arrow(e)))
    }
}

/// Imports an object implementing `__arrow_c_schema__`.
fn import_schema(schema: &Bound<'_, PyAny>) -> PyResult<SchemaRef> {
    if !schema.hasattr("__arrow_c_schema__")? {
        return Err(PyTypeError::new_err(format!(
            "index_schema must implement __arrow_c_schema__ (e.g. pyarrow.Schema), got {}",
            schema.get_type().name()?
        )));
    }
    let capsule = schema
        .call_method0("__arrow_c_schema__")?
        .cast_into::<PyCapsule>()?;
    let ptr: NonNull<FFI_ArrowSchema> = capsule.pointer_checked(Some(c"arrow_schema"))?.cast();
    // SAFETY: the capsule name guarantees the pointee type.
    if unsafe { ptr.as_ref() }.release.is_none() {
        return Err(PyValueError::new_err(
            "the Arrow schema capsule has already been consumed",
        ));
    }
    // SAFETY: the schema is live (checked above) and only borrowed.
    let schema = unsafe { Schema::try_from(ptr.as_ref()) }.map_err(|e| to_py(Error::Arrow(e)))?;
    Ok(Arc::new(schema))
}

/// A `gammalake.DeltaOptions`, read from its attributes.
#[derive(FromPyObject)]
struct PyDeltaOptions {
    compression: String,
    target_file_size: u64,
    storage_options: HashMap<String, String>,
}

/// A lock made by a Python callable that takes the table location and returns a context
/// manager.
struct PyLock {
    factory: Py<PyAny>,
}

struct PyGuard {
    context: Py<PyAny>,
}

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

impl LockGuard for PyGuard {
    fn release(self: Box<Self>) -> Result<(), LockError> {
        Python::attach(|py| {
            self.context
                .call_method1(py, "__exit__", (py.None(), py.None(), py.None()))?;
            Ok(())
        })
        .map_err(|e: PyErr| Box::new(e) as LockError)
    }
}

type SelectedRow = (String, String, String, Option<String>);

fn selected(rows: Vec<SelectedRow>) -> Vec<SelectedFeature> {
    rows.into_iter()
        .map(
            |(name, table_addr, signal_type, feature_params)| SelectedFeature {
                name,
                table_addr,
                signal_type,
                feature_params,
            },
        )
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

fn batch_stream(batch: RecordBatch) -> ArrowStream {
    ArrowStream::new(BatchStream::from_batches(batch.schema(), vec![batch]))
}

/// A gamma-lake opened by the native core. Every call reads the latest table versions.
#[pyclass(frozen, module = "gammalake.gammalake")]
struct Lake {
    inner: CoreLake,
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
        lineage_path = None,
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
        lineage_path: Option<String>,
    ) -> PyResult<Self> {
        let index_schema = index_schema.as_ref().map(import_schema).transpose()?;
        let mut options = LakeOptions::default();
        options.primary_sort_key = primary_sort_key.unwrap_or(options.primary_sort_key);
        options.index_path = index_path.unwrap_or(options.index_path);
        options.feature_metadata_path =
            feature_metadata_path.unwrap_or(options.feature_metadata_path);
        options.table_metadata_path = table_metadata_path.unwrap_or(options.table_metadata_path);
        options.batch_size = batch_size.unwrap_or(options.batch_size);
        options.validate = validate;
        options.table_name_prefix = table_name_prefix.unwrap_or(options.table_name_prefix);
        options.lock = lock.map(|factory| Arc::new(PyLock { factory }) as Arc<dyn TableLock>);
        options.memory_limit = memory_limit;
        options.transaction_log_path = transaction_log_path.unwrap_or(options.transaction_log_path);
        options.lineage_path = lineage_path.unwrap_or(options.lineage_path);
        let mut delta = DeltaOptions::default();
        if let Some(o) = delta_options {
            delta.compression = o.compression;
            delta.target_file_size = o.target_file_size;
            delta.storage_options = o.storage_options;
        }
        let inner = py
            .detach(|| {
                let store = DeltaStore::new(&base_path, delta)?;
                match index_schema {
                    Some(schema) => gamma_lake::create(store, schema, options),
                    None => gamma_lake::open(store, options),
                }
            })
            .map_err(to_py)?;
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
        lineage = None,
    ))]
    #[allow(clippy::too_many_arguments)]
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
        lineage: Option<String>,
    ) -> PyResult<()> {
        let mut options = AddOptions::default();
        options.lineage = lineage;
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
            other => {
                return Err(PyValueError::new_err(format!(
                    "overlap_mode must be 'copy' or 'merge', got {other:?}"
                )))
            }
        };
        options.feature_params = feature_params;
        let reader = import_stream(&data)?;
        py.detach(|| self.inner.add(reader.collect::<Result<_, _>>()?, &options))
            .map_err(to_py)
    }

    /// Adds the sort keys of `data` to the index without features.
    #[pyo3(signature = (data, *, lineage = None))]
    fn add_index_rows(
        &self,
        py: Python<'_>,
        data: Bound<'_, PyAny>,
        lineage: Option<String>,
    ) -> PyResult<()> {
        let reader = import_stream(&data)?;
        py.detach(|| {
            self.inner
                .add_index_rows_with_lineage(reader.collect::<Result<_, _>>()?, lineage)
        })
        .map_err(to_py)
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
    fn feature_table(
        &self,
        py: Python<'_>,
        features: Vec<String>,
        targets: Option<Vec<String>>,
    ) -> PyResult<FeatureTable> {
        let targets = targets.unwrap_or_default();
        py.detach(|| {
            let features: Vec<&str> = features.iter().map(String::as_str).collect();
            let targets: Vec<&str> = targets.iter().map(String::as_str).collect();
            self.inner.feature_table(&features, &targets)
        })
        .map(|table| FeatureTable {
            inner: Arc::new(table),
        })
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
    fn resolve(
        &self,
        py: Python<'_>,
        features: Vec<String>,
        targets: Option<Vec<String>>,
    ) -> PyResult<Vec<SelectedRow>> {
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
    fn resolve_versions(
        &self,
        py: Python<'_>,
        features: Vec<(String, i64)>,
    ) -> PyResult<Vec<SelectedRow>> {
        py.detach(|| {
            let features: Vec<(&str, i64)> =
                features.iter().map(|(n, v)| (n.as_str(), *v)).collect();
            self.inner.resolve_versions(&features)
        })
        .map(selected_rows)
        .map_err(to_py)
    }

    /// Reads the features that `(name, table_addr, signal_type, feature_params)` rows of
    /// the feature metadata describe.
    #[pyo3(signature = (features, predicate = None))]
    fn read_selected(
        &self,
        py: Python<'_>,
        features: Vec<SelectedRow>,
        predicate: Option<Bound<'_, PyAny>>,
    ) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        let features = selected(features);
        py.detach(|| self.inner.read_selected(&features, &dnf))
            .map(ArrowStream::new)
            .map_err(to_py)
    }

    fn read_selected_schema(
        &self,
        py: Python<'_>,
        features: Vec<SelectedRow>,
    ) -> PyResult<ArrowSchema> {
        let features = selected(features);
        py.detach(|| self.inner.read_selected_schema(&features))
            .map(|schema| ArrowSchema { schema })
            .map_err(to_py)
    }

    #[pyo3(signature = (predicate = None))]
    fn index(&self, py: Python<'_>, predicate: Option<Bound<'_, PyAny>>) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.index(&dnf))
            .map(ArrowStream::new)
            .map_err(to_py)
    }

    #[pyo3(signature = (predicate = None))]
    fn feature_metadata(
        &self,
        py: Python<'_>,
        predicate: Option<Bound<'_, PyAny>>,
    ) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.feature_metadata(&dnf))
            .map(ArrowStream::new)
            .map_err(to_py)
    }

    #[pyo3(signature = (predicate = None))]
    fn table_metadata(
        &self,
        py: Python<'_>,
        predicate: Option<Bound<'_, PyAny>>,
    ) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.table_metadata(&dnf))
            .map(ArrowStream::new)
            .map_err(to_py)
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
    fn transaction_log(
        &self,
        py: Python<'_>,
        predicate: Option<Bound<'_, PyAny>>,
    ) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.transaction_log(&dnf))
            .map(ArrowStream::new)
            .map_err(to_py)
    }

    fn transaction_log_schema(&self, py: Python<'_>) -> PyResult<ArrowSchema> {
        py.detach(|| self.inner.transaction_log_schema())
            .map(|schema| ArrowSchema { schema })
            .map_err(to_py)
    }

    /// Rows of the lineage table; none when the lake has no lineage table yet.
    #[pyo3(signature = (predicate = None))]
    fn lineage(
        &self,
        py: Python<'_>,
        predicate: Option<Bound<'_, PyAny>>,
    ) -> PyResult<ArrowStream> {
        let dnf = import_dnf(predicate.as_ref())?;
        py.detach(|| self.inner.lineage(&dnf))
            .map(ArrowStream::new)
            .map_err(to_py)
    }

    fn lineage_schema(&self, py: Python<'_>) -> PyResult<ArrowSchema> {
        py.detach(|| self.inner.lineage_schema())
            .map(|schema| ArrowSchema { schema })
            .map_err(to_py)
    }

    /// The latest version of every feature, one metadata row each.
    fn latest_features(&self, py: Python<'_>) -> PyResult<ArrowStream> {
        py.detach(|| self.inner.latest_features())
            .map(ArrowStream::new)
            .map_err(to_py)
    }

    /// Sets comments and tags; each row is `(feature_name, table_addr, comment, tags)` and
    /// `None` keeps the stored value or, for `table_addr`, selects the latest version.
    fn annotate(&self, py: Python<'_>, annotations: Vec<AnnotationRow>) -> PyResult<()> {
        let annotations: Vec<Annotation> = annotations.into_iter().map(annotation).collect();
        py.detach(|| self.inner.annotate(&annotations))
            .map_err(to_py)
    }

    /// Registers runtime-computed features; each row is
    /// `(feature_name, expression, root_names)`.
    #[pyo3(signature = (expressions, owner, lineage = None))]
    fn add_expressions(
        &self,
        py: Python<'_>,
        expressions: Vec<(String, String, Vec<String>)>,
        owner: &str,
        lineage: Option<String>,
    ) -> PyResult<()> {
        let expressions: Vec<Expression> = expressions
            .into_iter()
            .map(|(name, expression, roots)| Expression {
                name,
                expression,
                roots,
            })
            .collect();
        py.detach(|| {
            self.inner
                .add_expressions_with_lineage(&expressions, owner, lineage)
        })
        .map_err(to_py)
    }

    /// The comment and tags of each `(feature_name, table_addr)`.
    fn annotations(
        &self,
        py: Python<'_>,
        features: Vec<(String, String)>,
    ) -> PyResult<ArrowStream> {
        py.detach(|| {
            let pairs: Vec<(&str, &str)> = features
                .iter()
                .map(|(n, a)| (n.as_str(), a.as_str()))
                .collect();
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
    #[pyo3(signature = (features, lineage = None))]
    fn consolidate(
        &self,
        py: Python<'_>,
        features: Vec<String>,
        lineage: Option<String>,
    ) -> PyResult<Option<String>> {
        py.detach(|| {
            let features: Vec<&str> = features.iter().map(String::as_str).collect();
            self.inner.consolidate_with_lineage(&features, lineage)
        })
        .map_err(to_py)
    }
}

/// Package version of the native library.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Features of a lake as a DataFusion table, for datafusion-python's
/// `SessionContext.register_table`.
#[pyclass(frozen, module = "gammalake.gammalake")]
struct FeatureTable {
    inner: Arc<CoreFeatureTable>,
}

#[pymethods]
impl FeatureTable {
    #[getter]
    fn schema(&self) -> ArrowSchema {
        ArrowSchema {
            schema: self.inner.schema(),
        }
    }

    /// Names of the features the table reads.
    #[getter]
    fn features(&self) -> Vec<String> {
        self.inner
            .features()
            .iter()
            .map(|f| f.name.clone())
            .collect()
    }

    /// The table as a `datafusion_table_provider` capsule for `session`, a datafusion-python
    /// `SessionContext` of the same DataFusion major version.
    fn __datafusion_table_provider__<'py>(
        &self,
        py: Python<'py>,
        session: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let codec = session_codec(&session)?;
        // Queries move to the core's runtime when they execute, so no runtime is needed here.
        let provider = FFI_TableProvider::new_with_ffi_codec(self.inner.clone(), true, None, codec);
        PyCapsule::new_with_value(py, provider, c"datafusion_table_provider")
    }
}

/// The logical extension codec of a datafusion-python session.
fn session_codec(session: &Bound<'_, PyAny>) -> PyResult<FFI_LogicalExtensionCodec> {
    const CODEC: &CStr = c"datafusion_logical_extension_codec";
    let capsule = session
        .call_method0("__datafusion_logical_extension_codec__")?
        .cast_into::<PyCapsule>()?;
    // SAFETY: the name is read while the capsule is alive.
    let name = capsule.name()?.map(|n| unsafe { n.as_cstr() });
    if name != Some(CODEC) {
        return Err(PyValueError::new_err(format!(
            "expected a {CODEC:?} capsule from the session, got {name:?}"
        )));
    }
    let data: NonNull<FFI_LogicalExtensionCodec> = capsule.pointer_checked(Some(CODEC))?.cast();
    // SAFETY: the capsule name guarantees the type, and the capsule outlives this borrow.
    let codec = unsafe { data.as_ref() };
    let (found, expected) = (unsafe { (codec.version)() }, datafusion_ffi::version());
    if found != expected {
        return Err(PyImportError::new_err(format!(
            "the session uses DataFusion {found}, but gamma-lake was built with DataFusion \
             {expected}; install a datafusion package with major version {expected}"
        )));
    }
    Ok(codec.clone())
}

/// Number of native streams not yet released, for leak tests.
#[pyfunction]
fn _live_streams() -> usize {
    gamma_lake::live_streams()
}

/// Number of table scans sorted because their rows arrived out of key order, for tests of
/// ordered reads.
#[pyfunction]
fn _sorted_scans() -> usize {
    gamma_lake::sorted_scans()
}

/// Number of ordered scans of Delta tables that scanned without reading files in key order,
/// for tests of ordered reads.
#[pyfunction]
fn _ordered_scan_fallbacks() -> usize {
    gamma_lake::ordered_scan_fallbacks()
}

#[pymodule]
fn gammalake(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(_live_streams, m)?)?;
    m.add_function(wrap_pyfunction!(_sorted_scans, m)?)?;
    m.add_function(wrap_pyfunction!(_ordered_scan_fallbacks, m)?)?;
    m.add_class::<Lake>()?;
    m.add_class::<FeatureTable>()?;
    m.add_class::<ArrowStream>()?;
    m.add_class::<ArrowSchema>()?;
    Ok(())
}
