//! Python bindings: `gammalake.gammalake`.
//!
//! Results are exported through the Arrow PyCapsule interface, so any consumer of
//! `__arrow_c_stream__` (polars, pyarrow, nanoarrow, duckdb) can read them without a
//! dependency on this module. The Polars-facing API lives in `gammalake/native.py`.
//!
//! The extension reads and writes lakes through `libgamma_lake_capi` with the `capi`
//! feature, and through the `gamma_lake` crate compiled in with `direct`.

use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use arrow_array::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow_array::{make_array, new_empty_array, ArrayRef, RecordBatchReader};
use arrow_schema::{DataType, Schema, SchemaRef};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

#[cfg(feature = "capi")]
mod capi;
mod lake;

pub use lake::{FeatureTable, Lake};

// The resolution switch picks the route at build time: `capi` calls through
// libgamma_lake_capi (bundled or external), `direct` compiles the Rust crate in.
#[cfg(feature = "capi")]
use crate::capi::{to_py, Dnf, Error, Op, Term};
#[cfg(feature = "direct")]
use crate::lake::to_py;
#[cfg(feature = "direct")]
use gamma_lake::{Dnf, Error, Op, Term};

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

pyo3::import_exception!(gammalake, MissingFeaturesException);
pyo3::import_exception!(gammalake, MissingOrMisregisteredSignalsException);
pyo3::import_exception!(gammalake, UninitializedDeltaLakeException);
pyo3::import_exception!(gammalake, UnsupportedError);
pyo3::import_exception!(gammalake, ConflictError);
pyo3::import_exception!(gammalake, PartialWriteError);

/// An Arrow schema exported through `__arrow_c_schema__`.
#[pyclass(frozen, module = "gammalake.gammalake")]
pub struct ArrowSchema {
    pub schema: SchemaRef,
}

pub fn export_schema<'py>(py: Python<'py>, schema: &SchemaRef) -> PyResult<Bound<'py, PyCapsule>> {
    let ffi = FFI_ArrowSchema::try_from(schema.as_ref()).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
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
pub struct ArrowStream {
    schema: SchemaRef,
    stream: Mutex<Option<Box<dyn RecordBatchReader + Send>>>,
}

impl ArrowStream {
    pub fn new(stream: impl RecordBatchReader + Send + 'static) -> Self {
        Self {
            schema: stream.schema(),
            stream: Mutex::new(Some(Box::new(stream))),
        }
    }
}

#[pymethods]
impl ArrowStream {
    /// Schema of the batches, available without consuming the stream.
    #[getter]
    fn schema(&self) -> ArrowSchema {
        ArrowSchema { schema: self.schema.clone() }
    }

    fn __arrow_c_schema__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyCapsule>> {
        export_schema(py, &self.schema)
    }

    /// Hands the stream to the consumer. `requested_schema` is ignored.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(&self, py: Python<'py>, requested_schema: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyCapsule>> {
        let _ = requested_schema;
        let stream = self
            .stream
            .lock()
            .map_err(|_| PyRuntimeError::new_err("stream lock poisoned"))?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("stream already consumed"))?;
        let ffi = FFI_ArrowArrayStream::new(stream);
        PyCapsule::new_with_value(py, ffi, c"arrow_array_stream")
    }

    /// Whether `__arrow_c_stream__` has already been called.
    #[getter]
    fn consumed(&self) -> bool {
        self.stream.lock().map(|s| s.is_none()).unwrap_or(true)
    }
}

/// Imports a predicate given as `[[(column, op, values_or_None), ...], ...]`.
pub fn import_dnf(predicate: Option<&Bound<'_, PyAny>>) -> PyResult<Dnf> {
    let Some(predicate) = predicate else {
        return Ok(Dnf::default());
    };
    let mut conjunctions = vec![];
    for conjunction in predicate.try_iter()? {
        let mut terms = vec![];
        for term in conjunction?.try_iter()? {
            let (column, op, values): (String, String, Option<Bound<'_, PyAny>>) = term?.extract()?;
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
pub fn import_array(values: &Bound<'_, PyAny>) -> PyResult<ArrayRef> {
    if !values.hasattr("__arrow_c_array__")? {
        return Err(PyTypeError::new_err(format!(
            "predicate values must implement __arrow_c_array__ (e.g. pyarrow.Array), got {}",
            values.get_type().name()?
        )));
    }
    let (schema_capsule, array_capsule) = values
        .call_method0("__arrow_c_array__")?
        .extract::<(Bound<'_, PyCapsule>, Bound<'_, PyCapsule>)>()
        .map_err(|_| PyTypeError::new_err("__arrow_c_array__ must return a (schema, array) capsule pair"))?;
    let schema_ptr: NonNull<FFI_ArrowSchema> = schema_capsule.pointer_checked(Some(c"arrow_schema"))?.cast();
    let array_ptr: NonNull<FFI_ArrowArray> = array_capsule.pointer_checked(Some(c"arrow_array"))?.cast();
    // SAFETY: the capsule names guarantee the pointee types. Both structs are moved out
    // and replaced by released ones, so the capsule destructors only free the allocations.
    unsafe {
        if schema_ptr.as_ref().release.is_none() || array_ptr.as_ref().is_released() {
            return Err(PyValueError::new_err("__arrow_c_array__ returned a released schema or array"));
        }
        let schema = std::ptr::replace(schema_ptr.as_ptr(), FFI_ArrowSchema::empty());
        let array = std::ptr::replace(array_ptr.as_ptr(), FFI_ArrowArray::empty());
        let data = from_ffi(array, &schema).map_err(|e| to_py(Error::Arrow(e)))?;
        Ok(make_array(data))
    }
}

/// Imports an object implementing `__arrow_c_stream__` as a reader of its batches.
pub fn import_stream(data: &Bound<'_, PyAny>) -> PyResult<ArrowArrayStreamReader> {
    if !data.hasattr("__arrow_c_stream__")? {
        return Err(PyTypeError::new_err(format!(
            "input must implement __arrow_c_stream__ (e.g. polars.DataFrame), got {}",
            data.get_type().name()?
        )));
    }
    let capsule = data.call_method0("__arrow_c_stream__")?.cast_into::<PyCapsule>()?;
    let ptr: NonNull<FFI_ArrowArrayStream> = capsule.pointer_checked(Some(c"arrow_array_stream"))?.cast();
    // SAFETY: the capsule name guarantees the pointee type. The stream is moved out and
    // replaced by a released one, so the capsule destructor only frees the allocation.
    unsafe {
        if ptr.as_ref().release.is_none() {
            return Err(PyValueError::new_err("__arrow_c_stream__ returned a released stream"));
        }
        ArrowArrayStreamReader::from_raw(ptr.as_ptr()).map_err(|e| to_py(Error::Arrow(e)))
    }
}

/// Imports an object implementing `__arrow_c_schema__`.
pub fn import_schema(schema: &Bound<'_, PyAny>) -> PyResult<SchemaRef> {
    if !schema.hasattr("__arrow_c_schema__")? {
        return Err(PyTypeError::new_err(format!(
            "index_schema must implement __arrow_c_schema__ (e.g. pyarrow.Schema), got {}",
            schema.get_type().name()?
        )));
    }
    let capsule = schema.call_method0("__arrow_c_schema__")?.cast_into::<PyCapsule>()?;
    let ptr: NonNull<FFI_ArrowSchema> = capsule.pointer_checked(Some(c"arrow_schema"))?.cast();
    // SAFETY: the capsule name guarantees the pointee type.
    if unsafe { ptr.as_ref() }.release.is_none() {
        return Err(PyValueError::new_err("the Arrow schema capsule has already been consumed"));
    }
    // SAFETY: the schema is live (checked above) and only borrowed.
    let schema = unsafe { Schema::try_from(ptr.as_ref()) }.map_err(|e| to_py(Error::Arrow(e)))?;
    Ok(Arc::new(schema))
}

/// Package version of the native library.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Number of native streams not yet released, for leak tests.
#[pyfunction]
fn _live_streams() -> usize {
    lake::live_streams()
}

/// Number of table scans sorted because their rows arrived out of key order, for tests of
/// ordered reads.
#[pyfunction]
fn _sorted_scans() -> usize {
    lake::sorted_scans()
}

/// Number of ordered scans of Delta tables that scanned without reading files in key order,
/// for tests of ordered reads.
#[pyfunction]
fn _ordered_scan_fallbacks() -> usize {
    lake::ordered_scan_fallbacks()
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
