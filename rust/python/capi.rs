//! Bindings to `libgamma_lake_capi`. hatch-rs links the library and sets the
//! rpath, so no `#[link]` attribute is needed here.
//!
//! The safe wrappers below mirror the parts of the `gamma_lake` crate that the extension
//! uses, so the rest of the extension reads the same with either route.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::ptr::{null, null_mut, NonNull};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::ffi::{to_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchIterator};
use arrow_schema::{ArrowError, Schema, SchemaRef};
use pyo3::exceptions::{PyImportError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;

use crate::{
    ConflictError, MissingFeaturesException, MissingOrMisregisteredSignalsException, PartialWriteError, UninitializedDeltaLakeException,
    UnsupportedError,
};

#[repr(C)]
pub struct gamma_lake {
    _private: [u8; 0],
}

#[repr(C)]
pub struct gamma_lake_feature_table {
    _private: [u8; 0],
}

const OK: i32 = 0;
const ERR_INVALID_ARGUMENT: i32 = 1;
const ERR_NOT_INITIALIZED: i32 = 2;
const ERR_MISSING_FEATURES: i32 = 3;
const ERR_UNSUPPORTED: i32 = 4;
const ERR_INVALID_PREDICATE: i32 = 5;
const ERR_MISREGISTERED_TARGETS: i32 = 8;
const ERR_WRITE: i32 = 9;
const ERR_CONFLICT: i32 = 11;
const ERR_LOCK: i32 = 13;
const ERR_VERSION: i32 = 14;

const IO_KINDS: [(i32, std::io::ErrorKind); 14] = {
    use std::io::ErrorKind::*;
    [
        (1, Other),
        (2, NotFound),
        (3, PermissionDenied),
        (4, AlreadyExists),
        (5, ConnectionRefused),
        (6, ConnectionReset),
        (7, ConnectionAborted),
        (8, BrokenPipe),
        (9, Interrupted),
        (10, WouldBlock),
        (11, TimedOut),
        (12, OutOfMemory),
        (13, IsADirectory),
        (14, NotADirectory),
    ]
};

#[repr(C)]
pub struct gamma_lake_options {
    struct_size: usize,
    primary_sort_key: *const c_char,
    index_path: *const c_char,
    feature_metadata_path: *const c_char,
    table_metadata_path: *const c_char,
    transaction_log_path: *const c_char,
    table_name_prefix: *const c_char,
    compression: *const c_char,
    target_file_size: u64,
    batch_size: u64,
    validate: i32,
    storage_option_keys: *const *const c_char,
    storage_option_values: *const *const c_char,
    n_storage_options: usize,
    memory_limit: u64,
    lock: *const gamma_lake_lock,
    has_memory_limit: i32,
}

#[repr(C)]
pub struct gamma_lake_lock {
    struct_size: usize,
    context: *mut c_void,
    acquire: unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_void) -> *mut c_void,
    release: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void,
    error_message: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char,
    error_free: unsafe extern "C" fn(*mut c_void, *mut c_void),
    context_free: unsafe extern "C" fn(*mut c_void),
}

#[repr(C)]
pub struct gamma_lake_annotation {
    feature_name: *const c_char,
    table_addr: *const c_char,
    comment: *const c_char,
    tags: *const *const c_char,
    n_tags: usize,
}

#[repr(C)]
pub struct gamma_lake_add_options {
    struct_size: usize,
    owner: *const c_char,
    signal_type: i32,
    overlap_mode: i32,
    feature_params: *const c_char,
    reject_new_index_values: i32,
    annotations: *const gamma_lake_annotation,
    n_annotations: usize,
}

#[repr(C)]
pub struct gamma_lake_term {
    column: *const c_char,
    op: i32,
    values: *mut FFI_ArrowArray,
    values_schema: *mut FFI_ArrowSchema,
}

#[repr(C)]
pub struct gamma_lake_conjunction {
    terms: *const gamma_lake_term,
    n_terms: usize,
}

#[repr(C)]
pub struct gamma_lake_predicate {
    conjunctions: *const gamma_lake_conjunction,
    n_conjunctions: usize,
}

#[repr(C)]
pub struct gamma_lake_selected_feature {
    name: *const c_char,
    table_addr: *const c_char,
    signal_type: *const c_char,
    feature_params: *const c_char,
}

#[repr(C)]
pub struct gamma_lake_expression {
    name: *const c_char,
    expression: *const c_char,
    roots: *const *const c_char,
    n_roots: usize,
}

#[repr(C)]
pub struct gamma_lake_error_info {
    struct_size: usize,
    status: i32,
    cause_status: i32,
    message: *const c_char,
    cause_message: *const c_char,
    io_kind: i32,
    phase: *const c_char,
    committed: *const *const c_char,
    n_committed: usize,
    table: *const c_char,
    feature: *const c_char,
    signal_type: *const c_char,
    lock_error: *mut c_void,
}

type Stream = FFI_ArrowArrayStream;

extern "C" {
    pub fn gamma_lake_last_error_info(out: *mut gamma_lake_error_info) -> i32;
    pub fn gamma_lake_open_with_options(base_path: *const c_char, options: *const gamma_lake_options, out: *mut *mut gamma_lake) -> i32;
    pub fn gamma_lake_create_with_options(
        base_path: *const c_char,
        options: *const gamma_lake_options,
        index_schema: *mut FFI_ArrowSchema,
        out: *mut *mut gamma_lake,
    ) -> i32;
    pub fn gamma_lake_close(lake: *mut gamma_lake);
    pub fn gamma_lake_location(lake: *const gamma_lake) -> *const c_char;
    pub fn gamma_lake_primary_sort_key(lake: *const gamma_lake) -> *const c_char;
    pub fn gamma_lake_sort_keys(lake: *const gamma_lake, out: *mut FFI_ArrowSchema) -> i32;
    pub fn gamma_lake_add(lake: *const gamma_lake, input: *mut Stream, options: *const gamma_lake_add_options) -> i32;
    pub fn gamma_lake_add_index_rows(lake: *const gamma_lake, input: *mut Stream) -> i32;
    pub fn gamma_lake_read(
        lake: *const gamma_lake,
        features: *const *const c_char,
        n_features: usize,
        targets: *const *const c_char,
        n_targets: usize,
        predicate: *const gamma_lake_predicate,
        out: *mut Stream,
    ) -> i32;
    pub fn gamma_lake_resolve(
        lake: *const gamma_lake,
        features: *const *const c_char,
        n_features: usize,
        targets: *const *const c_char,
        n_targets: usize,
        out: *mut Stream,
    ) -> i32;
    pub fn gamma_lake_resolve_versions(
        lake: *const gamma_lake,
        features: *const *const c_char,
        versions: *const i64,
        n: usize,
        out: *mut Stream,
    ) -> i32;
    pub fn gamma_lake_read_selected(
        lake: *const gamma_lake,
        features: *const gamma_lake_selected_feature,
        n: usize,
        predicate: *const gamma_lake_predicate,
        out: *mut Stream,
    ) -> i32;
    pub fn gamma_lake_read_selected_schema(
        lake: *const gamma_lake,
        features: *const gamma_lake_selected_feature,
        n: usize,
        out: *mut FFI_ArrowSchema,
    ) -> i32;
    pub fn gamma_lake_index(lake: *const gamma_lake, predicate: *const gamma_lake_predicate, out: *mut Stream) -> i32;
    pub fn gamma_lake_feature_metadata(lake: *const gamma_lake, predicate: *const gamma_lake_predicate, out: *mut Stream) -> i32;
    pub fn gamma_lake_table_metadata(lake: *const gamma_lake, predicate: *const gamma_lake_predicate, out: *mut Stream) -> i32;
    pub fn gamma_lake_transaction_log(lake: *const gamma_lake, predicate: *const gamma_lake_predicate, out: *mut Stream) -> i32;
    pub fn gamma_lake_feature_metadata_schema(lake: *const gamma_lake, out: *mut FFI_ArrowSchema) -> i32;
    pub fn gamma_lake_table_metadata_schema(lake: *const gamma_lake, out: *mut FFI_ArrowSchema) -> i32;
    pub fn gamma_lake_transaction_log_schema(lake: *const gamma_lake, out: *mut FFI_ArrowSchema) -> i32;
    pub fn gamma_lake_latest_features(lake: *const gamma_lake, out: *mut Stream) -> i32;
    pub fn gamma_lake_annotate_many(lake: *const gamma_lake, annotations: *const gamma_lake_annotation, n: usize) -> i32;
    pub fn gamma_lake_add_expressions(lake: *const gamma_lake, expressions: *const gamma_lake_expression, n: usize, owner: *const c_char) -> i32;
    pub fn gamma_lake_annotations(
        lake: *const gamma_lake,
        features: *const *const c_char,
        table_addrs: *const *const c_char,
        n: usize,
        out: *mut Stream,
    ) -> i32;
    pub fn gamma_lake_describe(lake: *const gamma_lake, features: *const *const c_char, n: usize, out: *mut Stream) -> i32;
    pub fn gamma_lake_restore(lake: *const gamma_lake, at_micros: i64) -> i32;
    pub fn gamma_lake_sort_tables(lake: *const gamma_lake, out: *mut Stream) -> i32;
    pub fn gamma_lake_consolidate(lake: *const gamma_lake, features: *const *const c_char, n: usize, out: *mut *mut c_char) -> i32;
    pub fn gamma_lake_string_free(string: *mut c_char);
    pub fn gamma_lake_feature_table(
        lake: *const gamma_lake,
        features: *const *const c_char,
        n_features: usize,
        targets: *const *const c_char,
        n_targets: usize,
        out: *mut *mut gamma_lake_feature_table,
    ) -> i32;
    pub fn gamma_lake_feature_table_schema(table: *const gamma_lake_feature_table, out: *mut FFI_ArrowSchema) -> i32;
    pub fn gamma_lake_feature_table_features(table: *const gamma_lake_feature_table, out: *mut Stream) -> i32;
    pub fn gamma_lake_feature_table_provider(table: *const gamma_lake_feature_table, codec: *const c_void, out: *mut *mut c_void) -> i32;
    pub fn gamma_lake_table_provider_free(provider: *mut c_void);
    pub fn gamma_lake_feature_table_free(table: *mut gamma_lake_feature_table);
    pub fn gamma_lake_unstable_live_streams() -> usize;
    pub fn gamma_lake_unstable_sorted_scans() -> usize;
    pub fn gamma_lake_unstable_ordered_scan_fallbacks() -> usize;
}

/// The error a lock callback raised, as the library holds it.
struct LockFailure {
    error: PyErr,
    message: CString,
}

/// A failed call of the library, as `gamma_lake_last_error_info` describes it.
#[derive(Debug)]
pub struct CallError {
    status: i32,
    cause_status: i32,
    message: String,
    cause_message: String,
    io_kind: i32,
    phase: Option<String>,
    committed: Vec<String>,
    table: Option<String>,
    feature: Option<String>,
    signal_type: Option<String>,
    lock: Option<PyErr>,
}

/// An error of the library or of preparing a call to it.
#[derive(Debug)]
pub enum Error {
    Call(Box<CallError>),
    Arrow(ArrowError),
    UnsupportedInput(String),
    InvalidPredicate(String),
    InvalidArgument(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Call(e) => f.write_str(&e.message),
            Error::Arrow(e) => e.fmt(f),
            Error::UnsupportedInput(m) => write!(f, "unsupported input: {m}"),
            Error::InvalidPredicate(m) => write!(f, "invalid predicate: {m}"),
            Error::InvalidArgument(m) => write!(f, "invalid argument: {m}"),
        }
    }
}

impl From<ArrowError> for Error {
    fn from(error: ArrowError) -> Self {
        Error::Arrow(error)
    }
}

unsafe fn optional_string(ptr: *const c_char) -> Option<String> {
    (!ptr.is_null()).then(|| CStr::from_ptr(ptr).to_string_lossy().into_owned())
}

/// `Ok` for `GAMMA_LAKE_OK`, otherwise the details of the failed call.
fn check(status: i32) -> Result<(), Error> {
    if status == OK {
        return Ok(());
    }
    let mut info: gamma_lake_error_info = unsafe { std::mem::zeroed() };
    info.struct_size = size_of::<gamma_lake_error_info>();
    unsafe {
        assert_eq!(
            gamma_lake_last_error_info(&mut info),
            OK,
            "libgamma_lake_capi is older than this extension"
        );
        let committed = if info.n_committed == 0 {
            vec![]
        } else {
            std::slice::from_raw_parts(info.committed, info.n_committed)
                .iter()
                .filter_map(|t| optional_string(*t))
                .collect()
        };
        let lock = (!info.lock_error.is_null()).then(|| {
            let failure = &*info.lock_error.cast::<LockFailure>();
            Python::attach(|py| failure.error.clone_ref(py))
        });
        Err(Error::Call(Box::new(CallError {
            status,
            cause_status: info.cause_status,
            message: optional_string(info.message).unwrap_or_default(),
            cause_message: optional_string(info.cause_message).unwrap_or_default(),
            io_kind: info.io_kind,
            phase: optional_string(info.phase),
            committed,
            table: optional_string(info.table),
            feature: optional_string(info.feature),
            signal_type: optional_string(info.signal_type),
            lock,
        })))
    }
}

/// The exception of a failed call whose error, or whose write's cause, has `status` and
/// `message`.
fn cause_to_py(status: i32, message: String, e: &CallError) -> PyErr {
    if let (ERR_LOCK, Some(error)) = (status, &e.lock) {
        return Python::attach(|py| error.clone_ref(py));
    }
    if let Some((_, kind)) = IO_KINDS.iter().find(|(code, _)| *code == e.io_kind) {
        return std::io::Error::new(*kind, message).into();
    }
    match status {
        ERR_NOT_INITIALIZED => UninitializedDeltaLakeException::new_err(message),
        ERR_MISSING_FEATURES => MissingFeaturesException::new_err(message),
        ERR_MISREGISTERED_TARGETS => MissingOrMisregisteredSignalsException::new_err(message),
        ERR_UNSUPPORTED => match (&e.feature, &e.signal_type) {
            (Some(feature), Some(signal_type)) => UnsupportedError::new_err((message, feature.clone(), signal_type.clone())),
            _ => UnsupportedError::new_err(message),
        },
        ERR_CONFLICT => ConflictError::new_err((message, e.table.clone().unwrap_or_default())),
        ERR_INVALID_PREDICATE | ERR_INVALID_ARGUMENT => PyValueError::new_err(message),
        ERR_VERSION => PyImportError::new_err(message),
        _ => PyRuntimeError::new_err(message),
    }
}

pub fn to_py(error: Error) -> PyErr {
    let message = error.to_string();
    let e = match error {
        Error::Call(e) => e,
        Error::UnsupportedInput(_) => return UnsupportedError::new_err(message),
        Error::InvalidPredicate(_) | Error::InvalidArgument(_) => return PyValueError::new_err(message),
        Error::Arrow(_) => return PyRuntimeError::new_err(message),
    };
    if e.status != ERR_WRITE {
        return cause_to_py(e.status, message, &e);
    }
    let phase = e.phase.clone().unwrap_or_default();
    // Rolled back, so raise what the write failed with, as when it commits nothing.
    if e.committed.is_empty() {
        let error = cause_to_py(e.cause_status, e.cause_message.clone(), &e);
        Python::attach(|py| {
            let note = format!("The write failed while {phase}.");
            error.value(py).call_method1("add_note", (note,)).ok();
        });
        return error;
    }
    // Chains any lock exception as `__cause__`.
    let error = PartialWriteError::new_err((message, phase, e.committed.clone()));
    let cause = (e.cause_status == ERR_LOCK)
        .then(|| e.lock.as_ref().map(|l| Python::attach(|py| l.clone_ref(py))))
        .flatten();
    Python::attach(|py| error.set_cause(py, cause));
    error
}

/// NUL-terminated copies of some strings, with an array of pointers to them.
struct CStrings {
    _owned: Vec<CString>,
    ptrs: Vec<*const c_char>,
}

impl CStrings {
    fn new<S: AsRef<str>>(values: impl IntoIterator<Item = S>) -> Result<Self, Error> {
        let owned = values.into_iter().map(|v| c_string(v.as_ref())).collect::<Result<Vec<_>, _>>()?;
        let ptrs = owned.iter().map(|s| s.as_ptr()).collect();
        Ok(Self { _owned: owned, ptrs })
    }

    fn as_ptr(&self) -> *const *const c_char {
        self.ptrs.as_ptr()
    }

    fn len(&self) -> usize {
        self.ptrs.len()
    }
}

fn c_string(value: &str) -> Result<CString, Error> {
    CString::new(value).map_err(|_| Error::InvalidArgument(format!("{value:?} contains a NUL character")))
}

fn optional_c_string(value: Option<&str>) -> Result<Option<CString>, Error> {
    value.map(c_string).transpose()
}

fn c_ptr(value: &Option<CString>) -> *const c_char {
    value.as_ref().map_or(null(), |v| v.as_ptr())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    In,
    NotIn,
    IsNull,
    IsNotNull,
}

impl std::str::FromStr for Op {
    type Err = Error;

    fn from_str(op: &str) -> Result<Self, Error> {
        Ok(match op {
            "==" => Op::Eq,
            "!=" => Op::NotEq,
            "<" => Op::Lt,
            "<=" => Op::LtEq,
            ">" => Op::Gt,
            ">=" => Op::GtEq,
            "in" => Op::In,
            "not_in" => Op::NotIn,
            "is_null" => Op::IsNull,
            "is_not_null" => Op::IsNotNull,
            other => return Err(Error::InvalidPredicate(format!("unknown operator {other:?}"))),
        })
    }
}

pub struct Term {
    pub column: String,
    pub op: Op,
    pub values: ArrayRef,
}

#[derive(Default)]
pub struct Dnf(pub Vec<Vec<Term>>);

/// A predicate as the library takes it, with the strings and literals it points to.
struct Predicate {
    _columns: Vec<CString>,
    // Boxed so that the terms' pointers stay valid as the vectors grow.
    #[allow(clippy::vec_box)]
    _arrays: Vec<Box<FFI_ArrowArray>>,
    #[allow(clippy::vec_box)]
    _schemas: Vec<Box<FFI_ArrowSchema>>,
    _terms: Vec<Vec<gamma_lake_term>>,
    _conjunctions: Vec<gamma_lake_conjunction>,
    raw: gamma_lake_predicate,
}

impl Predicate {
    fn new(dnf: &Dnf) -> Result<Self, Error> {
        let (mut columns, mut arrays, mut schemas) = (vec![], vec![], vec![]);
        let mut terms = Vec::with_capacity(dnf.0.len());
        for conjunction in &dnf.0 {
            let mut raw = Vec::with_capacity(conjunction.len());
            for term in conjunction {
                let column = c_string(&term.column)?;
                let (array, schema) = to_ffi(&term.values.to_data())?;
                let (mut array, mut schema) = (Box::new(array), Box::new(schema));
                raw.push(gamma_lake_term {
                    column: column.as_ptr(),
                    op: term.op as i32,
                    values: &mut *array,
                    values_schema: &mut *schema,
                });
                columns.push(column);
                arrays.push(array);
                schemas.push(schema);
            }
            terms.push(raw);
        }
        let conjunctions: Vec<_> = terms
            .iter()
            .map(|t| gamma_lake_conjunction {
                terms: t.as_ptr(),
                n_terms: t.len(),
            })
            .collect();
        let raw = gamma_lake_predicate {
            conjunctions: conjunctions.as_ptr(),
            n_conjunctions: conjunctions.len(),
        };
        Ok(Self {
            _columns: columns,
            _arrays: arrays,
            _schemas: schemas,
            _terms: terms,
            _conjunctions: conjunctions,
            raw,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum SignalType {
    Feature = 0,
    Target = 1,
    AsOf = 2,
    Sparse = 3,
}

#[derive(Clone, Copy, Debug)]
pub enum OverlapMode {
    Copy = 0,
    Merge = 1,
}

pub struct Annotation {
    pub feature_name: String,
    pub table_addr: Option<String>,
    pub comment: Option<String>,
    pub tags: Option<Vec<String>>,
}

pub struct Expression {
    pub name: String,
    pub expression: String,
    pub roots: Vec<String>,
}

pub struct SelectedFeature {
    pub name: String,
    pub table_addr: String,
    pub signal_type: String,
    pub feature_params: Option<String>,
}

pub struct AddOptions {
    pub owner: String,
    pub signal_type: SignalType,
    pub overlap_mode: OverlapMode,
    pub feature_params: Option<String>,
    pub annotations: Vec<Annotation>,
    pub allow_new_index_values: bool,
}

impl Default for AddOptions {
    fn default() -> Self {
        Self {
            owner: "missing_owner".into(),
            signal_type: SignalType::Feature,
            overlap_mode: OverlapMode::Copy,
            feature_params: None,
            annotations: vec![],
            allow_new_index_values: true,
        }
    }
}

/// Annotations as the library takes them, with the strings they point to.
struct Annotations {
    _strings: Vec<Option<CString>>,
    _tags: Vec<CStrings>,
    raw: Vec<gamma_lake_annotation>,
}

/// A non-NULL `tags` for annotations that clear the stored tags.
struct NoTags([*const c_char; 1]);

// SAFETY: the pointer is NULL and never written.
unsafe impl Sync for NoTags {}

static NO_TAGS: NoTags = NoTags([null()]);

impl Annotations {
    fn new(annotations: &[Annotation]) -> Result<Self, Error> {
        let (mut strings, mut tags, mut raw) = (vec![], vec![], vec![]);
        for a in annotations {
            let name = Some(c_string(&a.feature_name)?);
            let (table_addr, comment) = (optional_c_string(a.table_addr.as_deref())?, optional_c_string(a.comment.as_deref())?);
            let (tags_ptr, n_tags) = match &a.tags {
                None => (null(), 0),
                Some(t) => {
                    let t = CStrings::new(t)?;
                    let ptr = if t.len() == 0 { NO_TAGS.0.as_ptr() } else { t.as_ptr() };
                    let n = t.len();
                    tags.push(t);
                    (ptr, n)
                }
            };
            raw.push(gamma_lake_annotation {
                feature_name: c_ptr(&name),
                table_addr: c_ptr(&table_addr),
                comment: c_ptr(&comment),
                tags: tags_ptr,
                n_tags,
            });
            strings.extend([name, table_addr, comment]);
        }
        Ok(Self {
            _strings: strings,
            _tags: tags,
            raw,
        })
    }
}

/// Options of [`create`] and [`open`]; `None` takes the library's default.
#[derive(Default)]
pub struct LakeOptions {
    pub primary_sort_key: Option<String>,
    pub index_path: Option<String>,
    pub feature_metadata_path: Option<String>,
    pub table_metadata_path: Option<String>,
    pub transaction_log_path: Option<String>,
    pub table_name_prefix: Option<String>,
    pub batch_size: Option<usize>,
    pub validate: bool,
    pub memory_limit: Option<usize>,
    pub lock: Option<Py<PyAny>>,
}

#[derive(Default)]
pub struct DeltaOptions {
    pub compression: Option<String>,
    pub target_file_size: Option<u64>,
    pub storage_options: std::collections::HashMap<String, String>,
}

pub struct DeltaStore {
    base_path: String,
    options: DeltaOptions,
}

impl DeltaStore {
    pub fn new(base_path: &str, options: DeltaOptions) -> Result<Self, Error> {
        Ok(Self {
            base_path: base_path.to_string(),
            options,
        })
    }
}

/// A Python lock factory as the library's lock callbacks see it.
unsafe extern "C" fn lock_acquire(context: *mut c_void, target: *const c_char, guard: *mut *mut c_void) -> *mut c_void {
    let factory = &*context.cast::<Py<PyAny>>();
    let target = CStr::from_ptr(target).to_string_lossy();
    Python::attach(|py| {
        let entered = factory.call1(py, (target.as_ref(),)).and_then(|context| {
            context.call_method0(py, "__enter__")?;
            Ok(context)
        });
        match entered {
            Ok(context) => {
                *guard = Box::into_raw(Box::new(context)).cast();
                null_mut()
            }
            Err(error) => lock_failure(error),
        }
    })
}

unsafe extern "C" fn lock_release(_context: *mut c_void, guard: *mut c_void) -> *mut c_void {
    let context = Box::from_raw(guard.cast::<Py<PyAny>>());
    Python::attach(|py| match context.call_method1(py, "__exit__", (py.None(), py.None(), py.None())) {
        Ok(_) => null_mut(),
        Err(error) => lock_failure(error),
    })
}

fn lock_failure(error: PyErr) -> *mut c_void {
    let message = CString::new(error.to_string().replace('\0', "\\0")).expect("NULs were replaced");
    Box::into_raw(Box::new(LockFailure { error, message })).cast()
}

unsafe extern "C" fn lock_error_message(_context: *mut c_void, error: *mut c_void) -> *const c_char {
    (*error.cast::<LockFailure>()).message.as_ptr()
}

unsafe extern "C" fn lock_error_free(_context: *mut c_void, error: *mut c_void) {
    let failure = Box::from_raw(error.cast::<LockFailure>());
    Python::attach(|_| drop(failure));
}

unsafe extern "C" fn lock_context_free(context: *mut c_void) {
    let factory = Box::from_raw(context.cast::<Py<PyAny>>());
    Python::attach(|_| drop(factory));
}

/// Opens the lake, first creating its tables when `index_schema` is given.
fn open_or_create(store: DeltaStore, index_schema: Option<SchemaRef>, options: LakeOptions) -> Result<Lake, Error> {
    let c = |s: &Option<String>| optional_c_string(s.as_deref());
    let (primary_sort_key, index_path) = (c(&options.primary_sort_key)?, c(&options.index_path)?);
    let (feature_metadata_path, table_metadata_path) = (c(&options.feature_metadata_path)?, c(&options.table_metadata_path)?);
    let (transaction_log_path, table_name_prefix) = (c(&options.transaction_log_path)?, c(&options.table_name_prefix)?);
    let compression = c(&store.options.compression)?;
    if options.batch_size == Some(0) {
        return Err(Error::InvalidArgument("batch_size must be positive".into()));
    }
    let keys = CStrings::new(store.options.storage_options.keys())?;
    let values = CStrings::new(store.options.storage_options.values())?;
    let base_path = c_string(&store.base_path)?;
    let mut index_schema = index_schema.map(|schema| FFI_ArrowSchema::try_from(schema.as_ref())).transpose()?;
    // From here on the library owns the lock factory, and frees it.
    let lock = options.lock.map(|factory| gamma_lake_lock {
        struct_size: size_of::<gamma_lake_lock>(),
        context: Box::into_raw(Box::new(factory)).cast(),
        acquire: lock_acquire,
        release: lock_release,
        error_message: lock_error_message,
        error_free: lock_error_free,
        context_free: lock_context_free,
    });
    let raw = gamma_lake_options {
        struct_size: size_of::<gamma_lake_options>(),
        primary_sort_key: c_ptr(&primary_sort_key),
        index_path: c_ptr(&index_path),
        feature_metadata_path: c_ptr(&feature_metadata_path),
        table_metadata_path: c_ptr(&table_metadata_path),
        transaction_log_path: c_ptr(&transaction_log_path),
        table_name_prefix: c_ptr(&table_name_prefix),
        compression: c_ptr(&compression),
        target_file_size: store.options.target_file_size.unwrap_or(0),
        batch_size: options.batch_size.unwrap_or(0) as u64,
        validate: options.validate as i32,
        storage_option_keys: keys.as_ptr(),
        storage_option_values: values.as_ptr(),
        n_storage_options: keys.len(),
        memory_limit: options.memory_limit.unwrap_or(0) as u64,
        lock: lock.as_ref().map_or(null(), |l| l as *const gamma_lake_lock),
        has_memory_limit: options.memory_limit.is_some() as i32,
    };
    let mut handle = null_mut();
    match &mut index_schema {
        Some(schema) => check(unsafe { gamma_lake_create_with_options(base_path.as_ptr(), &raw, schema, &mut handle) })?,
        None => check(unsafe { gamma_lake_open_with_options(base_path.as_ptr(), &raw, &mut handle) })?,
    }
    Lake::new(handle)
}

pub fn open(store: DeltaStore, options: LakeOptions) -> Result<Lake, Error> {
    open_or_create(store, None, options)
}

pub fn create(store: DeltaStore, index_schema: SchemaRef, options: LakeOptions) -> Result<Lake, Error> {
    open_or_create(store, Some(index_schema), options)
}

/// A schema the library writes to an out parameter.
fn schema(call: impl FnOnce(*mut FFI_ArrowSchema) -> i32) -> Result<SchemaRef, Error> {
    let mut out = FFI_ArrowSchema::empty();
    check(call(&mut out))?;
    Ok(Arc::new(Schema::try_from(&out)?))
}

/// A stream the library writes to an out parameter.
fn stream(call: impl FnOnce(*mut FFI_ArrowArrayStream) -> i32) -> Result<ArrowArrayStreamReader, Error> {
    let mut out = FFI_ArrowArrayStream::empty();
    check(call(&mut out))?;
    Ok(unsafe { ArrowArrayStreamReader::from_raw(&mut out) }?)
}

/// The values of string column `index` of every batch of `reader`, nulls as `None`.
fn string_columns(reader: ArrowArrayStreamReader, n: usize) -> Result<Vec<Vec<Option<String>>>, Error> {
    let mut rows = vec![];
    for batch in reader {
        let batch = batch?;
        for row in 0..batch.num_rows() {
            rows.push(
                (0..n)
                    .map(|i| {
                        let column = batch.column(i).as_string::<i32>();
                        column.is_valid(row).then(|| column.value(row).to_string())
                    })
                    .collect(),
            );
        }
    }
    Ok(rows)
}

fn selected_features(reader: ArrowArrayStreamReader) -> Result<Vec<SelectedFeature>, Error> {
    Ok(string_columns(reader, 4)?
        .into_iter()
        .map(|mut row| SelectedFeature {
            name: row[0].take().unwrap_or_default(),
            table_addr: row[1].take().unwrap_or_default(),
            signal_type: row[2].take().unwrap_or_default(),
            feature_params: row[3].take(),
        })
        .collect())
}

/// Selected features as the library takes them, with the strings they point to.
struct Selected {
    _strings: Vec<Option<CString>>,
    raw: Vec<gamma_lake_selected_feature>,
}

impl Selected {
    fn new(features: &[SelectedFeature]) -> Result<Self, Error> {
        let (mut strings, mut raw) = (vec![], vec![]);
        for f in features {
            let fields = [
                Some(f.name.as_str()),
                Some(&f.table_addr),
                Some(&f.signal_type),
                f.feature_params.as_deref(),
            ]
            .map(optional_c_string)
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
            raw.push(gamma_lake_selected_feature {
                name: c_ptr(&fields[0]),
                table_addr: c_ptr(&fields[1]),
                signal_type: c_ptr(&fields[2]),
                feature_params: c_ptr(&fields[3]),
            });
            strings.extend(fields);
        }
        Ok(Self { _strings: strings, raw })
    }
}

/// A lake owned by `libgamma_lake_capi`.
pub struct Lake {
    handle: *mut gamma_lake,
    location: String,
    primary_sort_key: String,
    sort_keys: Vec<String>,
    index_schema: SchemaRef,
}

// SAFETY: the library allows concurrent calls on one lake.
unsafe impl Send for Lake {}
unsafe impl Sync for Lake {}

impl Drop for Lake {
    fn drop(&mut self) {
        unsafe { gamma_lake_close(self.handle) }
    }
}

impl Lake {
    fn new(handle: *mut gamma_lake) -> Result<Self, Error> {
        let text = |ptr: *const c_char| unsafe { optional_string(ptr) }.unwrap_or_default();
        let mut lake = Self {
            handle,
            location: text(unsafe { gamma_lake_location(handle) }),
            primary_sort_key: text(unsafe { gamma_lake_primary_sort_key(handle) }),
            sort_keys: vec![],
            index_schema: Arc::new(Schema::empty()),
        };
        lake.index_schema = schema(|out| unsafe { gamma_lake_sort_keys(handle, out) })?;
        lake.sort_keys = lake.index_schema.fields().iter().map(|f| f.name().clone()).collect();
        // The primary sort key first, then the others in index order, as the core orders them.
        lake.sort_keys.sort_by_key(|k| *k != lake.primary_sort_key);
        Ok(lake)
    }

    fn predicate_stream(
        &self,
        dnf: &Dnf,
        call: impl FnOnce(*const gamma_lake, *const gamma_lake_predicate, *mut FFI_ArrowArrayStream) -> i32,
    ) -> Result<ArrowArrayStreamReader, Error> {
        let predicate = Predicate::new(dnf)?;
        let raw = if dnf.0.is_empty() { null() } else { &predicate.raw as *const _ };
        stream(|out| call(self.handle, raw, out))
    }

    pub fn location(&self) -> &str {
        &self.location
    }

    pub fn sort_keys(&self) -> &[String] {
        &self.sort_keys
    }

    pub fn primary_sort_key(&self) -> &str {
        &self.primary_sort_key
    }

    pub fn index_schema(&self) -> SchemaRef {
        self.index_schema.clone()
    }

    pub fn add(&self, batches: Vec<RecordBatch>, options: &AddOptions) -> Result<(), Error> {
        let owner = c_string(&options.owner)?;
        let feature_params = optional_c_string(options.feature_params.as_deref())?;
        let annotations = Annotations::new(&options.annotations)?;
        let raw = gamma_lake_add_options {
            struct_size: size_of::<gamma_lake_add_options>(),
            owner: owner.as_ptr(),
            signal_type: options.signal_type as i32,
            overlap_mode: options.overlap_mode as i32,
            feature_params: c_ptr(&feature_params),
            reject_new_index_values: (!options.allow_new_index_values) as i32,
            annotations: annotations.raw.as_ptr(),
            n_annotations: annotations.raw.len(),
        };
        let mut input = export(batches)?;
        check(unsafe { gamma_lake_add(self.handle, &mut input, &raw) })
    }

    pub fn add_index_rows(&self, batches: Vec<RecordBatch>) -> Result<(), Error> {
        let mut input = export(batches)?;
        check(unsafe { gamma_lake_add_index_rows(self.handle, &mut input) })
    }

    pub fn feature_table(&self, features: &[&str], targets: &[&str]) -> Result<FeatureTable, Error> {
        let (features, targets) = (CStrings::new(features)?, CStrings::new(targets)?);
        let mut handle = null_mut();
        check(unsafe {
            gamma_lake_feature_table(
                self.handle,
                features.as_ptr(),
                features.len(),
                targets.as_ptr(),
                targets.len(),
                &mut handle,
            )
        })?;
        FeatureTable::new(handle)
    }

    pub fn read(&self, features: &[&str], targets: &[&str], dnf: &Dnf) -> Result<ArrowArrayStreamReader, Error> {
        let (features, targets) = (CStrings::new(features)?, CStrings::new(targets)?);
        self.predicate_stream(dnf, |lake, predicate, out| unsafe {
            gamma_lake_read(lake, features.as_ptr(), features.len(), targets.as_ptr(), targets.len(), predicate, out)
        })
    }

    pub fn resolve_latest(&self, features: &[&str], targets: &[&str]) -> Result<Vec<SelectedFeature>, Error> {
        let (features, targets) = (CStrings::new(features)?, CStrings::new(targets)?);
        selected_features(stream(|out| unsafe {
            gamma_lake_resolve(self.handle, features.as_ptr(), features.len(), targets.as_ptr(), targets.len(), out)
        })?)
    }

    pub fn resolve_versions(&self, features: &[(&str, i64)]) -> Result<Vec<SelectedFeature>, Error> {
        let names = CStrings::new(features.iter().map(|(n, _)| n))?;
        let versions: Vec<i64> = features.iter().map(|(_, v)| *v).collect();
        selected_features(stream(|out| unsafe {
            gamma_lake_resolve_versions(self.handle, names.as_ptr(), versions.as_ptr(), names.len(), out)
        })?)
    }

    pub fn read_selected(&self, features: &[SelectedFeature], dnf: &Dnf) -> Result<ArrowArrayStreamReader, Error> {
        let selected = Selected::new(features)?;
        self.predicate_stream(dnf, |lake, predicate, out| unsafe {
            gamma_lake_read_selected(lake, selected.raw.as_ptr(), selected.raw.len(), predicate, out)
        })
    }

    pub fn read_selected_schema(&self, features: &[SelectedFeature]) -> Result<SchemaRef, Error> {
        let selected = Selected::new(features)?;
        schema(|out| unsafe { gamma_lake_read_selected_schema(self.handle, selected.raw.as_ptr(), selected.raw.len(), out) })
    }

    pub fn index(&self, dnf: &Dnf) -> Result<ArrowArrayStreamReader, Error> {
        self.predicate_stream(dnf, |l, p, o| unsafe { gamma_lake_index(l, p, o) })
    }

    pub fn feature_metadata(&self, dnf: &Dnf) -> Result<ArrowArrayStreamReader, Error> {
        self.predicate_stream(dnf, |l, p, o| unsafe { gamma_lake_feature_metadata(l, p, o) })
    }

    pub fn table_metadata(&self, dnf: &Dnf) -> Result<ArrowArrayStreamReader, Error> {
        self.predicate_stream(dnf, |l, p, o| unsafe { gamma_lake_table_metadata(l, p, o) })
    }

    pub fn transaction_log(&self, dnf: &Dnf) -> Result<ArrowArrayStreamReader, Error> {
        self.predicate_stream(dnf, |l, p, o| unsafe { gamma_lake_transaction_log(l, p, o) })
    }

    pub fn feature_metadata_schema(&self) -> Result<SchemaRef, Error> {
        schema(|out| unsafe { gamma_lake_feature_metadata_schema(self.handle, out) })
    }

    pub fn table_metadata_schema(&self) -> Result<SchemaRef, Error> {
        schema(|out| unsafe { gamma_lake_table_metadata_schema(self.handle, out) })
    }

    pub fn transaction_log_schema(&self) -> Result<SchemaRef, Error> {
        schema(|out| unsafe { gamma_lake_transaction_log_schema(self.handle, out) })
    }

    pub fn latest_features(&self) -> Result<ArrowArrayStreamReader, Error> {
        stream(|out| unsafe { gamma_lake_latest_features(self.handle, out) })
    }

    pub fn annotate(&self, annotations: &[Annotation]) -> Result<(), Error> {
        let annotations = Annotations::new(annotations)?;
        check(unsafe { gamma_lake_annotate_many(self.handle, annotations.raw.as_ptr(), annotations.raw.len()) })
    }

    pub fn add_expressions(&self, expressions: &[Expression], owner: &str) -> Result<(), Error> {
        let owner = c_string(owner)?;
        let strings = expressions
            .iter()
            .map(|e| Ok((c_string(&e.name)?, c_string(&e.expression)?, CStrings::new(&e.roots)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        let raw: Vec<_> = strings
            .iter()
            .map(|(name, expression, roots)| gamma_lake_expression {
                name: name.as_ptr(),
                expression: expression.as_ptr(),
                roots: roots.as_ptr(),
                n_roots: roots.len(),
            })
            .collect();
        check(unsafe { gamma_lake_add_expressions(self.handle, raw.as_ptr(), raw.len(), owner.as_ptr()) })
    }

    pub fn annotations(&self, features: &[(&str, &str)]) -> Result<ArrowArrayStreamReader, Error> {
        let names = CStrings::new(features.iter().map(|(n, _)| n))?;
        let addrs = CStrings::new(features.iter().map(|(_, a)| a))?;
        stream(|out| unsafe { gamma_lake_annotations(self.handle, names.as_ptr(), addrs.as_ptr(), names.len(), out) })
    }

    pub fn describe(&self, features: &[&str]) -> Result<ArrowArrayStreamReader, Error> {
        let names = CStrings::new(features)?;
        stream(|out| unsafe { gamma_lake_describe(self.handle, names.as_ptr(), names.len(), out) })
    }

    pub fn restore(&self, at: i64) -> Result<(), Error> {
        check(unsafe { gamma_lake_restore(self.handle, at) })
    }

    pub fn sort_tables(&self) -> Result<Vec<String>, Error> {
        let reader = stream(|out| unsafe { gamma_lake_sort_tables(self.handle, out) })?;
        Ok(string_columns(reader, 1)?.into_iter().filter_map(|mut row| row[0].take()).collect())
    }

    pub fn consolidate(&self, features: &[&str]) -> Result<Option<String>, Error> {
        let names = CStrings::new(features)?;
        let mut out = null_mut();
        check(unsafe { gamma_lake_consolidate(self.handle, names.as_ptr(), names.len(), &mut out) })?;
        let table = unsafe { optional_string(out) };
        unsafe { gamma_lake_string_free(out) };
        Ok(table)
    }
}

/// Batches as a stream to move into the library.
fn export(batches: Vec<RecordBatch>) -> Result<FFI_ArrowArrayStream, Error> {
    let schema = batches.first().map(|b| b.schema()).unwrap_or_else(|| Arc::new(Schema::empty()));
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
    Ok(FFI_ArrowArrayStream::new(Box::new(reader)))
}

/// A feature table owned by `libgamma_lake_capi`.
pub struct FeatureTable {
    handle: *mut gamma_lake_feature_table,
    schema: SchemaRef,
    features: Vec<String>,
}

// SAFETY: the library allows concurrent calls on one feature table.
unsafe impl Send for FeatureTable {}
unsafe impl Sync for FeatureTable {}

impl Drop for FeatureTable {
    fn drop(&mut self) {
        unsafe { gamma_lake_feature_table_free(self.handle) }
    }
}

impl FeatureTable {
    fn new(handle: *mut gamma_lake_feature_table) -> Result<Self, Error> {
        let mut table = Self {
            handle,
            schema: Arc::new(Schema::empty()),
            features: vec![],
        };
        table.schema = schema(|out| unsafe { gamma_lake_feature_table_schema(handle, out) })?;
        let reader = stream(|out| unsafe { gamma_lake_feature_table_features(handle, out) })?;
        table.features = string_columns(reader, 1)?.into_iter().filter_map(|mut row| row[0].take()).collect();
        Ok(table)
    }

    pub fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }

    pub fn feature_names(&self) -> Vec<String> {
        self.features.clone()
    }

    /// The table as a `datafusion_table_provider` capsule for the session whose logical
    /// extension codec `codec` points to.
    pub fn provider_capsule<'py>(&self, py: Python<'py>, codec: NonNull<c_void>) -> PyResult<Bound<'py, PyCapsule>> {
        unsafe extern "C" fn free_provider(capsule: *mut pyo3::ffi::PyObject) {
            let provider = unsafe { pyo3::ffi::PyCapsule_GetPointer(capsule, c"datafusion_table_provider".as_ptr()) };
            unsafe { gamma_lake_table_provider_free(provider) };
        }
        let mut provider = null_mut();
        check(unsafe { gamma_lake_feature_table_provider(self.handle, codec.as_ptr(), &mut provider) }).map_err(to_py)?;
        let provider = NonNull::new(provider).expect("the library returned a provider");
        // SAFETY: the pointer is an FFI_TableProvider that free_provider frees.
        unsafe { PyCapsule::new_with_pointer_and_destructor(py, provider, c"datafusion_table_provider", Some(free_provider)) }
    }
}

pub fn live_streams() -> usize {
    unsafe { gamma_lake_unstable_live_streams() }
}

pub fn sorted_scans() -> usize {
    unsafe { gamma_lake_unstable_sorted_scans() }
}

pub fn ordered_scan_fallbacks() -> usize {
    unsafe { gamma_lake_unstable_ordered_scan_fallbacks() }
}
