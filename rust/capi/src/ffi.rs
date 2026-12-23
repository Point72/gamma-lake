//! C ABI over [`Lake`]. Declared in `include/gamma_lake.h`, generated from the doc comments
//! here.

use std::any::Any;
use std::cell::RefCell;
use std::error::Error as StdError;
use std::ffi::{c_char, c_void, CStr, CString};
use std::io::ErrorKind;
use std::mem::{offset_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use gamma_lake::arrow::array::{make_array, new_empty_array, ArrayData, ArrayRef, StringArray};
use gamma_lake::arrow::buffer::{BooleanBuffer, Buffer, NullBuffer};
use gamma_lake::arrow::datatypes::{DataType, Schema, SchemaRef};
use gamma_lake::arrow::error::ArrowError;
use gamma_lake::arrow::ffi::{from_ffi, FFI_ArrowArray, FFI_ArrowSchema};
use gamma_lake::arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
use gamma_lake::arrow::record_batch::{RecordBatch, RecordBatchReader};
use gamma_lake::{
    AddOptions, Annotation, BatchStream, DeltaOptions, DeltaStore, Dnf, Error, Expression, Lake, LakeOptions, Op, OverlapMode, SelectedFeature,
    SignalType, Term,
};

use crate::lock::{take_lock, CallbackError, GammaLakeLock};

/// Status codes returned by fallible functions.
pub const GAMMA_LAKE_OK: i32 = 0;
pub const GAMMA_LAKE_ERR_INVALID_ARGUMENT: i32 = 1;
pub const GAMMA_LAKE_ERR_NOT_INITIALIZED: i32 = 2;
pub const GAMMA_LAKE_ERR_MISSING_FEATURES: i32 = 3;
pub const GAMMA_LAKE_ERR_UNSUPPORTED: i32 = 4;
pub const GAMMA_LAKE_ERR_INVALID_PREDICATE: i32 = 5;
pub const GAMMA_LAKE_ERR_INTEGRITY: i32 = 6;
/// An error of the storage or query engine, such as an unreachable object store, or any
/// other error without a more specific code.
pub const GAMMA_LAKE_ERR_ENGINE: i32 = 7;
pub const GAMMA_LAKE_ERR_MISREGISTERED_TARGETS: i32 = 8;
/// A write or restore failed after committing part of it, and may have restored what it
/// committed; see gamma_lake_add and gamma_lake_last_error_info.
pub const GAMMA_LAKE_ERR_WRITE: i32 = 9;
/// A table changed after the write read it, and the write left the lake unchanged.
pub const GAMMA_LAKE_ERR_CONFLICT: i32 = 11;
/// The library was used before this process forked, so it cannot be used in the child.
/// Only the process that first used it can, or a new one started with exec.
pub const GAMMA_LAKE_ERR_FORKED: i32 = 12;
/// A callback of the GammaLakeLock in GammaLakeOptions failed; GammaLakeErrorInfo.lock_error
/// holds the error it returned.
pub const GAMMA_LAKE_ERR_LOCK: i32 = 13;
/// An object passed in from another library, such as the DataFusion extension codec of a
/// session, comes from a version this library cannot use.
pub const GAMMA_LAKE_ERR_VERSION: i32 = 14;
/// A panic inside the library.
pub const GAMMA_LAKE_ERR_INTERNAL: i32 = 99;

/// Signal types (GammaLakeAddOptions.signal_type). AS_OF features are matched to each index
/// row by an as-of join on the primary sort key, within equal values of the other sort keys.
/// feature_params sets "strategy" ("backward", the default, "forward" or "nearest"),
/// "tolerance" (a duration such as "1h", or a number in units of the primary sort key) and
/// "allow_exact_matches" (default true), for example {"strategy": "forward",
/// "tolerance": "1h"}. SPARSE features are stored only where they have values and are
/// left-joined to the index.
pub const GAMMA_LAKE_SIGNAL_FEATURE: i32 = 0;
pub const GAMMA_LAKE_SIGNAL_TARGET: i32 = 1;
pub const GAMMA_LAKE_SIGNAL_AS_OF: i32 = 2;
pub const GAMMA_LAKE_SIGNAL_SPARSE: i32 = 3;
/// What gamma_lake_add does with features whose table already covers part of the input
/// (GammaLakeAddOptions.overlap_mode). COPY writes them to a new table; MERGE upserts into
/// the existing one.
pub const GAMMA_LAKE_OVERLAP_COPY: i32 = 0;
pub const GAMMA_LAKE_OVERLAP_MERGE: i32 = 1;

/// Kinds of I/O error (GammaLakeErrorInfo.io_kind). OTHER is an I/O error of any other kind.
pub const GAMMA_LAKE_IO_NONE: i32 = 0;
pub const GAMMA_LAKE_IO_OTHER: i32 = 1;
pub const GAMMA_LAKE_IO_NOT_FOUND: i32 = 2;
pub const GAMMA_LAKE_IO_PERMISSION_DENIED: i32 = 3;
pub const GAMMA_LAKE_IO_ALREADY_EXISTS: i32 = 4;
pub const GAMMA_LAKE_IO_CONNECTION_REFUSED: i32 = 5;
pub const GAMMA_LAKE_IO_CONNECTION_RESET: i32 = 6;
pub const GAMMA_LAKE_IO_CONNECTION_ABORTED: i32 = 7;
pub const GAMMA_LAKE_IO_BROKEN_PIPE: i32 = 8;
pub const GAMMA_LAKE_IO_INTERRUPTED: i32 = 9;
pub const GAMMA_LAKE_IO_WOULD_BLOCK: i32 = 10;
pub const GAMMA_LAKE_IO_TIMED_OUT: i32 = 11;
pub const GAMMA_LAKE_IO_OUT_OF_MEMORY: i32 = 12;
pub const GAMMA_LAKE_IO_IS_A_DIRECTORY: i32 = 13;
pub const GAMMA_LAKE_IO_NOT_A_DIRECTORY: i32 = 14;

const IO_KINDS: [(i32, ErrorKind); 13] = [
    (GAMMA_LAKE_IO_NOT_FOUND, ErrorKind::NotFound),
    (GAMMA_LAKE_IO_PERMISSION_DENIED, ErrorKind::PermissionDenied),
    (GAMMA_LAKE_IO_ALREADY_EXISTS, ErrorKind::AlreadyExists),
    (GAMMA_LAKE_IO_CONNECTION_REFUSED, ErrorKind::ConnectionRefused),
    (GAMMA_LAKE_IO_CONNECTION_RESET, ErrorKind::ConnectionReset),
    (GAMMA_LAKE_IO_CONNECTION_ABORTED, ErrorKind::ConnectionAborted),
    (GAMMA_LAKE_IO_BROKEN_PIPE, ErrorKind::BrokenPipe),
    (GAMMA_LAKE_IO_INTERRUPTED, ErrorKind::Interrupted),
    (GAMMA_LAKE_IO_WOULD_BLOCK, ErrorKind::WouldBlock),
    (GAMMA_LAKE_IO_TIMED_OUT, ErrorKind::TimedOut),
    (GAMMA_LAKE_IO_OUT_OF_MEMORY, ErrorKind::OutOfMemory),
    (GAMMA_LAKE_IO_IS_A_DIRECTORY, ErrorKind::IsADirectory),
    (GAMMA_LAKE_IO_NOT_A_DIRECTORY, ErrorKind::NotADirectory),
];

/// Predicate operators (GammaLakeTerm.op).
pub const GAMMA_LAKE_OP_EQ: i32 = 0;
pub const GAMMA_LAKE_OP_NOT_EQ: i32 = 1;
pub const GAMMA_LAKE_OP_LT: i32 = 2;
pub const GAMMA_LAKE_OP_LT_EQ: i32 = 3;
pub const GAMMA_LAKE_OP_GT: i32 = 4;
pub const GAMMA_LAKE_OP_GT_EQ: i32 = 5;
pub const GAMMA_LAKE_OP_IN: i32 = 6;
pub const GAMMA_LAKE_OP_NOT_IN: i32 = 7;
pub const GAMMA_LAKE_OP_IS_NULL: i32 = 8;
pub const GAMMA_LAKE_OP_IS_NOT_NULL: i32 = 9;

const OPS: [(i32, Op); 10] = [
    (GAMMA_LAKE_OP_EQ, Op::Eq),
    (GAMMA_LAKE_OP_NOT_EQ, Op::NotEq),
    (GAMMA_LAKE_OP_LT, Op::Lt),
    (GAMMA_LAKE_OP_LT_EQ, Op::LtEq),
    (GAMMA_LAKE_OP_GT, Op::Gt),
    (GAMMA_LAKE_OP_GT_EQ, Op::GtEq),
    (GAMMA_LAKE_OP_IN, Op::In),
    (GAMMA_LAKE_OP_NOT_IN, Op::NotIn),
    (GAMMA_LAKE_OP_IS_NULL, Op::IsNull),
    (GAMMA_LAKE_OP_IS_NOT_NULL, Op::IsNotNull),
];

/// Opaque handle to an open lake.
pub struct GammaLake {
    lake: Lake,
    location: CString,
    primary_sort_key: CString,
}

/// Moves `lake` into a handle for C callers, who close it with [`gamma_lake_close`].
///
/// The handle may only be passed to the `gamma_lake_*` functions of the same linked copy of
/// this library: a cdylib that embeds this crate and a separately loaded `libgamma_lake_capi`
/// are different copies, and neither accepts the other's handles.
pub fn lake_into_handle(lake: Lake) -> *mut GammaLake {
    Box::into_raw(Box::new(GammaLake {
        location: c_string(lake.location()),
        primary_sort_key: c_string(lake.primary_sort_key()),
        lake,
    }))
}

/// The comment and tags of one feature version, for gamma_lake_annotate_many and
/// GammaLakeAddOptions. table_addr NULL selects the latest version. comment NULL keeps the
/// stored comment; tags NULL (with n_tags 0) keeps the stored tags, while a non-NULL tags
/// with n_tags 0 clears them.
#[repr(C)]
pub struct GammaLakeAnnotation {
    pub feature_name: *const c_char,
    pub table_addr: *const c_char,
    pub comment: *const c_char,
    pub tags: *const *const c_char,
    pub n_tags: usize,
}

/// Options of gamma_lake_add. A NULL owner stores "missing_owner". A NULL feature_params
/// stores "{}" for new features and keeps the previous parameters of existing ones;
/// otherwise it must be a JSON object. A nonzero reject_new_index_values fails a write whose
/// input holds a key the index does not with GAMMA_LAKE_ERR_INVALID_ARGUMENT, before
/// anything is written.
#[repr(C)]
pub struct GammaLakeAddOptions {
    pub struct_size: usize,
    pub owner: *const c_char,
    pub signal_type: i32,
    pub overlap_mode: i32,
    pub feature_params: *const c_char,
    pub reject_new_index_values: i32,
    /// n_annotations comments and tags for the written versions, applied after the write as
    /// gamma_lake_annotate_many applies them. Each names an input feature and has a NULL
    /// table_addr.
    pub annotations: *const GammaLakeAnnotation,
    pub n_annotations: usize,
}

/// Options of gamma_lake_open_with_options and gamma_lake_create_with_options. NULL strings
/// and zero numbers take the defaults shown on each field.
#[repr(C)]
pub struct GammaLakeOptions {
    pub struct_size: usize,
    /// "timestamp"
    pub primary_sort_key: *const c_char,
    /// "index", relative to base_path
    pub index_path: *const c_char,
    /// "feature_metadata"
    pub feature_metadata_path: *const c_char,
    /// "table_metadata"
    pub table_metadata_path: *const c_char,
    /// "transaction_log", created by the first write
    pub transaction_log_path: *const c_char,
    /// "": prefix of feature tables created by writes
    pub table_name_prefix: *const c_char,
    /// "zstd"; also uncompressed, snappy, gzip, brotli, lz4, lz4_raw
    pub compression: *const c_char,
    /// 128 MiB: Parquet file size targeted by writes
    pub target_file_size: u64,
    /// 65536: maximum rows per batch of a read
    pub batch_size: u64,
    /// 0; nonzero checks while reading that every table's sort keys match the index row by row
    pub validate: i32,
    /// n_storage_options object store options, such as "AWS_REGION" or "AWS_ENDPOINT_URL",
    /// as parallel arrays of keys and values. Credentials not given here come from the
    /// environment.
    pub storage_option_keys: *const *const c_char,
    pub storage_option_values: *const *const c_char,
    pub n_storage_options: usize,
    /// 0 sorts each scan of a read in memory. Otherwise the scans of a read share
    /// memory_limit bytes equally and are sorted one at a time with an external sort that
    /// spills to the system temporary directory (TMPDIR) beyond its share. A share too small
    /// to sort one batch fails the read. Parquet buffers, as-of and sparse feature tables,
    /// the feature metadata and output batches are held outside this limit.
    pub memory_limit: u64,
    /// NULL, or a lock held around every commit to one table; see GammaLakeLock.
    pub lock: *const GammaLakeLock,
    /// 0; nonzero sets memory_limit even when it is 0, a limit that leaves every sort the
    /// smallest share.
    pub has_memory_limit: i32,
}

/// Smallest `struct_size` accepted for each options struct: the end of its last field in ABI
/// 0.2, the first released ABI. Later versions append fields after the previous `sizeof`, so
/// these never change.
const ADD_OPTIONS_MIN_SIZE: usize = offset_of!(GammaLakeAddOptions, reject_new_index_values) + size_of::<i32>();
const OPTIONS_MIN_SIZE: usize = offset_of!(GammaLakeOptions, memory_limit) + size_of::<u64>();

/// One comparison between a column and literal values, held in a single Arrow array.
/// Comparison operators take exactly one value; IN / NOT_IN take any number; IS_NULL /
/// IS_NOT_NULL take none (values and values_schema may be NULL). Values are cast to the
/// column type and rejected if the cast is lossy or crosses type families (for example
/// a time-zone-aware timestamp against a naive one). Null values are rejected.
///
/// IN is true when the column is non-null and equals a value; NOT_IN is true when the
/// column is non-null and equals no value.
///
/// Ownership of values and values_schema moves to the callee: when any function taking a
/// predicate returns, successfully or not, every non-NULL values / values_schema it was
/// given has been released (its release member is NULL).
#[repr(C)]
pub struct GammaLakeTerm {
    pub column: *const c_char,
    pub op: i32,
    pub values: *mut FFI_ArrowArray,
    pub values_schema: *mut FFI_ArrowSchema,
}

/// AND of terms.
#[repr(C)]
pub struct GammaLakeConjunction {
    pub terms: *const GammaLakeTerm,
    pub n_terms: usize,
}

/// OR of conjunctions. A NULL predicate or zero conjunctions matches every row.
#[repr(C)]
pub struct GammaLakePredicate {
    pub conjunctions: *const GammaLakeConjunction,
    pub n_conjunctions: usize,
}

/// Details of the last failed call on this thread, for callers that map errors to their own
/// types; see gamma_lake_last_error_info. Strings are NULL where they do not apply. The
/// cause is the error a write failed with for GAMMA_LAKE_ERR_WRITE, and the error itself
/// otherwise; io_kind, table, feature, signal_type and lock_error describe the cause.
#[repr(C)]
pub struct GammaLakeErrorInfo {
    pub struct_size: usize,
    /// Status of the last call; GAMMA_LAKE_OK after a successful one.
    pub status: i32,
    /// Status of the cause.
    pub cause_status: i32,
    /// The library's description of the error, as gamma_lake_last_error gives it but without
    /// the rewording for C callers of GAMMA_LAKE_ERR_FORKED. Never NULL.
    pub message: *const c_char,
    /// The description of the cause. Never NULL.
    pub cause_message: *const c_char,
    /// A GAMMA_LAKE_IO_* kind when the cause is an error of the store or query engine that
    /// comes from an I/O error; GAMMA_LAKE_IO_NONE otherwise.
    pub io_kind: i32,
    /// GAMMA_LAKE_ERR_WRITE: the step that failed, and the n_committed tables that may hold
    /// part of the write; none when the tables committed were restored.
    pub phase: *const c_char,
    pub committed: *const *const c_char,
    pub n_committed: usize,
    /// A cause of GAMMA_LAKE_ERR_CONFLICT: the table that another writer changed.
    pub table: *const c_char,
    /// A cause of GAMMA_LAKE_ERR_UNSUPPORTED about a stored feature: its name and signal
    /// type.
    pub feature: *const c_char,
    pub signal_type: *const c_char,
    /// A cause of GAMMA_LAKE_ERR_LOCK: the error object a GammaLakeLock callback returned.
    /// The library still owns it.
    pub lock_error: *mut c_void,
}

const ERROR_INFO_MIN_SIZE: usize = size_of::<GammaLakeErrorInfo>();

/// What gamma_lake_last_error_info reports about a failed call.
struct Detail {
    cause_status: i32,
    message: CString,
    cause_message: CString,
    io_kind: i32,
    phase: Option<CString>,
    /// Owns the strings `committed_ptrs` points to.
    _committed: Vec<CString>,
    committed_ptrs: Vec<*const c_char>,
    table: Option<CString>,
    feature: Option<CString>,
    signal_type: Option<CString>,
    lock_error: *mut c_void,
    /// Keeps the lock error object alive.
    _error: Error,
}

#[derive(Default)]
struct LastError {
    status: i32,
    message: CString,
    detail: Option<Detail>,
}

thread_local! {
    static LAST_ERROR: RefCell<LastError> = RefCell::default();
}

pub(crate) fn c_string(value: &str) -> CString {
    CString::new(value.replace('\0', "\\0")).expect("NULs were replaced")
}

pub(crate) fn set_last_error(status: i32, message: &str) {
    let message = c_string(message);
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = LastError {
            status,
            message,
            detail: None,
        }
    });
}

/// Records `error` as the thread's last error and returns its status.
fn set_error(error: Error) -> i32 {
    let status = status(&error);
    let message = c_string(&message(&error));
    let detail = detail(error);
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = LastError {
            status,
            message,
            detail: Some(detail),
        }
    });
    status
}

fn detail(error: Error) -> Detail {
    let (phase, committed, cause) = match &error {
        Error::Write { phase, committed, source } => (Some(c_string(phase)), committed.iter().map(|t| c_string(t)).collect(), source.as_ref()),
        error => (None, Vec::<CString>::new(), error),
    };
    let (table, feature, signal_type) = match cause {
        Error::Conflict { table } => (Some(c_string(table)), None, None),
        Error::Unsupported { feature, signal_type } => (None, Some(c_string(feature)), Some(c_string(signal_type))),
        _ => (None, None, None),
    };
    let io_kind = match cause {
        Error::Store(e) => io_kind(e.as_ref()),
        Error::DataFusion(e) => io_kind(e),
        _ => GAMMA_LAKE_IO_NONE,
    };
    let lock_error = match cause {
        Error::Lock { source, .. } => source.downcast_ref::<CallbackError>().map_or(std::ptr::null_mut(), CallbackError::raw),
        _ => std::ptr::null_mut(),
    };
    Detail {
        cause_status: status(cause),
        message: c_string(&error.to_string()),
        cause_message: c_string(&cause.to_string()),
        io_kind,
        phase,
        committed_ptrs: committed.iter().map(|t| t.as_ptr()).collect(),
        _committed: committed,
        table,
        feature,
        signal_type,
        lock_error,
        _error: error,
    }
}

/// The GAMMA_LAKE_IO_* kind of the first I/O error in the chain from `error`.
fn io_kind(mut error: &(dyn StdError + 'static)) -> i32 {
    loop {
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            let kind = io.kind();
            return IO_KINDS.iter().find(|(_, k)| *k == kind).map_or(GAMMA_LAKE_IO_OTHER, |(code, _)| *code);
        }
        match error.source() {
            Some(source) => error = source,
            None => return GAMMA_LAKE_IO_NONE,
        }
    }
}

fn status(error: &Error) -> i32 {
    match error {
        Error::NotInitialized(_) => GAMMA_LAKE_ERR_NOT_INITIALIZED,
        Error::MissingFeatures(_) => GAMMA_LAKE_ERR_MISSING_FEATURES,
        Error::MisregisteredTargets(_) => GAMMA_LAKE_ERR_MISREGISTERED_TARGETS,
        Error::Unsupported { .. } | Error::UnsupportedInput(_) => GAMMA_LAKE_ERR_UNSUPPORTED,
        Error::Write { .. } => GAMMA_LAKE_ERR_WRITE,
        Error::Conflict { .. } => GAMMA_LAKE_ERR_CONFLICT,
        Error::InvalidPredicate(_) => GAMMA_LAKE_ERR_INVALID_PREDICATE,
        Error::InvalidArgument(_) => GAMMA_LAKE_ERR_INVALID_ARGUMENT,
        Error::Integrity { .. } => GAMMA_LAKE_ERR_INTEGRITY,
        Error::Forked => GAMMA_LAKE_ERR_FORKED,
        Error::Lock { .. } => GAMMA_LAKE_ERR_LOCK,
        Error::Store(_) | Error::DataFusion(_) | Error::Arrow(_) => GAMMA_LAKE_ERR_ENGINE,
        _ => GAMMA_LAKE_ERR_ENGINE,
    }
}

/// The message of `error` for C callers; the core's message for `Forked` advises Python.
fn message(error: &Error) -> String {
    match error {
        Error::Forked => "gamma-lake was used before this process was forked, and cannot be used \
                          in the child"
            .into(),
        _ => error.to_string(),
    }
}

fn op(value: i32) -> Result<Op, Error> {
    OPS.iter()
        .find(|(code, _)| *code == value)
        .map(|(_, op)| *op)
        .ok_or_else(|| Error::InvalidPredicate(format!("unknown operator {value}")))
}

/// Runs `body`, recording any error or panic as the thread's last error.
pub(crate) fn guard(body: impl FnOnce() -> Result<(), Error>) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => {
            set_last_error(GAMMA_LAKE_OK, "");
            GAMMA_LAKE_OK
        }
        Ok(Err(e)) => set_error(e),
        Err(payload) => {
            set_last_error(GAMMA_LAKE_ERR_INTERNAL, &format!("internal error: {}", panic_message(payload.as_ref())));
            GAMMA_LAKE_ERR_INTERNAL
        }
    }
}

pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

pub(crate) fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

pub(crate) unsafe fn string<'a>(ptr: *const c_char, what: &str) -> Result<&'a str, Error> {
    if ptr.is_null() {
        return Err(invalid(&format!("{what} is NULL")));
    }
    CStr::from_ptr(ptr).to_str().map_err(|_| invalid(&format!("{what} is not valid UTF-8")))
}

pub(crate) unsafe fn strings<'a>(ptr: *const *const c_char, n: usize, what: &str) -> Result<Vec<&'a str>, Error> {
    if n == 0 {
        return Ok(vec![]);
    }
    if ptr.is_null() {
        return Err(invalid(&format!("{what} is NULL but its count is {n}")));
    }
    std::slice::from_raw_parts(ptr, n)
        .iter()
        .enumerate()
        .map(|(i, s)| string(*s, &format!("{what}[{i}]")))
        .collect()
}

pub(crate) unsafe fn slice<'a, T>(ptr: *const T, n: usize, what: &str) -> Result<&'a [T], Error> {
    if n == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(invalid(&format!("{what} is NULL but its count is {n}")));
    }
    Ok(std::slice::from_raw_parts(ptr, n))
}

/// Moved-in literals of one term; `None` where the caller passed NULL.
type Literals = (Option<FFI_ArrowArray>, Option<FFI_ArrowSchema>);

/// Takes ownership of every literal in `predicate`, leaving the caller's structs released.
///
/// This runs before any validation so literals are consumed on every return path.
unsafe fn take_literals(predicate: *const GammaLakePredicate) -> Vec<Vec<Literals>> {
    if predicate.is_null() {
        return vec![];
    }
    let p = &*predicate;
    if p.conjunctions.is_null() {
        return vec![];
    }
    std::slice::from_raw_parts(p.conjunctions, p.n_conjunctions)
        .iter()
        .map(|c| {
            if c.terms.is_null() {
                return vec![];
            }
            std::slice::from_raw_parts(c.terms, c.n_terms)
                .iter()
                .map(|t| {
                    let array = (!t.values.is_null() && !(*t.values).is_released()).then(|| FFI_ArrowArray::from_raw(t.values));
                    let schema =
                        (!t.values_schema.is_null() && (*t.values_schema).release.is_some()).then(|| FFI_ArrowSchema::from_raw(t.values_schema));
                    (array, schema)
                })
                .collect()
        })
        .collect()
}

/// Copies `data` into buffers this library owns. Imported arrays share the caller's
/// buffers, and scans keep their predicate until the returned stream is drained.
fn owned(data: &ArrayData) -> Result<ArrayData, ArrowError> {
    let copy = |b: &Buffer| Buffer::from_slice_ref(b.as_slice());
    data.clone()
        .into_builder()
        .buffers(data.buffers().iter().map(copy).collect())
        .nulls(
            data.nulls()
                .map(|n| NullBuffer::new(BooleanBuffer::new(copy(n.buffer()), n.offset(), n.len()))),
        )
        .child_data(data.child_data().iter().map(owned).collect::<Result<_, _>>()?)
        .build()
}

unsafe fn dnf(predicate: *const GammaLakePredicate, literals: Vec<Vec<Literals>>) -> Result<Dnf, Error> {
    if predicate.is_null() {
        return Ok(Dnf::default());
    }
    let p = &*predicate;
    let conjunctions = slice(p.conjunctions, p.n_conjunctions, "predicate conjunctions")?;
    let mut out = Vec::with_capacity(conjunctions.len());
    for ((i, c), literals) in conjunctions.iter().enumerate().zip(literals) {
        let terms = slice(c.terms, c.n_terms, &format!("conjunction {i} terms"))?;
        let mut conjunction = Vec::with_capacity(terms.len());
        for ((j, t), (array, schema)) in terms.iter().enumerate().zip(literals) {
            let column = string(t.column, &format!("term [{i}][{j}] column"))?;
            let op = op(t.op)?;
            let values: ArrayRef = match (array, schema, op) {
                (Some(array), Some(schema), _) => make_array(owned(&from_ffi(array, &schema)?)?),
                (None, None, Op::IsNull | Op::IsNotNull) => new_empty_array(&DataType::Null),
                _ => {
                    return Err(Error::InvalidPredicate(format!(
                        "term [{i}][{j}] on {column:?} needs both values and values_schema"
                    )))
                }
            };
            conjunction.push(Term {
                column: column.to_string(),
                op,
                values,
            });
        }
        out.push(conjunction);
    }
    Ok(Dnf(out))
}

pub(crate) unsafe fn lake_ref<'a>(lake: *const GammaLake) -> Result<&'a Lake, Error> {
    lake.as_ref().map(|l| &l.lake).ok_or_else(|| invalid("lake is NULL"))
}

/// A reader whose panics become errors, since arrow calls `next` from the exported stream's
/// `extern "C"` callbacks, where a panic would abort the process. It ends after a panic.
struct CatchUnwind<R> {
    reader: R,
    panicked: bool,
}

impl<R: Iterator<Item = Result<RecordBatch, ArrowError>>> Iterator for CatchUnwind<R> {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.panicked {
            return None;
        }
        catch_unwind(AssertUnwindSafe(|| self.reader.next())).unwrap_or_else(|payload| {
            self.panicked = true;
            let message = format!("internal error: {}", panic_message(payload.as_ref()));
            Some(Err(ArrowError::ExternalError(message.replace('\0', "\\0").into())))
        })
    }
}

impl<R: RecordBatchReader> RecordBatchReader for CatchUnwind<R> {
    fn schema(&self) -> SchemaRef {
        self.reader.schema()
    }
}

pub(crate) unsafe fn export(reader: impl RecordBatchReader + Send + 'static, out: *mut FFI_ArrowArrayStream) {
    std::ptr::write(out, FFI_ArrowArrayStream::new(Box::new(CatchUnwind { reader, panicked: false })));
}

/// Shared shape of the stream-returning entry points.
unsafe fn stream_call(
    lake: *const GammaLake,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
    body: impl FnOnce(&Lake, &Dnf) -> Result<BatchStream, Error>,
) -> i32 {
    guard(|| {
        let literals = take_literals(predicate);
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        let dnf = dnf(predicate, literals)?;
        let stream = body(lake_ref(lake)?, &dnf)?;
        export(stream, out);
        Ok(())
    })
}

/// Message describing the last failed call on this thread; empty after a successful call.
/// Never NULL. Valid until the next gamma_lake_* call on the same thread.
#[no_mangle]
pub extern "C" fn gamma_lake_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().message.as_ptr())
}

/// Writes the details of the last call on this thread to *out, whose struct_size the caller
/// sets. Its pointers are valid until the next gamma_lake_* call on the same thread, other
/// than gamma_lake_last_error and gamma_lake_last_error_info. Returns
/// GAMMA_LAKE_ERR_INVALID_ARGUMENT, without changing the last error, if out is NULL or its
/// struct_size too small.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_last_error_info(out: *mut GammaLakeErrorInfo) -> i32 {
    if out.is_null() || std::ptr::read_unaligned(out.cast::<usize>()) < ERROR_INFO_MIN_SIZE {
        return GAMMA_LAKE_ERR_INVALID_ARGUMENT;
    }
    let size = std::ptr::read_unaligned(out.cast::<usize>());
    let optional = |s: &Option<CString>| s.as_ref().map_or(std::ptr::null(), |s| s.as_ptr());
    let info = LAST_ERROR.with(|e| {
        let e = e.borrow();
        let message = e.message.as_ptr();
        match &e.detail {
            None => GammaLakeErrorInfo {
                struct_size: size,
                status: e.status,
                cause_status: e.status,
                message,
                cause_message: message,
                io_kind: GAMMA_LAKE_IO_NONE,
                phase: std::ptr::null(),
                committed: std::ptr::null(),
                n_committed: 0,
                table: std::ptr::null(),
                feature: std::ptr::null(),
                signal_type: std::ptr::null(),
                lock_error: std::ptr::null_mut(),
            },
            Some(d) => GammaLakeErrorInfo {
                struct_size: size,
                status: e.status,
                cause_status: d.cause_status,
                message: d.message.as_ptr(),
                cause_message: d.cause_message.as_ptr(),
                io_kind: d.io_kind,
                phase: optional(&d.phase),
                committed: d.committed_ptrs.as_ptr(),
                n_committed: d.committed_ptrs.len(),
                table: optional(&d.table),
                feature: optional(&d.feature),
                signal_type: optional(&d.signal_type),
                lock_error: d.lock_error,
            },
        }
    });
    std::ptr::copy_nonoverlapping(
        (&info as *const GammaLakeErrorInfo).cast::<u8>(),
        out.cast::<u8>(),
        size.min(size_of::<GammaLakeErrorInfo>()),
    );
    GAMMA_LAKE_OK
}

/// Opens the lake rooted at base_path: a local directory, or a file://, s3://, az://, abfss://
/// or gs:// URL when the library was built with that object store. primary_sort_key
/// may be NULL for the default ("timestamp"). On success *out receives a handle to pass to
/// gamma_lake_close.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_open(base_path: *const c_char, primary_sort_key: *const c_char, out: *mut *mut GammaLake) -> i32 {
    guard(|| {
        let mut options = LakeOptions::default();
        if !primary_sort_key.is_null() {
            options.primary_sort_key = string(primary_sort_key, "primary_sort_key")?.to_string();
        }
        open(base_path, (options, DeltaOptions::default()), out)
    })
}

/// As gamma_lake_open, with every option of GammaLakeOptions. options may be NULL.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_open_with_options(base_path: *const c_char, options: *const GammaLakeOptions, out: *mut *mut GammaLake) -> i32 {
    guard(|| open(base_path, lake_options(options)?, out))
}

unsafe fn open(base_path: *const c_char, (options, delta): (LakeOptions, DeltaOptions), out: *mut *mut GammaLake) -> Result<(), Error> {
    if out.is_null() {
        return Err(invalid("out is NULL"));
    }
    let store = DeltaStore::new(string(base_path, "base_path")?, delta)?;
    let lake = gamma_lake::open(store, options)?;
    *out = lake_into_handle(lake);
    Ok(())
}

/// Moves the caller's stream in, leaving it released, and reads every batch.
unsafe fn take_stream(stream: *mut FFI_ArrowArrayStream) -> Option<Result<Vec<RecordBatch>, Error>> {
    if stream.is_null() || (*stream).release.is_none() {
        return None;
    }
    let read = || -> Result<Vec<RecordBatch>, Error> {
        let reader = ArrowArrayStreamReader::from_raw(stream)?;
        Ok(reader.collect::<Result<Vec<_>, _>>()?)
    };
    Some(read())
}

/// Copies the part of a caller's versioned options struct that its `struct_size` covers
/// into a zeroed `T`, so that fields the caller's ABI version lacks read as zero.
///
/// # Safety
/// `ptr` is NULL or points to at least `struct_size` readable bytes starting with a
/// `size_t struct_size`. Every field of `T` is valid when zeroed.
unsafe fn read_versioned<T>(ptr: *const T, min_size: usize) -> Result<Option<T>, Error> {
    if ptr.is_null() {
        return Ok(None);
    }
    let size = std::ptr::read_unaligned(ptr.cast::<usize>());
    if size < min_size {
        return Err(invalid(&format!("options.struct_size is {size}, expected at least {min_size}")));
    }
    let mut out = std::mem::MaybeUninit::<T>::zeroed();
    std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr().cast::<u8>(), size.min(std::mem::size_of::<T>()));
    Ok(Some(out.assume_init()))
}

/// The lake and Delta store options `options` describe.
unsafe fn lake_options(options: *const GammaLakeOptions) -> Result<(LakeOptions, DeltaOptions), Error> {
    let mut out = LakeOptions::default();
    let mut delta = DeltaOptions::default();
    let Some(o) = read_versioned(options, OPTIONS_MIN_SIZE)? else {
        return Ok((out, delta));
    };
    // Taken first, so that the library owns the lock's context whether or not the rest is valid.
    out.lock = take_lock(o.lock)?;
    for (field, ptr, what) in [
        (&mut out.primary_sort_key, o.primary_sort_key, "options.primary_sort_key"),
        (&mut out.index_path, o.index_path, "options.index_path"),
        (&mut out.feature_metadata_path, o.feature_metadata_path, "options.feature_metadata_path"),
        (&mut out.table_metadata_path, o.table_metadata_path, "options.table_metadata_path"),
        (&mut out.transaction_log_path, o.transaction_log_path, "options.transaction_log_path"),
        (&mut out.table_name_prefix, o.table_name_prefix, "options.table_name_prefix"),
        (&mut delta.compression, o.compression, "options.compression"),
    ] {
        if !ptr.is_null() {
            *field = string(ptr, what)?.to_string();
        }
    }
    if o.target_file_size != 0 {
        delta.target_file_size = o.target_file_size;
    }
    if o.batch_size != 0 {
        out.batch_size = usize::try_from(o.batch_size).map_err(|_| invalid("options.batch_size does not fit in size_t"))?;
    }
    out.validate = o.validate != 0;
    if o.memory_limit != 0 || o.has_memory_limit != 0 {
        out.memory_limit = Some(usize::try_from(o.memory_limit).map_err(|_| invalid("options.memory_limit does not fit in size_t"))?);
    }
    if o.n_storage_options > 0 {
        if o.storage_option_keys.is_null() || o.storage_option_values.is_null() {
            return Err(invalid(
                "options.storage_option_keys and options.storage_option_values must not be NULL \
                 when options.n_storage_options is positive",
            ));
        }
        let keys = std::slice::from_raw_parts(o.storage_option_keys, o.n_storage_options);
        let values = std::slice::from_raw_parts(o.storage_option_values, o.n_storage_options);
        for (i, (&key, &value)) in keys.iter().zip(values).enumerate() {
            let key = string(key, "options.storage_option_keys")?.to_string();
            // Values can be secrets, so messages name the key only.
            if value.is_null() {
                return Err(invalid(&format!("storage option {key:?} has a NULL value")));
            }
            let value = CStr::from_ptr(value)
                .to_str()
                .map_err(|_| invalid(&format!("storage option {key:?} is not UTF-8")))?
                .to_string();
            if delta.storage_options.insert(key.clone(), value).is_some() {
                return Err(invalid(&format!("storage option {key:?} appears twice (at index {i})")));
            }
        }
    }
    Ok((out, delta))
}

unsafe fn add_options(options: *const GammaLakeAddOptions) -> Result<AddOptions, Error> {
    let mut out = AddOptions::default();
    let Some(o) = read_versioned(options, ADD_OPTIONS_MIN_SIZE)? else {
        return Ok(out);
    };
    if !o.owner.is_null() {
        out.owner = string(o.owner, "options.owner")?.to_string();
    }
    out.signal_type = match o.signal_type {
        GAMMA_LAKE_SIGNAL_FEATURE => SignalType::Feature,
        GAMMA_LAKE_SIGNAL_TARGET => SignalType::Target,
        GAMMA_LAKE_SIGNAL_AS_OF => SignalType::AsOf,
        GAMMA_LAKE_SIGNAL_SPARSE => SignalType::Sparse,
        other => return Err(invalid(&format!("unknown signal_type {other}"))),
    };
    out.overlap_mode = match o.overlap_mode {
        GAMMA_LAKE_OVERLAP_COPY => OverlapMode::Copy,
        GAMMA_LAKE_OVERLAP_MERGE => OverlapMode::Merge,
        other => return Err(invalid(&format!("unknown overlap_mode {other}"))),
    };
    if !o.feature_params.is_null() {
        out.feature_params = Some(string(o.feature_params, "options.feature_params")?.to_string());
    }
    out.allow_new_index_values = o.reject_new_index_values == 0;
    out.annotations = annotations(o.annotations, o.n_annotations, "options.annotations")?;
    Ok(out)
}

unsafe fn annotations(ptr: *const GammaLakeAnnotation, n: usize, what: &str) -> Result<Vec<Annotation>, Error> {
    let optional = |ptr: *const c_char, what: &str| (!ptr.is_null()).then(|| string(ptr, what).map(str::to_string)).transpose();
    slice(ptr, n, what)?
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let tags = if a.tags.is_null() && a.n_tags == 0 {
                None
            } else {
                Some(
                    strings(a.tags, a.n_tags, &format!("{what}[{i}].tags"))?
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                )
            };
            Ok(Annotation {
                feature_name: string(a.feature_name, &format!("{what}[{i}].feature_name"))?.to_string(),
                table_addr: optional(a.table_addr, &format!("{what}[{i}].table_addr"))?,
                comment: optional(a.comment, &format!("{what}[{i}].comment"))?,
                tags,
            })
        })
        .collect()
}

/// Creates the metadata and index tables of a lake at base_path, or opens it if they exist.
/// index_schema holds the sort keys, one of which must be primary_sort_key (NULL for
/// "timestamp"). index_schema is moved in: it has been released when the call returns,
/// successfully or not. On success *out receives a handle to pass to gamma_lake_close.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_create(
    base_path: *const c_char,
    primary_sort_key: *const c_char,
    index_schema: *mut FFI_ArrowSchema,
    out: *mut *mut GammaLake,
) -> i32 {
    guard(|| {
        let schema = take_schema(index_schema);
        let mut options = LakeOptions::default();
        if !primary_sort_key.is_null() {
            options.primary_sort_key = string(primary_sort_key, "primary_sort_key")?.to_string();
        }
        create(base_path, (options, DeltaOptions::default()), schema, out)
    })
}

/// As gamma_lake_create, with every option of GammaLakeOptions. options may be NULL.
/// index_schema is moved in even when options are invalid.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_create_with_options(
    base_path: *const c_char,
    options: *const GammaLakeOptions,
    index_schema: *mut FFI_ArrowSchema,
    out: *mut *mut GammaLake,
) -> i32 {
    guard(|| {
        let schema = take_schema(index_schema);
        create(base_path, lake_options(options)?, schema, out)
    })
}

/// Moves the caller's schema in, leaving it released.
pub(crate) unsafe fn take_schema(schema: *mut FFI_ArrowSchema) -> Option<FFI_ArrowSchema> {
    (!schema.is_null() && (*schema).release.is_some()).then(|| FFI_ArrowSchema::from_raw(schema))
}

unsafe fn create(
    base_path: *const c_char,
    (options, delta): (LakeOptions, DeltaOptions),
    schema: Option<FFI_ArrowSchema>,
    out: *mut *mut GammaLake,
) -> Result<(), Error> {
    if out.is_null() {
        return Err(invalid("out is NULL"));
    }
    let schema = Schema::try_from(&schema.ok_or_else(|| invalid("index_schema is NULL"))?)?;
    let base = string(base_path, "base_path")?;
    let store = DeltaStore::new(base, delta)?;
    let lake = gamma_lake::create(store, Arc::new(schema), options)?;
    *out = lake_into_handle(lake);
    Ok(())
}

/// Adds the non-key columns of input as features (or targets), with the sort keys. New keys
/// are added to the index, unless reject_new_index_values is set, and every feature and
/// target table is padded with null rows so that it stays aligned to the index by position;
/// as-of and sparse tables are not. options may be NULL for the defaults (feature, COPY,
/// "missing_owner").
///
/// Each write is recorded in the transaction log. A write that fails before committing
/// anything returns the status of its error and leaves the lake unchanged. A write that fails
/// after committing some of its tables restores each of them to the version it read and
/// returns GAMMA_LAKE_ERR_WRITE; gamma_lake_last_error_info gives the error it failed with as
/// the cause. If the restore succeeded, the lake is unchanged and n_committed is 0. If it was
/// impossible, because another writer committed to one of those tables since, or failed, the
/// lake may hold part of the write, and committed names the tables that may. A
/// GAMMA_LAKE_ERR_CONFLICT status or cause means another writer committed to a table after
/// this write read it; the write can be run again.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_add(lake: *const GammaLake, input: *mut FFI_ArrowArrayStream, options: *const GammaLakeAddOptions) -> i32 {
    guard(|| {
        let batches = take_stream(input);
        let options = add_options(options)?;
        let lake = lake_ref(lake)?;
        let batches = batches.ok_or_else(|| invalid("input is NULL or released"))??;
        lake.add(batches, &options)
    })
}

/// Adds the sort keys of input to the index without features. Other columns are ignored.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_add_index_rows(lake: *const GammaLake, input: *mut FFI_ArrowArrayStream) -> i32 {
    guard(|| {
        let batches = take_stream(input);
        let lake = lake_ref(lake)?;
        let batches = batches.ok_or_else(|| invalid("input is NULL or released"))??;
        lake.add_index_rows(batches)
    })
}

/// Closes a lake. NULL is ignored. Streams obtained from the lake remain valid.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_close(lake: *mut GammaLake) {
    if !lake.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(Box::from_raw(lake))));
    }
}

/// Writes the index schema, whose fields are the sort keys, to *out. The caller releases it.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_sort_keys(lake: *const GammaLake, out: *mut FFI_ArrowSchema) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        let schema = FFI_ArrowSchema::try_from(lake_ref(lake)?.index_schema().as_ref())?;
        std::ptr::write(out, schema);
        Ok(())
    })
}

/// Rows of the feature metadata table matching predicate.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_feature_metadata(
    lake: *const GammaLake,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, predicate, out, |l, d| l.feature_metadata(d))
}

/// Rows of the table metadata table matching predicate.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_table_metadata(
    lake: *const GammaLake,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, predicate, out, |l, d| l.table_metadata(d))
}

/// Rows of the transaction log matching predicate, one for each state a write reaches:
/// "pending", then "success", or "failed" and possibly "rolled_back". Columns are
/// transaction_id, status, owner, signal_type, started_at and updated_at (microsecond UTC
/// timestamps) and error. Empty when the lake has no log yet.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_transaction_log(
    lake: *const GammaLake,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, predicate, out, |l, d| l.transaction_log(d))
}

/// Rows of the index matching predicate, in no particular order.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_index(lake: *const GammaLake, predicate: *const GammaLakePredicate, out: *mut FFI_ArrowArrayStream) -> i32 {
    stream_call(lake, predicate, out, |l, d| l.index(d))
}

/// The feature metadata row of the highest version of each feature.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_latest_features(lake: *const GammaLake, out: *mut FFI_ArrowArrayStream) -> i32 {
    stream_call(lake, std::ptr::null(), out, |l, _| l.latest_features())
}

/// Reads the latest version of each named feature and target, aligned to the index rows
/// matching predicate and sorted by the sort keys. Columns are the resolved names in
/// request order (duplicates removed) followed by the sort keys. Names without metadata
/// are skipped; GAMMA_LAKE_ERR_MISSING_FEATURES if none resolve. Every target must be
/// registered as a target signal. predicate may only reference sort keys. features or
/// targets may be NULL when their count is 0.
///
/// The predicate filters the index and every feature table. Feature and target tables are
/// then matched by row position after sorting by the sort keys (nulls first); keys are not
/// joined or checked. Tables shorter than the index read as null at the end. As-of and
/// sparse tables are joined to the index as described for GAMMA_LAKE_SIGNAL_AS_OF.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_read(
    lake: *const GammaLake,
    features: *const *const c_char,
    n_features: usize,
    targets: *const *const c_char,
    n_targets: usize,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, predicate, out, |l, d| {
        let features = strings(features, n_features, "features")?;
        let targets = strings(targets, n_targets, "targets")?;
        l.read(&features, &targets, d)
    })
}

/// Reads each of the n features at the version at the same index of versions, as
/// gamma_lake_read reads the latest versions. GAMMA_LAKE_ERR_MISSING_FEATURES if any pair has
/// no feature metadata row; GAMMA_LAKE_ERR_INVALID_ARGUMENT if a name appears twice.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_read_versions(
    lake: *const GammaLake,
    features: *const *const c_char,
    versions: *const i64,
    n: usize,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, predicate, out, |l, d| {
        let features = strings(features, n, "features")?;
        if n > 0 && versions.is_null() {
            return Err(invalid("versions is NULL"));
        }
        let versions = if n == 0 { &[][..] } else { std::slice::from_raw_parts(versions, n) };
        let pairs: Vec<(&str, i64)> = features.into_iter().zip(versions.iter().copied()).collect();
        l.read_versions(&pairs, d)
    })
}

/// Sets the comment and tags of one feature version: the latest when table_addr is NULL,
/// otherwise the version stored in that table. They belong to the feature's column in that
/// table, so every version stored there shares them, and a new version written to a new
/// table starts without them. comment NULL keeps the stored comment; tags NULL (with
/// n_tags 0) keeps the stored tags, while a non-NULL tags with n_tags 0 clears them.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_annotate(
    lake: *const GammaLake,
    feature_name: *const c_char,
    table_addr: *const c_char,
    comment: *const c_char,
    tags: *const *const c_char,
    n_tags: usize,
) -> i32 {
    guard(|| {
        let optional = |ptr: *const c_char, what| (!ptr.is_null()).then(|| string(ptr, what).map(str::to_string)).transpose();
        let tags = if tags.is_null() && n_tags == 0 {
            None
        } else {
            let tags = strings(tags, n_tags, "tags")?;
            Some(tags.into_iter().map(str::to_string).collect())
        };
        let annotation = Annotation {
            feature_name: string(feature_name, "feature_name")?.to_string(),
            table_addr: optional(table_addr, "table_addr")?,
            comment: optional(comment, "comment")?,
            tags,
        };
        lake_ref(lake)?.annotate(&[annotation])
    })
}

/// Restores the lake to how it was at at_micros, in microseconds since the Unix epoch: the
/// index and metadata tables first, then every table the restored feature metadata refers
/// to. A table with no commit after at_micros is left as it is, and tables created after it
/// are left in place, unreferenced. Restore is not atomic: GAMMA_LAKE_ERR_WRITE means it
/// failed after restoring some tables, which gamma_lake_last_error names. Other writers must
/// not run at the same time.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_restore(lake: *const GammaLake, at_micros: i64) -> i32 {
    guard(|| lake_ref(lake)?.restore(at_micros))
}

/// The comment and tags of each of the n features in the table at the same index of
/// table_addrs, as columns feature_name, table_addr, comment (null when unset) and tags (list
/// of strings, empty when unset), one row per pair in order.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_annotations(
    lake: *const GammaLake,
    features: *const *const c_char,
    table_addrs: *const *const c_char,
    n: usize,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, std::ptr::null(), out, |l, _| {
        let features = strings(features, n, "features")?;
        let addrs = strings(table_addrs, n, "table_addrs")?;
        let pairs: Vec<(&str, &str)> = features.into_iter().zip(addrs).collect();
        let batch = l.annotations(&pairs)?;
        Ok(BatchStream::from_batches(batch.schema(), vec![batch]))
    })
}

/// The latest feature metadata row of each named feature, in order, or of every feature
/// when n is 0, followed by its comment and tags columns as in gamma_lake_annotations.
/// GAMMA_LAKE_ERR_MISSING_FEATURES if a name has no metadata.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_describe(
    lake: *const GammaLake,
    features: *const *const c_char,
    n: usize,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, std::ptr::null(), out, |l, _| {
        let features = strings(features, n, "features")?;
        let batch = l.describe(&features)?;
        Ok(BatchStream::from_batches(batch.schema(), vec![batch]))
    })
}

/// Shared shape of the schema-returning entry points.
unsafe fn schema_call(lake: *const GammaLake, out: *mut FFI_ArrowSchema, body: impl FnOnce(&Lake) -> Result<SchemaRef, Error>) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        let schema = FFI_ArrowSchema::try_from(body(lake_ref(lake)?)?.as_ref())?;
        std::ptr::write(out, schema);
        Ok(())
    })
}

/// Where the lake's tables are: a local directory or URL. NULL for a NULL lake. Valid until
/// the lake is closed.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_location(lake: *const GammaLake) -> *const c_char {
    lake.as_ref().map_or(std::ptr::null(), |l| l.location.as_ptr())
}

/// The lake's primary sort key. NULL for a NULL lake. Valid until the lake is closed.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_primary_sort_key(lake: *const GammaLake) -> *const c_char {
    lake.as_ref().map_or(std::ptr::null(), |l| l.primary_sort_key.as_ptr())
}

/// Writes the schema of the feature metadata table to *out. The caller releases it.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_feature_metadata_schema(lake: *const GammaLake, out: *mut FFI_ArrowSchema) -> i32 {
    schema_call(lake, out, Lake::feature_metadata_schema)
}

/// Writes the schema of the table metadata table to *out. The caller releases it.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_table_metadata_schema(lake: *const GammaLake, out: *mut FFI_ArrowSchema) -> i32 {
    schema_call(lake, out, Lake::table_metadata_schema)
}

/// Writes the schema of the transaction log, as gamma_lake_transaction_log returns it, to
/// *out. The caller releases it.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_transaction_log_schema(lake: *const GammaLake, out: *mut FFI_ArrowSchema) -> i32 {
    schema_call(lake, out, Lake::transaction_log_schema)
}

/// One feature metadata row that gamma_lake_read_selected reads: a feature version stored in
/// table_addr. feature_params may be NULL; signal_type is as in the feature metadata, such
/// as "feature" or "as_of_feature".
#[repr(C)]
pub struct GammaLakeSelectedFeature {
    pub name: *const c_char,
    pub table_addr: *const c_char,
    pub signal_type: *const c_char,
    pub feature_params: *const c_char,
}

unsafe fn selected(ptr: *const GammaLakeSelectedFeature, n: usize) -> Result<Vec<SelectedFeature>, Error> {
    slice(ptr, n, "features")?
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let field = |ptr, what| string(ptr, &format!("features[{i}].{what}")).map(str::to_string);
            Ok(SelectedFeature {
                name: field(f.name, "name")?,
                table_addr: field(f.table_addr, "table_addr")?,
                signal_type: field(f.signal_type, "signal_type")?,
                feature_params: (!f.feature_params.is_null())
                    .then(|| field(f.feature_params, "feature_params"))
                    .transpose()?,
            })
        })
        .collect()
}

/// The selected features as one batch with columns name, table_addr, signal_type and
/// feature_params (null when unset).
fn selected_stream(features: Vec<SelectedFeature>) -> Result<BatchStream, Error> {
    let column = |f: fn(&SelectedFeature) -> Option<&str>| -> ArrayRef { Arc::new(features.iter().map(f).collect::<StringArray>()) };
    let batch = RecordBatch::try_from_iter([
        ("name", column(|f| Some(&f.name))),
        ("table_addr", column(|f| Some(&f.table_addr))),
        ("signal_type", column(|f| Some(&f.signal_type))),
        ("feature_params", column(|f| f.feature_params.as_deref())),
    ])?;
    Ok(BatchStream::from_batches(batch.schema(), vec![batch]))
}

/// The feature metadata rows gamma_lake_read reads for the same features and targets, in
/// output order, as columns name, table_addr, signal_type and feature_params (null when
/// unset).
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_resolve(
    lake: *const GammaLake,
    features: *const *const c_char,
    n_features: usize,
    targets: *const *const c_char,
    n_targets: usize,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, std::ptr::null(), out, |l, _| {
        let features = strings(features, n_features, "features")?;
        let targets = strings(targets, n_targets, "targets")?;
        selected_stream(l.resolve_latest(&features, &targets)?)
    })
}

/// The feature metadata row of each of the n features at the version at the same index of
/// versions, in order, as gamma_lake_resolve returns rows.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_resolve_versions(
    lake: *const GammaLake,
    features: *const *const c_char,
    versions: *const i64,
    n: usize,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, std::ptr::null(), out, |l, _| {
        let features = strings(features, n, "features")?;
        let versions = slice(versions, n, "versions")?;
        let pairs: Vec<(&str, i64)> = features.into_iter().zip(versions.iter().copied()).collect();
        selected_stream(l.resolve_versions(&pairs)?)
    })
}

/// Reads the n feature versions that features describe, aligned to the index rows matching
/// predicate, as gamma_lake_read reads the versions it resolves.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_read_selected(
    lake: *const GammaLake,
    features: *const GammaLakeSelectedFeature,
    n: usize,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, predicate, out, |l, d| l.read_selected(&selected(features, n)?, d))
}

/// Writes the schema of what gamma_lake_read_selected returns for features to *out. The
/// caller releases it.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_read_selected_schema(
    lake: *const GammaLake,
    features: *const GammaLakeSelectedFeature,
    n: usize,
    out: *mut FFI_ArrowSchema,
) -> i32 {
    schema_call(lake, out, |l| l.read_selected_schema(&selected(features, n)?))
}

/// A runtime-computed feature: a Polars expression, stored as text, over the features in
/// roots.
#[repr(C)]
pub struct GammaLakeExpression {
    pub name: *const c_char,
    pub expression: *const c_char,
    pub roots: *const *const c_char,
    pub n_roots: usize,
}

/// Registers n runtime-computed features with owner (NULL for "missing_owner"). The library
/// stores the expressions and never evaluates them.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_add_expressions(
    lake: *const GammaLake,
    expressions: *const GammaLakeExpression,
    n: usize,
    owner: *const c_char,
) -> i32 {
    guard(|| {
        let expressions = slice(expressions, n, "expressions")?
            .iter()
            .enumerate()
            .map(|(i, e)| {
                Ok(Expression {
                    name: string(e.name, &format!("expressions[{i}].name"))?.to_string(),
                    expression: string(e.expression, &format!("expressions[{i}].expression"))?.to_string(),
                    roots: strings(e.roots, e.n_roots, &format!("expressions[{i}].roots"))?
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let owner = if owner.is_null() { "missing_owner" } else { string(owner, "owner")? };
        lake_ref(lake)?.add_expressions(&expressions, owner)
    })
}

/// Moves the latest versions of the n features into one new table. On success *out receives
/// its address, to free with gamma_lake_string_free, or NULL when they already share one.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_consolidate(lake: *const GammaLake, features: *const *const c_char, n: usize, out: *mut *mut c_char) -> i32 {
    guard(|| {
        if out.is_null() {
            return Err(invalid("out is NULL"));
        }
        let table = lake_ref(lake)?.consolidate(&strings(features, n, "features")?)?;
        *out = table.map_or(std::ptr::null_mut(), |t| c_string(&t).into_raw());
        Ok(())
    })
}

/// Frees a string returned by this library. NULL is ignored.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_string_free(string: *mut c_char) {
    if !string.is_null() {
        drop(CString::from_raw(string));
    }
}

/// Rewrites the index and each table of dense features or targets whose rows a scan in key
/// order does not return in key order, so that reads need not sort them, and writes the
/// addresses of the tables rewritten to *out as one column, table_addr. Each table is
/// rewritten in one commit that changes no values. Like restore, this is not atomic across
/// tables: GAMMA_LAKE_ERR_WRITE means it failed after rewriting some tables, which
/// gamma_lake_last_error names. Other writers must not run at the same time.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_sort_tables(lake: *const GammaLake, out: *mut FFI_ArrowArrayStream) -> i32 {
    stream_call(lake, std::ptr::null(), out, |l, _| {
        let addrs: ArrayRef = Arc::new(StringArray::from(l.sort_tables()?));
        let batch = RecordBatch::try_from_iter([("table_addr", addrs)])?;
        Ok(BatchStream::from_batches(batch.schema(), vec![batch]))
    })
}

/// Sets the comments and tags of n feature versions in one write, as gamma_lake_annotate
/// sets those of one.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_annotate_many(lake: *const GammaLake, annotations: *const GammaLakeAnnotation, n: usize) -> i32 {
    guard(|| {
        let annotations = self::annotations(annotations, n, "annotations")?;
        lake_ref(lake)?.annotate(&annotations)
    })
}

/// Unstable, for gamma-lake's own tests: the number of streams this library returned that
/// are not released yet. It may change or go away in any release.
#[no_mangle]
pub extern "C" fn gamma_lake_unstable_live_streams() -> usize {
    gamma_lake::live_streams()
}

/// Unstable, for gamma-lake's own tests: the number of table scans sorted because their rows
/// arrived out of key order. It may change or go away in any release.
#[no_mangle]
pub extern "C" fn gamma_lake_unstable_sorted_scans() -> usize {
    gamma_lake::sorted_scans()
}

/// Unstable, for gamma-lake's own tests: the number of ordered scans of Delta tables that
/// did not read files in key order. It may change or go away in any release.
#[no_mangle]
pub extern "C" fn gamma_lake_unstable_ordered_scan_fallbacks() -> usize {
    gamma_lake::ordered_scan_fallbacks()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_matches_status_and_op_constants() {
        let header = include_str!("../include/gamma_lake.h");
        let constants = [
            ("GAMMA_LAKE_OK", GAMMA_LAKE_OK),
            ("GAMMA_LAKE_ERR_INVALID_ARGUMENT", GAMMA_LAKE_ERR_INVALID_ARGUMENT),
            ("GAMMA_LAKE_ERR_NOT_INITIALIZED", GAMMA_LAKE_ERR_NOT_INITIALIZED),
            ("GAMMA_LAKE_ERR_MISSING_FEATURES", GAMMA_LAKE_ERR_MISSING_FEATURES),
            ("GAMMA_LAKE_ERR_UNSUPPORTED", GAMMA_LAKE_ERR_UNSUPPORTED),
            ("GAMMA_LAKE_ERR_INVALID_PREDICATE", GAMMA_LAKE_ERR_INVALID_PREDICATE),
            ("GAMMA_LAKE_ERR_INTEGRITY", GAMMA_LAKE_ERR_INTEGRITY),
            ("GAMMA_LAKE_ERR_ENGINE", GAMMA_LAKE_ERR_ENGINE),
            ("GAMMA_LAKE_ERR_MISREGISTERED_TARGETS", GAMMA_LAKE_ERR_MISREGISTERED_TARGETS),
            ("GAMMA_LAKE_ERR_WRITE", GAMMA_LAKE_ERR_WRITE),
            ("GAMMA_LAKE_ERR_CONFLICT", GAMMA_LAKE_ERR_CONFLICT),
            ("GAMMA_LAKE_ERR_FORKED", GAMMA_LAKE_ERR_FORKED),
            ("GAMMA_LAKE_ERR_LOCK", GAMMA_LAKE_ERR_LOCK),
            ("GAMMA_LAKE_ERR_VERSION", GAMMA_LAKE_ERR_VERSION),
            ("GAMMA_LAKE_IO_NONE", GAMMA_LAKE_IO_NONE),
            ("GAMMA_LAKE_IO_OTHER", GAMMA_LAKE_IO_OTHER),
            ("GAMMA_LAKE_ERR_INTERNAL", GAMMA_LAKE_ERR_INTERNAL),
            ("GAMMA_LAKE_SIGNAL_FEATURE", GAMMA_LAKE_SIGNAL_FEATURE),
            ("GAMMA_LAKE_SIGNAL_TARGET", GAMMA_LAKE_SIGNAL_TARGET),
            ("GAMMA_LAKE_SIGNAL_AS_OF", GAMMA_LAKE_SIGNAL_AS_OF),
            ("GAMMA_LAKE_SIGNAL_SPARSE", GAMMA_LAKE_SIGNAL_SPARSE),
            ("GAMMA_LAKE_OVERLAP_COPY", GAMMA_LAKE_OVERLAP_COPY),
            ("GAMMA_LAKE_OVERLAP_MERGE", GAMMA_LAKE_OVERLAP_MERGE),
            ("GAMMA_LAKE_OP_EQ", GAMMA_LAKE_OP_EQ),
            ("GAMMA_LAKE_OP_NOT_EQ", GAMMA_LAKE_OP_NOT_EQ),
            ("GAMMA_LAKE_OP_LT", GAMMA_LAKE_OP_LT),
            ("GAMMA_LAKE_OP_LT_EQ", GAMMA_LAKE_OP_LT_EQ),
            ("GAMMA_LAKE_OP_GT", GAMMA_LAKE_OP_GT),
            ("GAMMA_LAKE_OP_GT_EQ", GAMMA_LAKE_OP_GT_EQ),
            ("GAMMA_LAKE_OP_IN", GAMMA_LAKE_OP_IN),
            ("GAMMA_LAKE_OP_NOT_IN", GAMMA_LAKE_OP_NOT_IN),
            ("GAMMA_LAKE_OP_IS_NULL", GAMMA_LAKE_OP_IS_NULL),
            ("GAMMA_LAKE_OP_IS_NOT_NULL", GAMMA_LAKE_OP_IS_NOT_NULL),
        ];
        for (name, value) in constants {
            let define = format!("#define {name} {value}\n");
            assert!(header.contains(&define), "header is missing `{}`", define.trim());
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn options_layout_matches_the_header() {
        // The same values are asserted with _Static_assert in tests/write.c.
        assert_eq!(size_of::<GammaLakeAddOptions>(), 56);
        assert_eq!(offset_of!(GammaLakeAddOptions, reject_new_index_values), 32);
        assert_eq!(offset_of!(GammaLakeAddOptions, annotations), 40);
        assert_eq!(ADD_OPTIONS_MIN_SIZE, 36);
        assert_eq!(size_of::<GammaLakeOptions>(), 136);
        assert_eq!(offset_of!(GammaLakeOptions, lock), 120);
        assert_eq!(offset_of!(GammaLakeOptions, has_memory_limit), 128);
        assert_eq!(size_of::<GammaLakeErrorInfo>(), 96);
        assert_eq!(offset_of!(GammaLakeErrorInfo, io_kind), 32);
        assert_eq!(offset_of!(GammaLakeErrorInfo, lock_error), 88);
        assert_eq!(size_of::<GammaLakeLock>(), 56);
        assert_eq!(OPTIONS_MIN_SIZE, 120);
        assert_eq!(offset_of!(GammaLakeOptions, transaction_log_path), 40);
        assert_eq!(offset_of!(GammaLakeOptions, compression), 56);
        assert_eq!(offset_of!(GammaLakeOptions, target_file_size), 64);
        assert_eq!(offset_of!(GammaLakeOptions, batch_size), 72);
        assert_eq!(offset_of!(GammaLakeOptions, validate), 80);
        assert_eq!(offset_of!(GammaLakeOptions, storage_option_keys), 88);
        assert_eq!(offset_of!(GammaLakeOptions, storage_option_values), 96);
        assert_eq!(offset_of!(GammaLakeOptions, n_storage_options), 104);
        assert_eq!(offset_of!(GammaLakeOptions, memory_limit), 112);
    }

    #[test]
    fn options_map_to_lake_options() {
        let option_keys = [c"AWS_REGION".as_ptr(), c"timeout".as_ptr()];
        let option_values = [c"eu-west-1".as_ptr(), c"5s".as_ptr()];
        let o = GammaLakeOptions {
            struct_size: size_of::<GammaLakeOptions>(),
            primary_sort_key: c"date".as_ptr(),
            index_path: c"i".as_ptr(),
            feature_metadata_path: c"fm".as_ptr(),
            table_metadata_path: c"tm".as_ptr(),
            transaction_log_path: c"tl".as_ptr(),
            table_name_prefix: c"t_".as_ptr(),
            compression: c"snappy".as_ptr(),
            target_file_size: 7,
            batch_size: 3,
            validate: 1,
            storage_option_keys: option_keys.as_ptr(),
            storage_option_values: option_values.as_ptr(),
            n_storage_options: 2,
            memory_limit: 1 << 20,
            lock: std::ptr::null(),
            has_memory_limit: 0,
        };
        let (got, delta) = unsafe { lake_options(&o) }.unwrap();
        assert_eq!(got.memory_limit, Some(1 << 20));
        assert_eq!(delta.storage_options.len(), 2);
        assert_eq!(delta.storage_options["AWS_REGION"], "eu-west-1");
        let keys = [c"k".as_ptr(), c"k".as_ptr()];
        let secret = [c"hunter2".as_ptr(), std::ptr::null()];
        for (values, n) in [(secret.as_ptr(), 2), (std::ptr::null(), 1)] {
            let o = GammaLakeOptions {
                storage_option_keys: keys.as_ptr(),
                storage_option_values: values,
                n_storage_options: n,
                ..o
            };
            let err = unsafe { lake_options(&o) }.unwrap_err().to_string();
            assert!(!err.contains("hunter2"), "{err}");
        }
        assert_eq!(
            (
                got.primary_sort_key.as_str(),
                got.index_path.as_str(),
                got.feature_metadata_path.as_str(),
                got.table_metadata_path.as_str(),
                got.transaction_log_path.as_str(),
                got.table_name_prefix.as_str(),
                delta.compression.as_str(),
            ),
            ("date", "i", "fm", "tm", "tl", "t_", "snappy")
        );
        assert_eq!((delta.target_file_size, got.batch_size, got.validate), (7, 3, true));

        let defaults = unsafe { lake_options(std::ptr::null()) }.unwrap();
        let zeroed = GammaLakeOptions {
            struct_size: size_of::<GammaLakeOptions>(),
            ..unsafe { std::mem::zeroed() }
        };
        let from_zeroed = unsafe { lake_options(&zeroed) }.unwrap();
        assert_eq!(format!("{defaults:?}"), format!("{from_zeroed:?}"));
        assert_eq!(
            format!("{defaults:?}"),
            format!("{:?}", (LakeOptions::default(), DeltaOptions::default()))
        );
    }

    #[test]
    fn options_are_read_within_struct_size() {
        let mut words = [0u64; OPTIONS_MIN_SIZE / 8 + 2];
        words[0] = OPTIONS_MIN_SIZE as u64 - 8;
        assert!(unsafe { lake_options(words.as_ptr().cast()) }.is_err());
        // A newer caller with fields this library does not know.
        words[0] = size_of_val(&words) as u64;
        words[words.len() - 1] = u64::MAX;
        let (got, _) = unsafe { lake_options(words.as_ptr().cast()) }.unwrap();
        assert_eq!(got.batch_size, LakeOptions::default().batch_size);
    }

    #[test]
    fn owned_copies_nulls_and_children() {
        use gamma_lake::arrow::array::{Array, DictionaryArray};
        use gamma_lake::arrow::datatypes::Int32Type;

        let dictionary: DictionaryArray<Int32Type> = vec![Some("a"), None, Some("b"), Some("a")].into_iter().collect();
        let data = dictionary.slice(1, 3).into_data();
        let copy = owned(&data).unwrap();
        assert_eq!(copy, data);
        let values = |d: &ArrayData| d.child_data()[0].buffers()[1].as_ptr();
        assert_ne!(values(&copy), values(&data));
        assert_ne!(copy.nulls().unwrap().buffer().as_ptr(), data.nulls().unwrap().buffer().as_ptr());
    }

    #[test]
    fn panics_while_reading_a_returned_stream_are_errors() {
        struct Panics(SchemaRef);
        impl Iterator for Panics {
            type Item = Result<RecordBatch, ArrowError>;
            fn next(&mut self) -> Option<Self::Item> {
                panic!("reader exploded")
            }
        }
        impl RecordBatchReader for Panics {
            fn schema(&self) -> SchemaRef {
                self.0.clone()
            }
        }

        let mut stream = FFI_ArrowArrayStream::empty();
        unsafe { export(Panics(Arc::new(Schema::empty())), &mut stream) };
        let mut batch = FFI_ArrowArray::empty();
        let rc = unsafe { (stream.get_next.unwrap())(&mut stream, &mut batch) };
        assert_ne!(rc, 0);
        assert!(batch.is_released());
        let message = unsafe { CStr::from_ptr((stream.get_last_error.unwrap())(&mut stream)) };
        let message = message.to_str().unwrap();
        assert!(message.contains("reader exploded"), "{message}");
        // The stream ends after a panic.
        assert_eq!(unsafe { (stream.get_next.unwrap())(&mut stream, &mut batch) }, 0);
        assert!(batch.is_released());
        unsafe { (stream.release.unwrap())(&mut stream) };
    }

    #[test]
    fn error_details_describe_the_cause() {
        let io = |kind| Error::Store(Box::new(std::io::Error::new(kind, "io")));
        assert_eq!(detail(io(ErrorKind::NotFound)).io_kind, GAMMA_LAKE_IO_NOT_FOUND);
        assert_eq!(detail(io(ErrorKind::UnexpectedEof)).io_kind, GAMMA_LAKE_IO_OTHER);
        assert_eq!(detail(invalid("x")).io_kind, GAMMA_LAKE_IO_NONE);

        let write = Error::Write {
            phase: "writing table t".into(),
            committed: vec!["index".into(), "t".into()],
            source: Box::new(Error::Conflict { table: "t".into() }),
        };
        let message = write.to_string();
        assert_eq!(set_error(write), GAMMA_LAKE_ERR_WRITE);
        let mut info: GammaLakeErrorInfo = unsafe { std::mem::zeroed() };
        info.struct_size = size_of::<GammaLakeErrorInfo>();
        assert_eq!(unsafe { gamma_lake_last_error_info(&mut info) }, GAMMA_LAKE_OK);
        let text = |ptr: *const c_char| unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_string();
        assert_eq!((info.status, info.cause_status), (GAMMA_LAKE_ERR_WRITE, GAMMA_LAKE_ERR_CONFLICT));
        assert_eq!(text(info.message), message);
        assert_eq!(text(info.phase), "writing table t");
        assert_eq!(text(info.table), "t");
        let committed: Vec<String> = unsafe { std::slice::from_raw_parts(info.committed, info.n_committed) }
            .iter()
            .map(|t| text(*t))
            .collect();
        assert_eq!(committed, ["index", "t"]);

        set_error(Error::Unsupported {
            feature: "f".into(),
            signal_type: "s".into(),
        });
        assert_eq!(unsafe { gamma_lake_last_error_info(&mut info) }, GAMMA_LAKE_OK);
        assert_eq!((text(info.feature), text(info.signal_type)), ("f".to_string(), "s".to_string()));
        assert!(info.phase.is_null() && info.n_committed == 0);
    }

    #[test]
    fn forked_has_its_own_status_and_message() {
        assert_eq!(status(&Error::Forked), GAMMA_LAKE_ERR_FORKED);
        assert!(!message(&Error::Forked).contains("spawn"));
    }

    #[test]
    fn literals_are_consumed_on_error() {
        let values: ArrayRef = Arc::new(gamma_lake::arrow::array::Int64Array::from(vec![1]));
        let (mut array, mut schema) = gamma_lake::arrow::ffi::to_ffi(&values.to_data()).unwrap();
        let term = GammaLakeTerm {
            column: std::ptr::null(),
            op: GAMMA_LAKE_OP_EQ,
            values: &mut array,
            values_schema: &mut schema,
        };
        let conjunction = GammaLakeConjunction { terms: &term, n_terms: 1 };
        let predicate = GammaLakePredicate {
            conjunctions: &conjunction,
            n_conjunctions: 1,
        };
        let mut out = FFI_ArrowArrayStream::empty();
        let rc = unsafe { gamma_lake_index(std::ptr::null(), &predicate, &mut out) };
        assert_eq!(rc, GAMMA_LAKE_ERR_INVALID_ARGUMENT);
        assert!(array.is_released());
        assert!(schema.release.is_none());
        let message = unsafe { CStr::from_ptr(gamma_lake_last_error()) };
        assert!(!message.to_bytes().is_empty());
    }
}
