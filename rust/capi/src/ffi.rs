//! C ABI over [`Lake`]. Declared in `include/gamma_lake.h`, generated from the doc comments
//! here.

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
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
    AddOptions, Annotation, BatchStream, DeltaOptions, DeltaStore, Dnf, Error, Lake, LakeOptions,
    Op, OverlapMode, SignalType, Term,
};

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
/// A write or restore failed and the lake may hold part of it; see gamma_lake_add.
pub const GAMMA_LAKE_ERR_WRITE: i32 = 9;
/// A table changed after the write read it, and the write left the lake unchanged.
pub const GAMMA_LAKE_ERR_CONFLICT: i32 = 11;
/// The library was used before this process forked, so it cannot be used in the child.
/// Only the process that first used it can, or a new one started with exec.
pub const GAMMA_LAKE_ERR_FORKED: i32 = 12;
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
pub struct GammaLake(Lake);

/// Moves `lake` into a handle for C callers, who close it with [`gamma_lake_close`].
///
/// A cdylib that depends on this crate exports the `gamma_lake_*` functions itself, and its C
/// callers pass the handle to those. It must not be loaded into a process together with a
/// separate `libgamma_lake_capi`: both define the same symbols, which of them a call reaches
/// depends on link and load order, and a handle passed to the other copy is undefined
/// behaviour. Such a cdylib leaves the `soname` feature off, or it takes this library's name.
pub fn lake_into_handle(lake: Lake) -> *mut GammaLake {
    Box::into_raw(Box::new(GammaLake(lake)))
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
}

/// Smallest `struct_size` accepted for each options struct: the end of its last field in ABI
/// 0.2, the first released ABI. Later versions append fields after the previous `sizeof`, so
/// these never change.
const ADD_OPTIONS_MIN_SIZE: usize =
    offset_of!(GammaLakeAddOptions, reject_new_index_values) + size_of::<i32>();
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

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_last_error(message: &str) {
    let message = CString::new(message.replace('\0', "\\0")).expect("NULs were replaced");
    LAST_ERROR.with(|e| *e.borrow_mut() = message);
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
        // Lakes opened through the C ABI have no `LakeOptions::lock`.
        Error::Lock { .. } | Error::Store(_) | Error::DataFusion(_) | Error::Arrow(_) => {
            GAMMA_LAKE_ERR_ENGINE
        }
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
fn guard(body: impl FnOnce() -> Result<(), Error>) -> i32 {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => {
            set_last_error("");
            GAMMA_LAKE_OK
        }
        Ok(Err(e)) => {
            set_last_error(&message(&e));
            status(&e)
        }
        Err(payload) => {
            set_last_error(&format!(
                "internal error: {}",
                panic_message(payload.as_ref())
            ));
            GAMMA_LAKE_ERR_INTERNAL
        }
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

unsafe fn string<'a>(ptr: *const c_char, what: &str) -> Result<&'a str, Error> {
    if ptr.is_null() {
        return Err(invalid(&format!("{what} is NULL")));
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map_err(|_| invalid(&format!("{what} is not valid UTF-8")))
}

unsafe fn strings<'a>(
    ptr: *const *const c_char,
    n: usize,
    what: &str,
) -> Result<Vec<&'a str>, Error> {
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

unsafe fn slice<'a, T>(ptr: *const T, n: usize, what: &str) -> Result<&'a [T], Error> {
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
                    let array = (!t.values.is_null() && !(*t.values).is_released())
                        .then(|| FFI_ArrowArray::from_raw(t.values));
                    let schema = (!t.values_schema.is_null()
                        && (*t.values_schema).release.is_some())
                    .then(|| FFI_ArrowSchema::from_raw(t.values_schema));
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
            data.nulls().map(|n| {
                NullBuffer::new(BooleanBuffer::new(copy(n.buffer()), n.offset(), n.len()))
            }),
        )
        .child_data(
            data.child_data()
                .iter()
                .map(owned)
                .collect::<Result<_, _>>()?,
        )
        .build()
}

unsafe fn dnf(
    predicate: *const GammaLakePredicate,
    literals: Vec<Vec<Literals>>,
) -> Result<Dnf, Error> {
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

unsafe fn lake_ref<'a>(lake: *const GammaLake) -> Result<&'a Lake, Error> {
    lake.as_ref()
        .map(|l| &l.0)
        .ok_or_else(|| invalid("lake is NULL"))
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
            Some(Err(ArrowError::ExternalError(
                message.replace('\0', "\\0").into(),
            )))
        })
    }
}

impl<R: RecordBatchReader> RecordBatchReader for CatchUnwind<R> {
    fn schema(&self) -> SchemaRef {
        self.reader.schema()
    }
}

unsafe fn export(reader: impl RecordBatchReader + Send + 'static, out: *mut FFI_ArrowArrayStream) {
    std::ptr::write(
        out,
        FFI_ArrowArrayStream::new(Box::new(CatchUnwind {
            reader,
            panicked: false,
        })),
    );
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
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Opens the lake rooted at base_path: a local directory, or a file://, s3://, az://, abfss://
/// or gs:// URL when the library was built with that object store. primary_sort_key
/// may be NULL for the default ("timestamp"). On success *out receives a handle to pass to
/// gamma_lake_close.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_open(
    base_path: *const c_char,
    primary_sort_key: *const c_char,
    out: *mut *mut GammaLake,
) -> i32 {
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
pub unsafe extern "C" fn gamma_lake_open_with_options(
    base_path: *const c_char,
    options: *const GammaLakeOptions,
    out: *mut *mut GammaLake,
) -> i32 {
    guard(|| open(base_path, lake_options(options)?, out))
}

unsafe fn open(
    base_path: *const c_char,
    (options, delta): (LakeOptions, DeltaOptions),
    out: *mut *mut GammaLake,
) -> Result<(), Error> {
    if out.is_null() {
        return Err(invalid("out is NULL"));
    }
    let store = DeltaStore::new(string(base_path, "base_path")?, delta)?;
    let lake = gamma_lake::open(store, options)?;
    *out = lake_into_handle(lake);
    Ok(())
}

/// Moves the caller's stream in, leaving it released, and reads every batch.
unsafe fn take_stream(
    stream: *mut FFI_ArrowArrayStream,
) -> Option<Result<Vec<RecordBatch>, Error>> {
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
        return Err(invalid(&format!(
            "options.struct_size is {size}, expected at least {min_size}"
        )));
    }
    let mut out = std::mem::MaybeUninit::<T>::zeroed();
    std::ptr::copy_nonoverlapping(
        ptr.cast::<u8>(),
        out.as_mut_ptr().cast::<u8>(),
        size.min(std::mem::size_of::<T>()),
    );
    Ok(Some(out.assume_init()))
}

/// The lake and Delta store options `options` describe.
unsafe fn lake_options(
    options: *const GammaLakeOptions,
) -> Result<(LakeOptions, DeltaOptions), Error> {
    let mut out = LakeOptions::default();
    let mut delta = DeltaOptions::default();
    let Some(o) = read_versioned(options, OPTIONS_MIN_SIZE)? else {
        return Ok((out, delta));
    };
    for (field, ptr, what) in [
        (
            &mut out.primary_sort_key,
            o.primary_sort_key,
            "options.primary_sort_key",
        ),
        (&mut out.index_path, o.index_path, "options.index_path"),
        (
            &mut out.feature_metadata_path,
            o.feature_metadata_path,
            "options.feature_metadata_path",
        ),
        (
            &mut out.table_metadata_path,
            o.table_metadata_path,
            "options.table_metadata_path",
        ),
        (
            &mut out.transaction_log_path,
            o.transaction_log_path,
            "options.transaction_log_path",
        ),
        (
            &mut out.table_name_prefix,
            o.table_name_prefix,
            "options.table_name_prefix",
        ),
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
        out.batch_size = usize::try_from(o.batch_size)
            .map_err(|_| invalid("options.batch_size does not fit in size_t"))?;
    }
    out.validate = o.validate != 0;
    if o.memory_limit != 0 {
        out.memory_limit = Some(
            usize::try_from(o.memory_limit)
                .map_err(|_| invalid("options.memory_limit does not fit in size_t"))?,
        );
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
                return Err(invalid(&format!(
                    "storage option {key:?} appears twice (at index {i})"
                )));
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
    Ok(out)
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
unsafe fn take_schema(schema: *mut FFI_ArrowSchema) -> Option<FFI_ArrowSchema> {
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
/// Each write is recorded in the transaction log. A write that fails after committing some
/// of its tables restores each of them to the version it read and then fails as if it had
/// committed nothing, so any status other than GAMMA_LAKE_OK or GAMMA_LAKE_ERR_WRITE leaves
/// the lake unchanged. GAMMA_LAKE_ERR_WRITE means that restore was impossible, because
/// another writer committed to one of those tables since, or failed; the lake may hold part
/// of the write and gamma_lake_last_error names the tables committed. GAMMA_LAKE_ERR_CONFLICT
/// means another writer committed to a table after this write read it; the write can be run
/// again.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_add(
    lake: *const GammaLake,
    input: *mut FFI_ArrowArrayStream,
    options: *const GammaLakeAddOptions,
) -> i32 {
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
pub unsafe extern "C" fn gamma_lake_add_index_rows(
    lake: *const GammaLake,
    input: *mut FFI_ArrowArrayStream,
) -> i32 {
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
pub unsafe extern "C" fn gamma_lake_sort_keys(
    lake: *const GammaLake,
    out: *mut FFI_ArrowSchema,
) -> i32 {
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
pub unsafe extern "C" fn gamma_lake_index(
    lake: *const GammaLake,
    predicate: *const GammaLakePredicate,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, predicate, out, |l, d| l.index(d))
}

/// The feature metadata row of the highest version of each feature.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_latest_features(
    lake: *const GammaLake,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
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

/// Reads features[i] at version versions[i], for i < n, as gamma_lake_read reads the latest
/// versions. GAMMA_LAKE_ERR_MISSING_FEATURES if any pair has no feature metadata row;
/// GAMMA_LAKE_ERR_INVALID_ARGUMENT if a name appears twice.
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
        let versions = if n == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(versions, n)
        };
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
        let optional = |ptr: *const c_char, what| {
            (!ptr.is_null())
                .then(|| string(ptr, what).map(str::to_string))
                .transpose()
        };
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

/// Rewrites the index and each table of dense features or targets whose rows a scan in key
/// order does not return in key order, so that reads need not sort them, and writes the
/// addresses of the tables rewritten to *out as one column, table_addr. Each table is
/// rewritten in one commit that changes no values. Like restore, this is not atomic across
/// tables: GAMMA_LAKE_ERR_WRITE means it failed after rewriting some tables, which
/// gamma_lake_last_error names. Other writers must not run at the same time.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_sort_tables(
    lake: *const GammaLake,
    out: *mut FFI_ArrowArrayStream,
) -> i32 {
    stream_call(lake, std::ptr::null(), out, |l, _| {
        let addrs: ArrayRef = Arc::new(StringArray::from(l.sort_tables()?));
        let batch = RecordBatch::try_from_iter([("table_addr", addrs)])?;
        Ok(BatchStream::from_batches(batch.schema(), vec![batch]))
    })
}

/// The comment and tags of each (features[i], table_addrs[i]), i < n, as columns
/// feature_name, table_addr, comment (null when unset) and tags (list of strings, empty when
/// unset), one row per pair in order.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_matches_status_and_op_constants() {
        let header = include_str!("../include/gamma_lake.h");
        let constants = [
            ("GAMMA_LAKE_OK", GAMMA_LAKE_OK),
            (
                "GAMMA_LAKE_ERR_INVALID_ARGUMENT",
                GAMMA_LAKE_ERR_INVALID_ARGUMENT,
            ),
            (
                "GAMMA_LAKE_ERR_NOT_INITIALIZED",
                GAMMA_LAKE_ERR_NOT_INITIALIZED,
            ),
            (
                "GAMMA_LAKE_ERR_MISSING_FEATURES",
                GAMMA_LAKE_ERR_MISSING_FEATURES,
            ),
            ("GAMMA_LAKE_ERR_UNSUPPORTED", GAMMA_LAKE_ERR_UNSUPPORTED),
            (
                "GAMMA_LAKE_ERR_INVALID_PREDICATE",
                GAMMA_LAKE_ERR_INVALID_PREDICATE,
            ),
            ("GAMMA_LAKE_ERR_INTEGRITY", GAMMA_LAKE_ERR_INTEGRITY),
            ("GAMMA_LAKE_ERR_ENGINE", GAMMA_LAKE_ERR_ENGINE),
            (
                "GAMMA_LAKE_ERR_MISREGISTERED_TARGETS",
                GAMMA_LAKE_ERR_MISREGISTERED_TARGETS,
            ),
            ("GAMMA_LAKE_ERR_WRITE", GAMMA_LAKE_ERR_WRITE),
            ("GAMMA_LAKE_ERR_CONFLICT", GAMMA_LAKE_ERR_CONFLICT),
            ("GAMMA_LAKE_ERR_FORKED", GAMMA_LAKE_ERR_FORKED),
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
            assert!(
                header.contains(&define),
                "header is missing `{}`",
                define.trim()
            );
        }
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn options_layout_matches_the_header() {
        // The same values are asserted with _Static_assert in tests/write.c.
        assert_eq!(size_of::<GammaLakeAddOptions>(), 40);
        assert_eq!(offset_of!(GammaLakeAddOptions, reject_new_index_values), 32);
        assert_eq!(ADD_OPTIONS_MIN_SIZE, 36);
        assert_eq!(size_of::<GammaLakeOptions>(), 120);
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
        assert_eq!(
            (delta.target_file_size, got.batch_size, got.validate),
            (7, 3, true)
        );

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

        let dictionary: DictionaryArray<Int32Type> = vec![Some("a"), None, Some("b"), Some("a")]
            .into_iter()
            .collect();
        let data = dictionary.slice(1, 3).into_data();
        let copy = owned(&data).unwrap();
        assert_eq!(copy, data);
        let values = |d: &ArrayData| d.child_data()[0].buffers()[1].as_ptr();
        assert_ne!(values(&copy), values(&data));
        assert_ne!(
            copy.nulls().unwrap().buffer().as_ptr(),
            data.nulls().unwrap().buffer().as_ptr()
        );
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
        assert_eq!(
            unsafe { (stream.get_next.unwrap())(&mut stream, &mut batch) },
            0
        );
        assert!(batch.is_released());
        unsafe { (stream.release.unwrap())(&mut stream) };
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
        let conjunction = GammaLakeConjunction {
            terms: &term,
            n_terms: 1,
        };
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
