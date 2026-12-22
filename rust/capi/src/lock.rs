//! Table locks implemented by C callbacks.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::sync::Arc;

use gamma_lake::{Error, LockError, LockGuard, TableLock};

use crate::ffi::invalid;

/// A lock held around every commit to one table, as GammaLakeOptions.lock. The library
/// copies the struct and owns context from the call that reads it on, whether or not that
/// call succeeds: context_free (if not NULL) is called once no lake or error uses it. Only
/// a struct_size smaller than this struct leaves context with the caller.
///
/// acquire blocks until table target, its location, is locked, and returns NULL with a
/// guard in *guard, or an error object. release unlocks a guard that acquire returned and
/// returns NULL or an error object. A failure fails the write with GAMMA_LAKE_ERR_LOCK, or
/// GAMMA_LAKE_ERR_WRITE if it committed part of it; GammaLakeErrorInfo.lock_error holds the
/// error object then. error_message (if not NULL) describes an error object, with a string
/// valid while it lives, and error_free (if not NULL) frees it once the library is done
/// with it.
///
/// The callbacks are called from threads of the library, concurrently for different tables;
/// one acquisition is acquired and released on the same thread.
#[repr(C)]
pub struct GammaLakeLock {
    pub struct_size: usize,
    pub context: *mut c_void,
    pub acquire: Option<unsafe extern "C" fn(context: *mut c_void, target: *const c_char, guard: *mut *mut c_void) -> *mut c_void>,
    pub release: Option<unsafe extern "C" fn(context: *mut c_void, guard: *mut c_void) -> *mut c_void>,
    pub error_message: Option<unsafe extern "C" fn(context: *mut c_void, error: *mut c_void) -> *const c_char>,
    pub error_free: Option<unsafe extern "C" fn(context: *mut c_void, error: *mut c_void)>,
    pub context_free: Option<unsafe extern "C" fn(context: *mut c_void)>,
}

const LOCK_MIN_SIZE: usize = std::mem::size_of::<GammaLakeLock>();

/// The callbacks of one lock; frees its context when dropped.
struct Callbacks(GammaLakeLock);

// SAFETY: GammaLakeLock requires callbacks that may be called from any thread.
unsafe impl Send for Callbacks {}
unsafe impl Sync for Callbacks {}

impl Drop for Callbacks {
    fn drop(&mut self) {
        if let Some(free) = self.0.context_free {
            unsafe { free(self.0.context) };
        }
    }
}

/// Takes the lock `ptr` points to, if any.
pub(crate) unsafe fn take_lock(ptr: *const GammaLakeLock) -> Result<Option<Arc<dyn TableLock>>, Error> {
    if ptr.is_null() {
        return Ok(None);
    }
    let size = std::ptr::read_unaligned(ptr.cast::<usize>());
    if size < LOCK_MIN_SIZE {
        return Err(invalid(&format!("options.lock.struct_size is {size}, expected at least {LOCK_MIN_SIZE}")));
    }
    let callbacks = Arc::new(Callbacks(std::ptr::read(ptr)));
    if callbacks.0.acquire.is_none() || callbacks.0.release.is_none() {
        return Err(invalid("options.lock.acquire and options.lock.release must not be NULL"));
    }
    Ok(Some(Arc::new(CallbackLock(callbacks))))
}

struct CallbackLock(Arc<Callbacks>);

impl TableLock for CallbackLock {
    fn acquire(&self, target: &str) -> Result<Box<dyn LockGuard>, LockError> {
        let target = CString::new(target)?;
        let mut guard = std::ptr::null_mut();
        let acquire = self.0 .0.acquire.expect("checked by take_lock");
        let error = unsafe { acquire(self.0 .0.context, target.as_ptr(), &mut guard) };
        if !error.is_null() {
            return Err(Box::new(CallbackError::new(self.0.clone(), error)));
        }
        Ok(Box::new(CallbackGuard {
            callbacks: self.0.clone(),
            guard,
        }))
    }
}

struct CallbackGuard {
    callbacks: Arc<Callbacks>,
    guard: *mut c_void,
}

impl LockGuard for CallbackGuard {
    fn release(self: Box<Self>) -> Result<(), LockError> {
        let release = self.callbacks.0.release.expect("checked by take_lock");
        let error = unsafe { release(self.callbacks.0.context, self.guard) };
        if !error.is_null() {
            return Err(Box::new(CallbackError::new(self.callbacks.clone(), error)));
        }
        Ok(())
    }
}

/// An error object returned by a lock callback; frees it when dropped.
pub(crate) struct CallbackError {
    callbacks: Arc<Callbacks>,
    error: *mut c_void,
    message: String,
}

// SAFETY: GammaLakeLock requires callbacks that may be called from any thread.
unsafe impl Send for CallbackError {}
unsafe impl Sync for CallbackError {}

impl CallbackError {
    fn new(callbacks: Arc<Callbacks>, error: *mut c_void) -> Self {
        let message = match callbacks.0.error_message {
            Some(describe) => {
                let message = unsafe { describe(callbacks.0.context, error) };
                if message.is_null() {
                    "lock callback failed".into()
                } else {
                    unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
                }
            }
            None => "lock callback failed".into(),
        };
        Self { callbacks, error, message }
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.error
    }
}

impl Drop for CallbackError {
    fn drop(&mut self) {
        if let Some(free) = self.callbacks.0.error_free {
            unsafe { free(self.callbacks.0.context, self.error) };
        }
    }
}

impl fmt::Display for CallbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl fmt::Debug for CallbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CallbackError").field("message", &self.message).finish()
    }
}

impl std::error::Error for CallbackError {}
