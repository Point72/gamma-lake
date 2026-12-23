//! C ABI for gamma-lake: `libgamma_lake_capi`.
//!
//! Strings returned by the library are NUL-terminated and freed with
//! `gamma_lake_string_free`.

#![allow(clippy::missing_safety_doc)]

use std::ffi::{c_char, CString};

// The library the C ABI will wrap; nothing is exported from it yet.
use gamma_lake as _;

/// The ABI version of this header and library. A caller built against a
/// different version must not use the library.
pub const GAMMA_LAKE_ABI_VERSION: u32 = 1;

/// The ABI version this library was built with.
#[no_mangle]
pub extern "C" fn gamma_lake_abi_version() -> u32 {
    GAMMA_LAKE_ABI_VERSION
}

/// Frees a string returned by this library. Null is ignored.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_string_free(string: *mut c_char) {
    if !string.is_null() {
        drop(CString::from_raw(string));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version() {
        assert_eq!(gamma_lake_abi_version(), GAMMA_LAKE_ABI_VERSION);
    }

    #[test]
    fn string_free_round_trip_and_null() {
        let string = CString::new("test").unwrap().into_raw();
        unsafe {
            gamma_lake_string_free(string);
            gamma_lake_string_free(std::ptr::null_mut());
        }
    }
}
