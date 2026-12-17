//! C ABI for [gamma-lake](https://github.com/Point72/gamma-lake): `libgamma_lake_capi`, declared
//! in `include/gamma_lake.h`.
//!
//! Rust libraries that build their own C API on top of this one can hand a [`gamma_lake::Lake`]
//! to C callers with [`lake_into_handle`].

#![allow(clippy::missing_safety_doc)]

pub mod abi;
pub mod ffi;

pub use abi::{
    abi_compatible, assert_abi_compatible, ABI_MIN_COMPATIBLE_MINOR, ABI_VERSION_MAJOR,
    ABI_VERSION_MINOR, ABI_VERSION_PATCH,
};
pub use ffi::{lake_into_handle, GammaLake};

/// Writes the major, minor and patch version of the ABI this library implements through each
/// non-NULL pointer.
#[no_mangle]
pub unsafe extern "C" fn gamma_lake_abi_version(major: *mut u32, minor: *mut u32, patch: *mut u32) {
    if !major.is_null() {
        unsafe { *major = ABI_VERSION_MAJOR };
    }
    if !minor.is_null() {
        unsafe { *minor = ABI_VERSION_MINOR };
    }
    if !patch.is_null() {
        unsafe { *patch = ABI_VERSION_PATCH };
    }
}

/// Nonzero when this library serves consumers built against ABI consumer_major.consumer_minor.
/// Call it through gamma_lake_abi_header_compatible.
#[no_mangle]
pub extern "C" fn gamma_lake_abi_compatible(consumer_major: u32, consumer_minor: u32) -> i32 {
    abi_compatible(consumer_major, consumer_minor) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exported_version_matches_the_crate() {
        let mut major = 0;
        let mut minor = 0;
        let mut patch = 0;
        unsafe { gamma_lake_abi_version(&mut major, &mut minor, &mut patch) };
        assert_eq!(
            format!("{major}.{minor}.{patch}"),
            env!("CARGO_PKG_VERSION")
        );
        unsafe {
            gamma_lake_abi_version(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
        }
    }
}
