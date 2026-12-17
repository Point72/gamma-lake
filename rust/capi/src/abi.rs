//! Version negotiation for the gamma_lake C ABI.
//!
//! While [`ABI_MIN_COMPATIBLE_MINOR`] is still zero the floor comparison in
//! [`abi_compatible`] is trivially true, which clippy denies. The comparison
//! stops being trivial the moment the floor is raised, and the constant exists
//! precisely so that it can be, so the lint is allowed here rather than the
//! check being written around.
#![allow(clippy::absurd_extreme_comparisons)]

/// Version of the C ABI: the crate version, which gamma_lake_abi_version reports.
pub const ABI_VERSION_MAJOR: u32 = 0;
pub const ABI_VERSION_MINOR: u32 = 2;
pub const ABI_VERSION_PATCH: u32 = 0;

/// Oldest consumer minor version this library still accepts.
///
/// Raise this to the current [`ABI_VERSION_MINOR`] in the same commit that
/// changes the layout of any record handed across the C ABI, including records
/// owned by another package that this library passes through by pointer.
///
/// A version ceiling on its own cannot express that a record changed shape: an
/// older consumer asks whether it is compatible and is told yes, then reads the
/// new record through its old declaration. The floor is what turns that answer
/// into a no.
///
/// It is also the only lever that reaches a consumer which has not been
/// recompiled. The `gamma_lake_abi_header_compatible()` wrapper in the
/// public header is `static inline`, so its body is compiled into the consumer;
/// tightening that wrapper only protects consumers who rebuild, which are
/// exactly the ones that did not need protecting. An old consumer keeps calling
/// the `gamma_lake_abi_compatible` it was compiled against, so the answer
/// this library gives it is the only thing that can change.
///
/// Unlike the three constants above, this is not managed by bump-my-version. It
/// moves only on a deliberate layout break.
pub const ABI_MIN_COMPATIBLE_MINOR: u32 = 0;

/// The library must always accept the version its own header advertises, or the
/// header's inline compatibility check would reject the very build it ships
/// with.
const _: () = assert!(ABI_MIN_COMPATIBLE_MINOR <= ABI_VERSION_MINOR);

pub const fn abi_compatible(consumer_major: u32, consumer_minor: u32) -> bool {
    consumer_major == ABI_VERSION_MAJOR
        && consumer_minor >= ABI_MIN_COMPATIBLE_MINOR
        && consumer_minor <= ABI_VERSION_MINOR
}

pub fn assert_abi_compatible(consumer_major: u32, consumer_minor: u32) {
    assert!(
        abi_compatible(consumer_major, consumer_minor),
        "gamma_lake ABI incompatible: consumer built against {consumer_major}.{consumer_minor}, \
         library exports {ABI_VERSION_MAJOR}.{ABI_VERSION_MINOR}.{ABI_VERSION_PATCH} \
         and accepts consumer minor versions from {ABI_MIN_COMPATIBLE_MINOR} upwards"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn current_and_older_minor_versions_are_compatible() {
        assert!(abi_compatible(ABI_VERSION_MAJOR, ABI_VERSION_MINOR));
        assert!(abi_compatible(ABI_VERSION_MAJOR, ABI_MIN_COMPATIBLE_MINOR));
    }

    #[test]
    fn future_minor_and_other_major_versions_are_incompatible() {
        assert!(!abi_compatible(ABI_VERSION_MAJOR, ABI_VERSION_MINOR + 1));
        assert!(!abi_compatible(ABI_VERSION_MAJOR + 1, ABI_VERSION_MINOR));
    }

    #[test]
    fn consumers_older_than_the_floor_are_rejected() {
        if ABI_MIN_COMPATIBLE_MINOR == 0 {
            return;
        }
        assert!(!abi_compatible(
            ABI_VERSION_MAJOR,
            ABI_MIN_COMPATIBLE_MINOR - 1
        ));
    }
}
