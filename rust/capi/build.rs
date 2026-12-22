use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let major = env::var("CARGO_PKG_VERSION_MAJOR").unwrap();
    let minor = env::var("CARGO_PKG_VERSION_MINOR").unwrap();
    // While the major version is 0, every minor version may break the ABI.
    let soname = if major == "0" {
        format!("libgamma_lake_capi.so.0.{minor}")
    } else {
        format!("libgamma_lake_capi.so.{major}")
    };
    // Cargo also passes these link arguments to every cdylib that depends on this crate, which
    // would then take this library's name, so they are behind the `soname` feature.
    if env::var_os("CARGO_FEATURE_SONAME").is_some() {
        match env::var("CARGO_CFG_TARGET_OS").as_deref() {
            Ok("macos") => println!(
                "cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libgamma_lake_capi.dylib"
            ),
            Ok("linux") => println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,{soname}"),
            _ => {}
        }
    }
    if env::var("CARGO_CFG_PANIC").as_deref() == Ok("abort") {
        println!(
            "cargo:warning=built with panic=abort: a panic in gamma_lake_capi aborts the process \
             instead of returning GAMMA_LAKE_ERR_INTERNAL"
        );
    }
    #[cfg(feature = "generate-header")]
    generate_header();
}

/// Regenerates the checked-in `include/gamma_lake.h` from the source. Only the repository's
/// own builds enable the `generate-header` feature; other builds use the checked-in header.
#[cfg(feature = "generate-header")]
fn generate_header() {
    let crate_dir = std::path::PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    let config = cbindgen::Config::from_file(crate_dir.join("cbindgen.toml"))
        .expect("failed to read cbindgen.toml");
    cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
        .expect("cbindgen failed to generate gamma_lake.h")
        .write_to_file(crate_dir.join("include").join("gamma_lake.h"));
}
