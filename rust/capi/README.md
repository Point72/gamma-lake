# gamma_lake_capi

C ABI for [gamma-lake](https://github.com/Point72/gamma-lake), a feature store built on Delta Lake. It builds
`libgamma_lake_capi`, a shared library that opens, creates, reads and writes lakes and exchanges data through the Arrow C
data and stream interfaces.

## Building

```bash
cargo build --release -p gamma_lake_capi --features soname
```

builds `libgamma_lake_capi.so` (`.dylib` on macOS) with the `s3` object store; the `azure` and `gcs` features add the
others. The `soname` feature gives the library its versioned soname on Linux and its install name on macOS; crates that
embed this one in a cdylib of their own leave it off, since cargo passes its link arguments to every cdylib that depends
on this crate.

## Header and linking

The C header is `include/gamma_lake.h`, and `include/gamma_lake.hpp` is a header-only C++17 wrapper. Add `include` to
the include path and link with `-lgamma_lake_capi`.

See the [C API](https://github.com/Point72/gamma-lake/wiki/C-API) page of the wiki for an example, error handling and
ownership rules.

## License

Apache-2.0
