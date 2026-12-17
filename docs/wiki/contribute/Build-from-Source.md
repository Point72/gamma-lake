`gamma-lake` is written in Python and Rust. While prebuilt wheels are provided for end users, it is also straightforward to build `gamma-lake` from either the Python [source distribution](https://packaging.python.org/en/latest/specifications/source-distribution-format/) or the GitHub repository.

- [Make commands](#make-commands)
- [Prerequisites](#prerequisites)
- [Clone](#clone)
- [Install Python dependencies](#install-python-dependencies)
- [Build](#build)
- [Lint and Autoformat](#lint-and-autoformat)
- [Testing](#testing)

## Make commands

As a convenience, `gamma-lake` uses a `Makefile` for commonly used commands. Running `make` with no arguments prints every command; the main ones are

```bash
> make

build                          build the project
clean                          clean the repository
develop                        setup project for development
fix                            run project autoformatters
install                        install python library
lint                           run project linters
test                           run all tests
test-compat                    compare reads and written files with the pure-Python engine of COMPAT_REF
```

## Prerequisites

Building `gamma-lake` needs Python 3.11 or later and a Rust toolchain; see [Install Rust](#install-rust).

## Clone

Clone the repo with:

```bash
git clone https://github.com/Point72/gamma-lake.git
cd gamma-lake
```

## Install Rust

Follow the instructions for [installing Rust](https://rustup.rs) for your system. The Rust core needs Rust 1.95 or later.

## Install Python dependencies

Python build and develop dependencies are specified in the `pyproject.toml`, but you can manually install them:

```bash
make requirements
```

Note that these dependencies would otherwise be installed normally as part of [PEP517](https://peps.python.org/pep-0517/) / [PEP518](https://peps.python.org/pep-0518/).

## Build

Build the python project in the usual manner:

```bash
make build
```

## Lint and Autoformat

`gamma-lake` has linting and auto formatting.

| Language | Linter      | Autoformatter | Description    |
| :------- | :---------- | :------------ | :------------- |
| Python   | `ruff`      | `ruff`        | Style, imports |
| Rust     | `clippy`    | `rustfmt`     | Style          |
| Markdown | `mdformat`  | `mdformat`    | Style          |
| Markdown | `codespell` |               | Spelling       |

Run all linters or formatters together:

```bash
make lint
make fix
```

The corresponding language-specific targets are `lint-py`, `lint-rs`, `lint-docs`,
`fix-py`, `fix-rs` and `fix-docs`.

## Testing

`gamma-lake` has Python tests, run with `pytest`, and Rust tests, run with `cargo nextest`. First, install the
development dependencies with

```bash
make develop
```

**Python**

```bash
make test-py
```

**Rust**

```bash
make test-rs
```

runs the tests of the `gamma_lake` and `gamma_lake_capi` crates in `rust/`, and the C and C++ tests of the C library
(`make -C rust test-capi`, which needs a C11 and a C++17 compiler).

The parity tests in `rust/tests/read_parity.rs` read Delta lakes written by the pure-Python engine of v0.2.0 and compare
against its results. `make test-rs` first runs `make fixtures`, which extracts that engine with `git archive` and
generates the lakes under `rust/tests/fixtures`; they are not committed, and the parity tests fail without them.

`make test` runs the Python and Rust tests.
