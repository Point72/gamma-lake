
.PHONY: requirements develop build
requirements:  ## install required dev dependencies
	rustup component add rustfmt
	rustup component add clippy
	cargo install --locked cargo-nextest
	cargo install --locked cargo-llvm-cov

develop: requirements  ## install required dev dependencies

build:  ## build release
	cargo build --workspace --release --all-features

.PHONY: lint lints fix format
lint:  ## run Clippy for linting, rustfmt for autoformat checks
	cargo clippy --workspace --all-features
	cargo fmt --all -- --check
# alias
lints: lint

fix:  ## fix code with rustfmt
	cargo fmt --all
#alias
format: fix

.PHONY: check checks
check:
	cargo check --workspace --all-features
# alias
checks: check

.PHONY: test tests test-ci tests-ci
test:  ## run the tests
	cargo llvm-cov nextest --workspace --cobertura --output-path coverage.xml
	cargo test --doc --workspace

# alias
tests: test

coverage:  ## run the tests and collect lcov coverage
	cargo llvm-cov nextest --workspace --lcov --output-path coverage
	cargo test --doc --workspace

# The C and C++ tests of gamma_lake_capi, linked against the release library that `build` makes.
# They read the lakes that `make fixtures` writes under tests/fixtures/lakes.
CAPI_LIB_DIR := $(abspath $(or $(CARGO_TARGET_DIR),target))/release
CAPI_TEST_DIR := $(abspath $(or $(CARGO_TARGET_DIR),target))/capi-tests
CAPI_FLAGS := -Icapi/include -Wall -Wextra -Wpedantic -Werror -DGAMMA_LAKE_FIXTURES='"$(CURDIR)/tests/fixtures/lakes"'
CAPI_LINK := -L$(CAPI_LIB_DIR) -lgamma_lake_capi -Wl,-rpath,$(CAPI_LIB_DIR)

.PHONY: test-capi
test-capi: build  ## run the C and C++ tests of the C ABI library
	mkdir -p $(CAPI_TEST_DIR)
# On Linux the library's soname is versioned (see capi/build.rs), but cargo writes it unversioned.
	if [ "$$(uname -s)" = Linux ]; then \
		soname=$$(objdump -p $(CAPI_LIB_DIR)/libgamma_lake_capi.so | awk '$$1 == "SONAME" {print $$2}'); \
		test -n "$$soname" && test "$$soname" != libgamma_lake_capi.so || exit 1; \
		ln -sf libgamma_lake_capi.so $(CAPI_LIB_DIR)/$$soname; \
	fi
	for test in abi read write; do \
		$(CC) -std=c11 $(CAPI_FLAGS) capi/tests/$$test.c $(CAPI_LINK) -o $(CAPI_TEST_DIR)/$$test && $(CAPI_TEST_DIR)/$$test || exit 1; \
	done
	$(CXX) -std=c++17 $(CAPI_FLAGS) capi/tests/lake.cpp capi/tests/lake_second_tu.cpp $(CAPI_LINK) -o $(CAPI_TEST_DIR)/lake
	$(CAPI_TEST_DIR)/lake

.PHONY: dist publish
dist:  ## create dist
	# Cargo verifies the crates against each other through a local registry, named `-<hash>`. It reuses a copy
	# unpacked and built earlier at the same version, as a restored CI cache holds, instead of the crates just
	# packaged, so both are removed.
	rm -rf $${CARGO_HOME:-$$HOME/.cargo}/registry/src/-*/gamma_lake*
	cargo clean --package gamma_lake --package gamma_lake_capi
	cargo publish --workspace --dry-run --allow-dirty

publish:  ## publish to cargo
	cargo publish --workspace

# Thanks to Francoise at marmelab.com for this
.DEFAULT_GOAL := help
help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-30s\033[0m %s\n", $$1, $$2}'

print-%:
	@echo '$*=$($*)'
