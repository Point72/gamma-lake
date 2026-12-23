// C++ wrapper over the C ABI in gamma_lake.h. Hand-written; kept next to the
// generated header.
#pragma once

#include "gamma_lake.h"

namespace gamma_lake {

/// The ABI version of the loaded library.
inline unsigned abi_version() { return gamma_lake_abi_version(); }

}  // namespace gamma_lake
