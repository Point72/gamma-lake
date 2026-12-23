#include <gamma_lake.h>

int main(void) {
    uint32_t major = 0, minor = 0, patch = 0;
    gamma_lake_abi_version(&major, &minor, &patch);
    if (major != GAMMA_LAKE_ABI_VERSION_MAJOR ||
        minor != GAMMA_LAKE_ABI_VERSION_MINOR ||
        patch != GAMMA_LAKE_ABI_VERSION_PATCH) {
        return 1;
    }
    return gamma_lake_abi_header_compatible() ? 0 : 1;
}