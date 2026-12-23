/* Includes gamma_lake.hpp in a second translation unit of the lake.cpp test, so that a
 * definition missing `inline` fails to link. */
#include <gamma_lake.hpp>

int second_translation_unit() {
    gamma_lake::check_abi();
    gamma_lake::Options options;
    options.validate = true;
    return options.to_c().get()->validate == 1 ? static_cast<int>(GAMMA_LAKE_ABI_VERSION_MINOR)
                                               : -1;
}
