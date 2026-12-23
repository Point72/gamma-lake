__version__ = "0.2.0"

import os as _os
from pathlib import Path as _Path

_PREFIX = _Path(__file__).resolve().parent
if _os.name == "nt" and (_PREFIX / "lib").is_dir():
    _DLL_DIRECTORY = _os.add_dll_directory(str(_PREFIX / "lib"))

from gammalake.abstract import *
from gammalake.gamma_feature_lake import *


def get_prefix() -> str:
    """The installed package directory, usable as a CMake prefix for libgamma_lake_capi."""
    return str(_PREFIX)


def get_include() -> str:
    """The directory holding ``gamma_lake/gamma_lake.h``."""
    return str(_PREFIX / "include")


def get_library_dirs() -> list[str]:
    """Directories holding the bundled libgamma_lake_capi shared library."""
    return [str(_PREFIX / "lib")]


def get_libraries() -> list[str]:
    """Link names for libgamma_lake_capi, for ``-l`` or ``target_link_libraries``."""
    return ["gamma_lake_capi"]
