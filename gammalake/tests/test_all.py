import os
from ctypes import CDLL, byref, c_uint32
from pathlib import Path
from shutil import which
from subprocess import run
from sys import platform

import pytest

from gammalake import __version__, get_include, get_libraries, get_library_dirs

C_CONSUMER = """
#include <stdio.h>
#include <gamma_lake/gamma_lake.h>

int main(void) {
    if (!gamma_lake_abi_header_compatible()) {
        return 1;
    }
    uint32_t major = 0, minor = 0, patch = 0;
    gamma_lake_abi_version(&major, &minor, &patch);
    printf("%u.%u.%u consumer", major, minor, patch);
    return 0;
}
"""

CPP_CONSUMER = """
#include <iostream>
#include <gamma_lake/gamma_lake.hpp>

int main() {
    gamma_lake::check_abi();
    uint32_t major = 0, minor = 0, patch = 0;
    gamma_lake_abi_version(&major, &minor, &patch);
    std::cout << major << "." << minor << "." << patch << " consumer";
    return 0;
}
"""


def _library_filename(name: str) -> str:
    return f"{name}.dll" if platform == "win32" else f"lib{name}.dylib" if platform == "darwin" else f"lib{name}.so"


def _compiler(language: str) -> str | None:
    names = {"c": ("cc", "gcc", "clang", "cl"), "c++": ("c++", "g++", "clang++", "cl")}[language]
    return next((path for path in map(which, names) if path), None)


def _build_and_run(tmp_path: Path, source: str, language: str) -> str:
    """Compiles a consumer against the installed package and returns its output."""
    if platform == "emscripten":
        pytest.skip("Pyodide wheels compile the library in")
    compiler = _compiler(language)
    if compiler is None:
        pytest.skip(f"no {language} compiler on PATH")
    (library,) = get_libraries()
    (library_dir,) = get_library_dirs()
    source_path = tmp_path / ("consumer.cpp" if language == "c++" else "consumer.c")
    source_path.write_text(source)
    executable = tmp_path / ("consumer.exe" if platform == "win32" else "consumer")
    env = dict(os.environ)
    if Path(compiler).stem.lower() == "cl":
        command = [
            compiler,
            "/nologo",
            "/EHsc",
            f"/I{get_include()}",
            str(source_path),
            f"/Fe:{executable}",
            "/link",
            f"/LIBPATH:{library_dir}",
            f"{library}.dll.lib",
        ]
    else:
        standard = ["-std=c++17"] if language == "c++" else []
        command = [
            compiler,
            *standard,
            f"-I{get_include()}",
            str(source_path),
            f"-L{library_dir}",
            f"-l{library}",
            f"-Wl,-rpath,{library_dir}",
            "-o",
            str(executable),
        ]
    run(command, check=True, cwd=tmp_path)
    if platform == "win32":
        # Windows finds DLLs on PATH, not through an rpath.
        env["PATH"] = library_dir + os.pathsep + env["PATH"]
    return run([str(executable)], check=True, capture_output=True, text=True, env=env).stdout


def test_c_library_and_headers_are_installed():
    if platform == "emscripten":
        pytest.skip("Pyodide wheels compile the library in")
    include = Path(get_include()) / "gamma_lake"
    major, minor, patch = __version__.split(".")
    assert f"#define GAMMA_LAKE_ABI_VERSION_MAJOR {major}\n" in (include / "gamma_lake.h").read_text()
    assert "class Lake" in (include / "gamma_lake.hpp").read_text()
    (name,) = get_libraries()
    library = CDLL(str(Path(get_library_dirs()[0]) / _library_filename(name)))
    version = [c_uint32(), c_uint32(), c_uint32()]
    library.gamma_lake_abi_version(*map(byref, version))
    assert [v.value for v in version] == [int(major), int(minor), int(patch)]


def test_c_consumer_builds_against_the_installed_package(tmp_path):
    assert _build_and_run(tmp_path, C_CONSUMER, "c") == f"{__version__} consumer"


def test_cpp_consumer_builds_against_the_installed_package(tmp_path):
    assert _build_and_run(tmp_path, CPP_CONSUMER, "c++") == f"{__version__} consumer"
