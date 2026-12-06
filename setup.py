"""Setuptools build script that compiles src/algosolve_kernels.c into
algosolve/libalgosolve.{so,dylib,dll} automatically on `pip install .` / `-e .`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT = Path(__file__).resolve().parent
KERNEL_SRC = "src/algosolve_kernels.c"


def _shared_lib_filename() -> str:
    if sys.platform == "win32":
        return "libalgosolve.dll"
    if sys.platform == "darwin":
        return "libalgosolve.dylib"
    return "libalgosolve.so"


class BuildNativeKernels(build_ext):
    """Compile src/algosolve_kernels.c as a standalone ctypes-loadable shared library."""

    def get_ext_filename(self, ext_name: str) -> str:
        if ext_name == "algosolve._libalgosolve":
            return os.path.join("algosolve", _shared_lib_filename())
        return super().get_ext_filename(ext_name)

    def build_extension(self, ext: Extension) -> None:
        if ext.name != "algosolve._libalgosolve":
            super().build_extension(ext)
            return

        src_path = ROOT / KERNEL_SRC
        lib_name = _shared_lib_filename()
        build_out = (Path(self.build_lib) / "algosolve" / lib_name).resolve()
        build_out.parent.mkdir(parents=True, exist_ok=True)
        temp_dir = Path(self.build_temp).resolve()
        temp_dir.mkdir(parents=True, exist_ok=True)

        self._compile_shared_lib(src_path, build_out, temp_dir)

        # Also place a copy directly inside algosolve/ for editable / in-place runs
        pkg_target = (ROOT / "algosolve" / lib_name).resolve()
        if pkg_target != build_out:
            shutil.copy2(build_out, pkg_target)

    def _compile_shared_lib(self, src_path: Path, out_path: Path, temp_dir: Path) -> None:
        ctype = self.compiler.compiler_type

        if ctype == "msvc":
            self.compiler.initialize()
            # Try /openmp:llvm first (OpenMP 3.1+ reductions), then /openmp, then no OpenMP
            omp_trials = [["/openmp:llvm"], ["/openmp"], []]
            last_err: Exception | None = None
            for omp_flags in omp_trials:
                try:
                    objs = self.compiler.compile(
                        [str(src_path)],
                        output_dir=str(temp_dir),
                        extra_postargs=["/O2", "/std:c11", *omp_flags],
                    )
                    self.compiler.link_shared_object(
                        objs,
                        str(out_path),
                        extra_postargs=[f"/IMPLIB:{temp_dir / 'libalgosolve.lib'}"],
                    )
                    return
                except Exception as exc:
                    last_err = exc
            raise RuntimeError(f"MSVC compilation of {src_path} failed: {last_err}")

        # Unix / MinGW / macOS (GCC or Clang)
        cc = os.environ.get("CC") or (self.compiler.compiler[0] if self.compiler.compiler else "gcc")
        base_flags = ["-O3", "-funroll-loops", "-fno-math-errno"]
        if os.environ.get("ALGOSOLVE_MARCH_NATIVE") == "1":
            base_flags.append("-march=native")

        if sys.platform == "darwin":
            shared_flags = ["-dynamiclib", "-fPIC"]
            omp_trials = self._macos_omp_trials(cc)
        elif sys.platform == "win32":
            shared_flags = ["-shared"]
            omp_trials = [(["-fopenmp"], []), ([], [])]
        else:
            shared_flags = ["-shared", "-fPIC"]
            omp_trials = [(["-fopenmp"], []), ([], [])]

        last_err = None
        for omp_cflags, omp_libs in omp_trials:
            cmd = [
                cc,
                *base_flags,
                *omp_cflags,
                *shared_flags,
                str(src_path),
                "-o",
                str(out_path),
                "-lm",
                *omp_libs,
            ]
            try:
                self.compiler.spawn(cmd)
                return
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"C compilation of {src_path} failed: {last_err}")

    @staticmethod
    def _macos_omp_trials(cc: str) -> list[tuple[list[str], list[str]]]:
        trials: list[tuple[list[str], list[str]]] = []
        prefix = None
        try:
            res = subprocess.run(
                ["brew", "--prefix", "libomp"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and res.stdout.strip():
                prefix = res.stdout.strip()
        except OSError:
            pass
        if prefix is None:
            for cand in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
                if Path(cand).exists():
                    prefix = cand
                    break
        if prefix:
            trials.append(
                (
                    ["-Xpreprocessor", "-fopenmp", f"-I{prefix}/include"],
                    [f"-L{prefix}/lib", "-lomp"],
                )
            )
        trials.append((["-fopenmp"], []))
        trials.append(([], []))
        return trials


setup(
    ext_modules=[
        Extension(
            name="algosolve._libalgosolve",
            sources=[KERNEL_SRC],
        )
    ],
    cmdclass={"build_ext": BuildNativeKernels},
)
