# Build, Test & CLI Guide

## Prerequisites

- **C11 compiler with OpenMP**: `gcc` (recommended, tested with GCC 13.3 on Ubuntu 24.04) or `clang` with `libomp`.
- **Python 3.10+** with `numpy>=1.24` and `scipy>=1.10`.

## Building the Native Library

### Linux / WSL2

```bash
make clean && make
```

This compiles `src/algosolve_kernels.c` into `algosolve/libalgosolve.so` with `-O3 -march=native -fopenmp -funroll-loops -fno-math-errno -shared -fPIC -Wall -Wextra`.

### macOS

```bash
# Option A: Apple Clang with Homebrew libomp (auto-detected by Makefile)
brew install libomp
make clean && make

# Option B: Homebrew GCC
make clean && make CC=gcc-14
```

This produces `algosolve/libalgosolve.dylib`.

### Windows

The recommended workflow on Windows is **WSL2 (Ubuntu)**, where `gcc`, `make`, and OpenMP work out of the box. If building natively under MinGW-w64 / MSYS2, `make` detects `MINGW*`/`MSYS*` and compiles `src/algosolve_kernels.c` to `algosolve/libalgosolve.dll` (or set `ALGOSOLVE_LIB` to the compiled shared library).

### Editable Python Install

```bash
pip install -e .
```

## Running the Test Suite

```bash
# Using system python3
make test

# Using a specific virtualenv Python
make test PYTHON=/path/to/venv/bin/python
```

The test suite (`tests/test_algosolve.py`) runs **45 end-to-end verification tests** covering GF(2), CDCL, cubic exponential sums, Clifford+T circuits, Koopman/Darboux/ODE invariants, Perspectives 1–19, `MetaLoop`, `RadialCascade`, Vantage Points, and the v9.0–v9.2 Radial Boolean & Dimensional Cascade + Droplet Fusion engines.

## CLI Reference (`algosolve_cli.py`)

```bash
python3 algosolve_cli.py --version
python3 algosolve_cli.py selftest
python3 algosolve_cli.py sat instance.cnf --hybrid
python3 algosolve_cli.py cubic poly.json
python3 algosolve_cli.py circuit gates.json --target-y 0
python3 algosolve_cli.py koopman system.json --predict-steps 1000 --adjoint
python3 algosolve_cli.py distill system.json --degree 2
python3 algosolve_cli.py ode system.json --degree 2
python3 algosolve_cli.py analyze spec.json
python3 algosolve_cli.py hypervisor --list
python3 algosolve_cli.py hypervisor instance.cnf --dimacs --radial
python3 algosolve_cli.py hypervisor instance.cnf --dimacs --meta-loop
python3 algosolve_cli.py hypervisor instance.cnf --dimacs --diagnose-unsat
python3 algosolve_cli.py hypervisor instance.cnf --dimacs --boundary-lift
```
