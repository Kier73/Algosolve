ifeq ($(origin CC),default)
  CC := gcc
endif
PYTHON ?= python3
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LIB_EXT := dylib
  SHARED_FLAGS := -dynamiclib -fPIC
  # Apple Clang requires -Xpreprocessor -fopenmp + libomp; Homebrew GCC supports -fopenmp directly
  IS_APPLE_CLANG := $(shell $(CC) --version 2>/dev/null | grep -qi "Apple clang" && echo yes || echo no)
  ifeq ($(IS_APPLE_CLANG),yes)
    LIBOMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)
    OPENMP_FLAGS ?= -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
    OPENMP_LIBS ?= -L$(LIBOMP_PREFIX)/lib -lomp
  else
    OPENMP_FLAGS ?= -fopenmp
    OPENMP_LIBS ?=
  endif
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
  LIB_EXT := dll
  SHARED_FLAGS := -shared
  OPENMP_FLAGS ?= -fopenmp
  OPENMP_LIBS ?=
else
  LIB_EXT := so
  SHARED_FLAGS := -shared -fPIC
  OPENMP_FLAGS ?= -fopenmp
  OPENMP_LIBS ?=
endif

CFLAGS ?= -O3 -march=native -funroll-loops -fno-math-errno -Wall -Wextra
LIBS = -lm $(OPENMP_LIBS)
TARGET = algosolve/libalgosolve.$(LIB_EXT)
LRAT_TARGET = algosolve/libalgosolve_lrat.$(LIB_EXT)

.PHONY: all test clean

all: $(TARGET) $(LRAT_TARGET)

$(TARGET): src/algosolve_kernels.c
	$(CC) $(CFLAGS) $(OPENMP_FLAGS) $(SHARED_FLAGS) $< -o $@ $(LIBS)

$(LRAT_TARGET): src/algosolve_lrat.c
	$(CC) $(CFLAGS) $(SHARED_FLAGS) $< -o $@

test: all
	$(PYTHON) tests/test_algosolve.py

clean:
	rm -f algosolve/libalgosolve.so algosolve/libalgosolve.dylib algosolve/libalgosolve.dll algosolve/libalgosolve_lrat.so algosolve/libalgosolve_lrat.dylib algosolve/libalgosolve_lrat.dll
