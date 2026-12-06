CC ?= gcc
PYTHON ?= python3
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LIB_EXT := dylib
  SHARED_FLAGS := -dynamiclib -fPIC
else
  LIB_EXT := so
  SHARED_FLAGS := -shared -fPIC
endif

CFLAGS ?= -O3 -march=native -fopenmp -funroll-loops -fno-math-errno $(SHARED_FLAGS) -Wall -Wextra
LIBS = -lm
TARGET = algosolve/libalgosolve.$(LIB_EXT)

.PHONY: all test clean

all: $(TARGET)

$(TARGET): src/algosolve_kernels.c
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

test: all
	$(PYTHON) tests/test_algosolve.py

clean:
	rm -f algosolve/libalgosolve.so algosolve/libalgosolve.dylib algosolve/libalgosolve.dll
