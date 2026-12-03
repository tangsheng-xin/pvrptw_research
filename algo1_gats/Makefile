# Build of the Algorithm-1 solver (algorithms/solver) and of its unit tests (utils/tests/unit_tests.cpp).
# Fallback when CMake is unavailable; run_all.py calls `make all`.
CXX      ?= clang++
STD      := -std=c++17
OPT      := -O3 -DNDEBUG
WARN     := -Wall -Wextra -Wno-unused-parameter
SOLVER   := algorithms/solver
SRC_REV  := $(shell cat $(SOLVER)/*.hpp $(SOLVER)/*.cpp | shasum -a 256 | cut -c1-16)
DEFS     := -DPV_SOURCE_REV="\"src-sha256:$(SRC_REV)\"" -DPV_BUILD_FLAGS="\"$(STD) $(OPT)\""
HDRS     := $(wildcard $(SOLVER)/*.hpp)

all: build/pvsolve build/pvtests

build/pvsolve: $(SOLVER)/main.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(STD) $(OPT) $(WARN) $(DEFS) -o $@ $(SOLVER)/main.cpp -lpthread

build/pvtests: utils/tests/unit_tests.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(STD) -O2 $(WARN) $(DEFS) -I$(SOLVER) -o $@ utils/tests/unit_tests.cpp -lpthread

test: build/pvtests
	./build/pvtests ../benchmarks/instances/cordeau2001_pvrptw/pr08.txt

clean:
	rm -rf build
.PHONY: all test clean
