# Release build of the PVRPTW asynchronous GA-TS solver (fallback when CMake is unavailable).
CXX      ?= clang++
STD      := -std=c++17
OPT      := -O3 -DNDEBUG
WARN     := -Wall -Wextra -Wno-unused-parameter
SRC_REV  := $(shell cat src/*.hpp src/*.cpp | shasum -a 256 | cut -c1-16)
DEFS     := -DPV_SOURCE_REV="\"src-sha256:$(SRC_REV)\"" -DPV_BUILD_FLAGS="\"$(STD) $(OPT)\""
HDRS     := $(wildcard src/*.hpp)

all: build/pvsolve build/pvtests

build/pvsolve: src/main.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(STD) $(OPT) $(WARN) $(DEFS) -o $@ src/main.cpp -lpthread

build/pvtests: src/tests.cpp $(HDRS)
	@mkdir -p build
	$(CXX) $(STD) -O2 $(WARN) $(DEFS) -o $@ src/tests.cpp -lpthread

test: build/pvtests
	./build/pvtests ../data/instances/cordeau2001_pvrptw/pr08.txt

clean:
	rm -rf build
.PHONY: all test clean
