#!/bin/bash
# Standalone build + run of the DASSP solver core unit test.
# Header-only, STL-only: no ABACUS/CMake/gtest dependency.
set -e
g++ -std=c++14 -O2 -I source tools/dassp_solver_test.cpp -o /tmp/dassp_solver_test
/tmp/dassp_solver_test
