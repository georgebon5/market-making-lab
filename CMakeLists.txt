cmake_minimum_required(VERSION 3.20)
project(market_making_lab CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(MML_BUILD_TESTS  "Build test suite"    ON)
option(MML_BUILD_BENCH  "Build benchmarks"    ON)
option(MML_SANITIZERS   "Enable ASan+UBSan"   OFF)

# ── Core library ──────────────────────────────────────────────────────────────
add_library(mml STATIC
    src/order_book.cpp
    src/order_flow.cpp
    src/sim_base.cpp
    src/simulator.cpp
    src/gym_env.cpp
    src/strategies/fixed_spread.cpp
    src/strategies/inventory_skew.cpp
    src/strategies/avellaneda_stoikov.cpp
    src/strategies/as_with_signals.cpp
    src/strategies/asymmetric_skew.cpp
    src/strategies/momentum.cpp
    src/strategies/adaptive_spread.cpp
)
target_include_directories(mml PUBLIC include)
target_compile_options(mml PRIVATE -Wall -Wextra -Wpedantic)

if(MML_SANITIZERS)
    target_compile_options(mml PUBLIC
        -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(mml PUBLIC -fsanitize=address,undefined)
endif()

# ── Tests ─────────────────────────────────────────────────────────────────────
if(MML_BUILD_TESTS)
    include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG        v3.5.2
    )
    FetchContent_MakeAvailable(Catch2)

    add_executable(mml_tests
        tests/test_matching.cpp
        tests/test_properties.cpp
        tests/test_simulator.cpp
        tests/test_strategies.cpp
        tests/test_adaptive_spread.cpp
        tests/test_momentum_strategy.cpp
        tests/test_asymmetric_skew.cpp
        tests/test_json_writer.cpp
        tests/test_strategy_properties.cpp
        eval/json_writer.cpp
    )
    target_include_directories(mml_tests PRIVATE eval)
    target_link_libraries(mml_tests PRIVATE mml Catch2::Catch2WithMain)

    include(CTest)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
    include(Catch)
    catch_discover_tests(mml_tests)
endif()

# ── Benchmark ─────────────────────────────────────────────────────────────────
if(MML_BUILD_BENCH)
    add_executable(mml_bench bench/bench_engine.cpp)
    target_link_libraries(mml_bench PRIVATE mml)
    target_compile_options(mml_bench PRIVATE -O3)
endif()

# ── Evaluation runner ─────────────────────────────────────────────────────────
add_executable(mml_eval
    eval/run_eval.cpp
    eval/metrics.cpp
    eval/json_writer.cpp
)
target_include_directories(mml_eval PRIVATE eval)
target_link_libraries(mml_eval PRIVATE mml)

# ── Python extension (pybind11) ───────────────────────────────────────────────
option(MML_BUILD_PYTHON "Build pybind11 Python extension" ON)
if(MML_BUILD_PYTHON)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
    # Locate pybind11 cmake dir via the active Python interpreter (works on any OS)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmake
        OUTPUT_VARIABLE _pybind11_cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _pybind11_result
    )
    if(_pybind11_result EQUAL 0 AND _pybind11_cmake_dir)
        set(pybind11_DIR "${_pybind11_cmake_dir}")
    endif()
    find_package(pybind11 CONFIG REQUIRED HINTS
        "${pybind11_DIR}"
        "$ENV{HOME}/Library/Python/3.13/lib/python/site-packages/pybind11/share/cmake/pybind11"
        "/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/pybind11/share/cmake/pybind11"
    )
    pybind11_add_module(mml_core src/mml_pybind.cpp)
    target_link_libraries(mml_core PRIVATE mml)
    # Install into python/ so scripts can import directly
    set_target_properties(mml_core PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python")
endif()
