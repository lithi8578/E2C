cmake_minimum_required(VERSION 3.20)
project(e2c_native VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(E2C_BUILD_TESTS "Build C++ unit tests" ON)
option(E2C_NATIVE_CPU "Optimize ggml/llama.cpp for the host CPU (-march=native)" OFF)
set(E2C_LLAMA_CPP_DIR "" CACHE PATH "Optional local path to an existing llama.cpp checkout")

# Core library (no llama.cpp dependency -> fast compile & unit tests)
add_library(e2c_core STATIC
    src/keymap.cpp
    src/parser.cpp
    src/clipboard.cpp
    src/models.cpp
    src/chewing_engine.cpp
    src/beam_decoder.cpp
    src/daemon.cpp
    src/line_editor.cpp
    src/preview.cpp
)
target_include_directories(e2c_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(e2c_core PUBLIC ${CMAKE_DL_LIBS})
target_compile_options(e2c_core PRIVATE -Wall -Wextra -Wpedantic)

# Static llama.cpp dependency
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE ${E2C_NATIVE_CPU} CACHE BOOL "" FORCE)

if(E2C_LLAMA_CPP_DIR AND EXISTS "${E2C_LLAMA_CPP_DIR}/CMakeLists.txt")
    message(STATUS "[e2c] Using local llama.cpp at ${E2C_LLAMA_CPP_DIR}")
    add_subdirectory("${E2C_LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
else()
    include(FetchContent)
    message(STATUS "[e2c] Fetching llama.cpp via FetchContent")
    FetchContent_Declare(
        llama_cpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG b13046
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(llama_cpp)
endif()

add_library(e2c_lm STATIC
    src/lm_scorer.cpp
)
target_include_directories(e2c_lm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(e2c_lm PUBLIC e2c_core llama)
target_compile_options(e2c_lm PRIVATE -Wall -Wextra -Wno-deprecated-declarations)

add_executable(e2c
    src/main.cpp
)
target_link_libraries(e2c PRIVATE e2c_core e2c_lm)
target_compile_options(e2c PRIVATE -Wall -Wextra -Wpedantic)

if(E2C_BUILD_TESTS)
    enable_testing()
    add_executable(e2c_tests
        tests/test_e2c.cpp
    )
    target_link_libraries(e2c_tests PRIVATE e2c_core)
    target_compile_options(e2c_tests PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME e2c_unit_tests COMMAND e2c_tests)
endif()
