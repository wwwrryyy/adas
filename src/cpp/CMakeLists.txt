cmake_minimum_required(VERSION 3.15)
project(adas_core LANGUAGES CXX)

if(POLICY CMP0094)
    cmake_policy(SET CMP0094 NEW)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ADAS_BUILD_CPP_TESTS "Build STL C++ unit tests" ON)

find_package(Threads REQUIRED)

if(ADAS_BUILD_CPP_TESTS)
    enable_testing()
    add_executable(test_cpp_core
        "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/cpp/test_cpp_core.cpp"
    )
    target_include_directories(test_cpp_core PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_cpp_core PRIVATE Threads::Threads)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(test_cpp_core PRIVATE -Wall -Wextra -Werror)
    endif()
    add_test(NAME test_cpp_core COMMAND test_cpp_core)
endif()

set(Python3_FIND_FRAMEWORK LAST)
set(Python3_FIND_VIRTUALENV FIRST)
set(Python3_FIND_STRATEGY LOCATION)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)

set(PYBIND11_FINDPYTHON ON)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    RESULT_VARIABLE PYBIND11_QUERY_RESULT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(PYBIND11_QUERY_RESULT EQUAL 0 AND EXISTS "${PYBIND11_CMAKE_DIR}")
    list(PREPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
endif()
find_package(pybind11 CONFIG REQUIRED)

find_package(OpenCV REQUIRED)

pybind11_add_module(adas_core
    "${CMAKE_CURRENT_SOURCE_DIR}/pybind_bridge.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/video_ingestor.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/anomaly_calculus.cpp"
)

target_include_directories(adas_core PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(adas_core PRIVATE
    Threads::Threads
    ${OpenCV_LIBS}
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(adas_core PRIVATE $<$<CONFIG:Release>:-O3> -Wall -Wextra)
endif()

set_target_properties(adas_core PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../python"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../python"
)
