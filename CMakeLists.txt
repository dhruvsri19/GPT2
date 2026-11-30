cmake_minimum_required(VERSION 3.18)
project(gpt2_inference_engine)

set(CMAKE_CXX_STANDARD 17)

include_directories(gpt2)

option(GPT2_USE_ACCELERATE "Use Apple Accelerate for matrix products" ${APPLE})
if(GPT2_USE_ACCELERATE)
  if(NOT APPLE)
    message(FATAL_ERROR "GPT2_USE_ACCELERATE requires macOS")
  endif()
  find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
endif()

add_executable(main src/main.cpp)

enable_testing()
add_executable(test_ops tests/test_ops.cpp)
add_test(NAME ops COMMAND test_ops)

add_library(gpt2 STATIC src/attention.cpp)
target_include_directories(gpt2 PUBLIC gpt2)
if(GPT2_USE_ACCELERATE)
  target_compile_definitions(gpt2 PUBLIC GPT2_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(gpt2 PUBLIC ${ACCELERATE_FRAMEWORK})
endif()
target_link_libraries(main PRIVATE gpt2)
target_link_libraries(test_ops PRIVATE gpt2)
add_executable(test_attention tests/test_attention.cpp)
target_link_libraries(test_attention PRIVATE gpt2)
add_test(NAME attention COMMAND test_attention)

target_sources(gpt2 PRIVATE src/transformer_block.cpp src/gpt2_model.cpp src/checkpoint.cpp)
add_executable(test_forward_pass tests/test_forward_pass.cpp)
target_link_libraries(test_forward_pass PRIVATE gpt2)
add_test(NAME forward_pass COMMAND test_forward_pass)

target_sources(gpt2 PRIVATE src/bpe_text.cpp src/tokenizer.cpp)
add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE gpt2)
add_test(NAME tokenizer COMMAND test_tokenizer)

add_executable(gpt2_generate src/generate.cpp)
target_link_libraries(gpt2_generate PRIVATE gpt2)

option(GPT2_BUILD_PYTHON "Build the optional pybind11 inference module" OFF)
if(GPT2_BUILD_PYTHON)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  set_target_properties(gpt2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
  pybind11_add_module(gpt2_cpp bindings/pybind_module.cpp)
  target_link_libraries(gpt2_cpp PRIVATE gpt2)
endif()

find_package(Python3 3.9 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  set(tiny_snapshot "${CMAKE_CURRENT_BINARY_DIR}/tiny_snapshot")
  set(tiny_assets "${CMAKE_CURRENT_BINARY_DIR}/tiny_assets")
  add_test(NAME tiny_snapshot
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/make_tiny_snapshot.py" "${tiny_snapshot}")
  set_tests_properties(tiny_snapshot PROPERTIES FIXTURES_SETUP tiny_snapshot)
  add_test(NAME convert_tiny_snapshot
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/convert_weights.py" "${tiny_snapshot}" "${tiny_assets}")
  set_tests_properties(convert_tiny_snapshot PROPERTIES
    FIXTURES_REQUIRED tiny_snapshot FIXTURES_SETUP tiny_assets)
  add_executable(test_checkpoint tests/test_checkpoint.cpp)
  target_link_libraries(test_checkpoint PRIVATE gpt2)
  add_test(NAME checkpoint COMMAND test_checkpoint "${tiny_assets}")
  set_tests_properties(checkpoint PROPERTIES FIXTURES_REQUIRED tiny_assets)
endif()
