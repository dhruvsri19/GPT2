cmake_minimum_required(VERSION 3.18)
project(gpt2_inference_engine)

set(CMAKE_CXX_STANDARD 17)

include_directories(gpt2)

add_executable(main src/main.cpp)

enable_testing()
add_executable(test_ops tests/test_ops.cpp)
add_test(NAME ops COMMAND test_ops)

add_library(gpt2 STATIC src/attention.cpp)
target_include_directories(gpt2 PUBLIC gpt2)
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
