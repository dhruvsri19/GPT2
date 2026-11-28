cmake_minimum_required(VERSION 3.10)
project(gpt2_inference_engine)

set(CMAKE_CXX_STANDARD 17)

include_directories(gpt2)

add_executable(main src/main.cpp)

enable_testing()
add_executable(test_ops tests/test_ops.cpp)
add_test(NAME ops COMMAND test_ops)
