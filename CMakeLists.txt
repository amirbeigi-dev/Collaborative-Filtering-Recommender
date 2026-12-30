cmake_minimum_required(VERSION 3.14)
project(recommender CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra)

add_executable(recommender src/main.cpp)
add_executable(test_recommender tests/test_recommender.cpp)

enable_testing()
add_test(NAME unit COMMAND test_recommender)

# The program itself: Windows line endings and a malformed row must not break it.
add_test(NAME program COMMAND sh -c
  "printf 'train dataset\\r\\n1 1 4\\r\\n\\nbad row\\n2 1 4\\ntest dataset\\n1 1\\n9 9\\n' | $<TARGET_FILE:recommender>")
set_tests_properties(program PROPERTIES PASS_REGULAR_EXPRESSION "^4.000\n4.000\n$")
