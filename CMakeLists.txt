cmake_minimum_required(VERSION 3.14)
project(recommender CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(recommender src/main.cpp)
add_executable(test_recommender tests/test_recommender.cpp)

enable_testing()
add_test(NAME unit COMMAND test_recommender)
