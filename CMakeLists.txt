cmake_minimum_required(VERSION 3.16)

project(opencv_1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV 4 REQUIRED)

add_executable(opencv_1 src/opencv_1.cpp)

target_include_directories(opencv_1 PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(opencv_1 PRIVATE ${OpenCV_LIBS})
