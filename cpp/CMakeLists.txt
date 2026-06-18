cmake_minimum_required(VERSION 3.16)
project(FrameExtractor CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

include_directories(include ${OpenCV_INCLUDE_DIRS})

add_executable(frame_extractor
    src/main.cpp
    src/frame_extractor.cpp
)
target_link_libraries(frame_extractor ${OpenCV_LIBS})