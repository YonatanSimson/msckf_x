# Exports OKVIS2's feature tracks. A project of its own: it builds an OKVIS2 clone (BSD), which msckf_x does not need.
#   cmake -G Ninja -S tools/okvis2_tracks -B build/okvis2_tracks -DOKVIS2_DIR=$HOME/work/okvis2
#   cmake --build build/okvis2_tracks --target okvis2_tracks
cmake_minimum_required(VERSION 3.16)
project(okvis2_tracks C CXX)

set(OKVIS2_DIR "$ENV{HOME}/work/okvis2" CACHE PATH "OKVIS2 clone with its submodules")
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)  # it can point to another project's Eigen
foreach(feature USE_NN BUILD_ROS2 HAVE_LIBREALSENSE BUILD_APPS BUILD_TESTS)
  set(${feature} OFF CACHE BOOL "OKVIS2 option" FORCE)
endforeach()
add_subdirectory(${OKVIS2_DIR} okvis2 EXCLUDE_FROM_ALL)

find_package(OpenCV REQUIRED core imgcodecs highgui)
add_executable(okvis2_tracks okvis2_tracks.cpp)
target_link_libraries(okvis2_tracks PRIVATE okvis::MultisensorProcessing ${OpenCV_LIBS})
