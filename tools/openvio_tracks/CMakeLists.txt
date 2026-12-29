# Exports OpenVIO's feature tracks. A project of its own: it links a built OpenVIO clone, which msckf_x does not need.
#   cmake -S tools/openvio_tracks -B build/openvio_tracks -DOPENVIO_DIR=$HOME/work/openvio
#   cmake --build build/openvio_tracks
cmake_minimum_required(VERSION 3.16)
project(openvio_tracks CXX)

set(OPENVIO_DIR "$ENV{HOME}/work/openvio" CACHE PATH "OpenVIO clone, built in its build/ folder")
set(CERES_DIR ${OPENVIO_DIR}/thirdparty/ceres-solver)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)

add_executable(openvio_tracks openvio_tracks.cpp)
# The flags of OpenVIO's own build: Eigen's memory layout depends on them.
target_compile_options(openvio_tracks PRIVATE -O3 -DNDEBUG -march=x86-64-v3 -ffp-contract=off -std=gnu++17)
target_compile_definitions(openvio_tracks PRIVATE EIGEN_NO_CPUID)
target_include_directories(openvio_tracks PRIVATE ${OPENVIO_DIR}/src)
target_include_directories(openvio_tracks SYSTEM PRIVATE ${OPENVIO_DIR}/thirdparty/spdlog/include
  ${CERES_DIR}/include ${OPENVIO_DIR}/build/thirdparty/ceres-solver/config ${OpenCV_INCLUDE_DIRS})
target_link_libraries(openvio_tracks PRIVATE ${OPENVIO_DIR}/build/libvio.a
  ${OPENVIO_DIR}/build/thirdparty/ceres-solver/lib/libceres.a Eigen3::Eigen ${OpenCV_LIBS} png glog gflags lapack blas)
