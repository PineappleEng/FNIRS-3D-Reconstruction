#!/bin/bash
# Build the heavy dependencies into a user prefix (no sudo needed):
#   GKlib + METIS 5.2.1, COLMAP 4.2.1 (CUDA), nanoflann, VCG,
#   a private OpenCV 4.x (for OpenMVS only), OpenMVS 2.4.0 (CUDA)
#
#   PREFIX=$HOME/opt/fhr-deps CUDA_ARCHS=89 scripts/build_deps.sh
#
# CUDA_ARCHS defaults to "native" (only this machine's GPU). To run the same
# build on cluster GPUs too (scripts/k8s_run.sh reuses it), list their
# architectures, e.g. CUDA_ARCHS="86-real;89-real;90" for RTX 30xx/A5000 (8.6),
# RTX 40xx/L40S (8.9) and H100 (9.0, + PTX for newer GPUs).
#
# Then configure this project with:
#   cmake --preset release -DCMAKE_PREFIX_PATH="$PREFIX"
# and point dense.openmvs.bin_dir at "$PREFIX/bin/OpenMVS".
#
# System packages expected (Arch names; all in the official repos):
#   base-devel cmake ninja git cuda boost eigen ceres-solver google-glog gflags
#   suitesparse sqlite glew cgal openimageio flann gtest curl openssl
#   opencv-cuda (or opencv >= 4.7) yaml-cpp blas lapack libjxl
# (Ubuntu: see docker/Dockerfile.)
#
# Notes / pitfalls handled below
#  * METIS is no longer in Arch's official repos. METIS 5.2.1's shared library
#    does not link GKlib -> patched, otherwise COLMAP consumers fail to link.
#    Its CMakeLists predates CMake 4 -> CMAKE_POLICY_VERSION_MINIMUM=3.5.
#  * COLMAP: GUI/OpenGL/ONNX off (unused here), DOWNLOAD_ENABLED=OFF (no network
#    access at runtime). CUDA 13.x accepts GCC <= 16 as host compiler.
#  * OpenMVS auto-loads a vcpkg toolchain whenever VCPKG_ROOT is set -> unset.
#  * OpenMVS 2.4 is not compatible with OpenCV 5 (it redefines
#    cv::DataType<uint32_t/uint64_t>, which OpenCV 5 now maps to the new
#    CV_32U/CV_64U depths). OpenMVS is therefore built against a private,
#    CPU-only OpenCV 4.x in $PREFIX/opencv4; this project itself keeps using the
#    system OpenCV (>= 4.7, 5.x fine) for ArUco/ChArUco.
#  * Rolling-release caveat: this prefix links against system Boost/Ceres/
#    OpenImageIO/... After a major system upgrade of those, rebuild the prefix
#    (symptom: "error while loading shared libraries" or *-NOTFOUND link errors).
set -euo pipefail

PREFIX="${PREFIX:-$HOME/opt/fhr-deps}"
CUDA_ARCHS="${CUDA_ARCHS:-native}"
JOBS="${JOBS:-6}"                      # COLMAP CUDA units need ~1.5-2 GB RAM each
COLMAP_REF="${COLMAP_REF:-4.2.1}"
OPENMVS_REF="${OPENMVS_REF:-v2.4.0}"
METIS_REF="${METIS_REF:-v5.2.1}"
GKLIB_REF="${GKLIB_REF:-a4aeab508ee27ae102ce9b5fcc268615d07eb400}"
VCG_REF="${VCG_REF:-658ba36d0a5666650da6e066b4794efc5a463407}"
NANOFLANN_REF="${NANOFLANN_REF:-v1.10.0}"
OPENCV4_REF="${OPENCV4_REF:-4.14.0}"
SRC="$PREFIX/src"

mkdir -p "$SRC"
cd "$SRC"

clone() {  # clone <url> <dir> <ref>
  [[ -d "$2" ]] || git clone -q "$1" "$2"
  git -C "$2" fetch -q --tags origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
}

# ---- GKlib + METIS --------------------------------------------------------------
clone https://github.com/KarypisLab/GKlib.git GKlib "$GKLIB_REF"
cmake -S GKlib -B GKlib/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON
cmake --build GKlib/build -j"$JOBS" && cmake --install GKlib/build

clone https://github.com/KarypisLab/METIS.git METIS "$METIS_REF"
grep -q 'libGKlib.a' METIS/libmetis/CMakeLists.txt || sed -i \
  's|^add_library(metis ${METIS_LIBRARY_TYPE} ${metis_sources})|&\ntarget_link_libraries(metis PRIVATE ${GKLIB_PATH}/lib/libGKlib.a m)|' \
  METIS/libmetis/CMakeLists.txt
(cd METIS && rm -rf build && CMAKE_POLICY_VERSION_MINIMUM=3.5 make config shared=1 cc=gcc prefix="$PREFIX" gklib_path="$PREFIX" \
  && make -j"$JOBS" && make install)

# ---- COLMAP ---------------------------------------------------------------------
clone https://github.com/colmap/colmap.git colmap "$COLMAP_REF"
cmake -S colmap -B colmap/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_PREFIX_PATH="$PREFIX" -DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
  -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DONNX_ENABLED=OFF -DDOWNLOAD_ENABLED=OFF -DTESTS_ENABLED=OFF \
  -DCCACHE_ENABLED=OFF -DIPO_ENABLED=OFF -DCGAL_ENABLED=ON
cmake --build colmap/build -j"$JOBS" && cmake --install colmap/build

# ---- OpenMVS --------------------------------------------------------------------
clone https://github.com/jlblancoc/nanoflann.git nanoflann "$NANOFLANN_REF"
cmake -S nanoflann -B nanoflann/build -G Ninja -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DNANOFLANN_BUILD_EXAMPLES=OFF -DNANOFLANN_BUILD_TESTS=OFF
cmake --install nanoflann/build

clone https://github.com/cdcseacave/VCG.git vcglib "$VCG_REF"

clone https://github.com/opencv/opencv.git opencv4 "$OPENCV4_REF"
env -u VCPKG_ROOT cmake -S opencv4 -B opencv4/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX/opencv4" -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
  -DBUILD_LIST=core,imgproc,imgcodecs,calib3d,features2d,flann,photo,video,highgui \
  -DWITH_CUDA=OFF -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_QT=OFF -DWITH_GTK=OFF \
  -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_V4L=OFF -DWITH_VTK=OFF -DWITH_PROTOBUF=OFF \
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
  -DBUILD_JAVA=OFF -DBUILD_opencv_python3=OFF -DOPENCV_GENERATE_PKGCONFIG=OFF
cmake --build opencv4/build -j"$JOBS" && cmake --install opencv4/build

clone https://github.com/cdcseacave/openMVS.git openMVS "$OPENMVS_REF"
git -C openMVS submodule update -q --init --recursive
env -u VCPKG_ROOT cmake -S openMVS -B openMVS/make -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX" \
  -DOpenCV_DIR="$PREFIX/opencv4/lib/cmake/opencv4" -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON -DVCG_ROOT="$SRC/vcglib" \
  -DOpenMVS_USE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" -DOpenMVS_BUILD_VIEWER=OFF \
  -DOpenMVS_USE_PYTHON=OFF -DOpenMVS_USE_BREAKPAD=OFF -DOpenMVS_ENABLE_TESTS=OFF -DOpenMVS_ENABLE_IPO=OFF
cmake --build openMVS/make -j"$JOBS" && cmake --install openMVS/make

echo "Installed to $PREFIX"
echo "  COLMAP : $PREFIX/bin/colmap"
echo "  OpenMVS: $(ls -d "$PREFIX"/bin/OpenMVS 2>/dev/null || echo "$PREFIX/bin")"
