# syntax=docker/dockerfile:1
#
# fnirs_head_recon: CUDA image with COLMAP (CUDA), OpenMVS (CUDA), OpenCV and
# this project. Build:
#
#   docker build -f docker/Dockerfile -t fhr:0.1.0 \
#       --build-arg CUDA_ARCHS="75;80;86;89;90" .
#
# Run (no network, one GPU):
#   docker run --rm --gpus '"device=0"' --network none \
#       -v /data/scan:/in:ro -v /scratch/ws:/ws -v /results:/out \
#       fhr:0.1.0 --config /opt/fhr/share/fhr/configs/default.yaml \
#       --scan-id S001 --images /in --workspace /ws --output /out
#
# Pin every *_REF to a tag or commit SHA for reproducible medical builds.
# This code targets the COLMAP >= 4.0 C++ API (developed against 4.2.0.dev).
#
# The node's NVIDIA driver must support the CUDA version of the base image
# (CUDA 12.6 needs driver >= 560 or the forward-compat package).

ARG CUDA_IMAGE=nvidia/cuda:12.6.3-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG CUDA_ARCHS="75;80;86;89;90"
# TODO(pin): replace with release tags / commit SHAs validated by your team.
ARG COLMAP_REF=main
ARG OPENMVS_REF=v2.3.0
ARG VCG_REF=master
ARG OPENCV_REF=4.10.0
ARG JOBS=8

ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC

# Build dependencies (Ubuntu 24.04 package names). COLMAP 4.x uses
# OpenImageIO and Qt6; the GUI is disabled below but Qt6 Core is still
# referenced by some COLMAP versions.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git ca-certificates pkg-config \
      libboost-program-options-dev libboost-graph-dev libboost-system-dev \
      libboost-iostreams-dev libboost-serialization-dev \
      libeigen3-dev libopenimageio-dev openimageio-tools libmetis-dev \
      libgoogle-glog-dev libgflags-dev libgtest-dev libgmock-dev libsqlite3-dev \
      libglew-dev qt6-base-dev libqt6opengl6-dev libqt6openglwidgets6 \
      libcgal-dev libceres-dev libsuitesparse-dev libflann-dev libfreeimage-dev \
      libcurl4-openssl-dev libssl-dev libjpeg-dev libpng-dev libtiff-dev zlib1g-dev \
      nlohmann-json3-dev libspdlog-dev libfmt-dev libyaml-cpp-dev \
      python3 python3-numpy \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/src

# ---- OpenCV (>= 4.7 needed for objdetect ArucoDetector/CharucoDetector;
#      Ubuntu 24.04 ships 4.6) -------------------------------------------------
RUN git clone --depth 1 --branch ${OPENCV_REF} https://github.com/opencv/opencv.git && \
    cmake -S opencv -B opencv/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/opencv \
      -DBUILD_LIST=core,imgproc,imgcodecs,objdetect,calib3d,features2d,flann,dnn \
      -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
      -DWITH_CUDA=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DOPENCV_GENERATE_PKGCONFIG=OFF && \
    cmake --build opencv/build -j${JOBS} && cmake --install opencv/build && rm -rf opencv

# ---- COLMAP (CUDA) ----------------------------------------------------------------
# DOWNLOAD_ENABLED=OFF: COLMAP must never fetch vocab trees / models at runtime.
# TODO(verify): option names (CUDA_ENABLED, GUI_ENABLED, DOWNLOAD_ENABLED,
# ONNX_ENABLED) against the CMakeLists of the pinned COLMAP_REF.
RUN git clone https://github.com/colmap/colmap.git && cd colmap && git checkout ${COLMAP_REF} && cd .. && \
    cmake -S colmap -B colmap/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/colmap \
      -DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DGUI_ENABLED=OFF -DDOWNLOAD_ENABLED=OFF -DONNX_ENABLED=OFF -DTESTS_ENABLED=OFF && \
    cmake --build colmap/build -j${JOBS} && cmake --install colmap/build && rm -rf colmap

# ---- OpenMVS (CUDA) -------------------------------------------------------------
RUN git clone https://github.com/cdcseacave/VCG.git vcglib && cd vcglib && git checkout ${VCG_REF} && cd .. && \
    git clone --recurse-submodules https://github.com/cdcseacave/openMVS.git && \
    cd openMVS && git checkout ${OPENMVS_REF} && git submodule update --init --recursive && cd .. && \
    cmake -S openMVS -B openMVS/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/openmvs -DCMAKE_PREFIX_PATH=/opt/opencv \
      -DVCG_ROOT=/opt/src/vcglib -DOpenMVS_USE_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" -DOpenMVS_BUILD_VIEWER=OFF && \
    cmake --build openMVS/build -j${JOBS} && cmake --install openMVS/build && \
    rm -rf openMVS vcglib
# OpenMVS installs its tools under <prefix>/bin/OpenMVS on most versions;
# expose them at /opt/openmvs/bin (the default dense.openmvs.bin_dir).
RUN if [ -d /opt/openmvs/bin/OpenMVS ]; then ln -s /opt/openmvs/bin/OpenMVS/* /opt/openmvs/bin/; fi && \
    test -x /opt/openmvs/bin/DensifyPointCloud

# ---- fnirs_head_recon --------------------------------------------------------
COPY . /opt/src/fhr
RUN cmake -S /opt/src/fhr -B /opt/src/fhr/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/fhr -DCMAKE_PREFIX_PATH="/opt/colmap;/opt/opencv" \
      -DFHR_FETCH_MISSING_DEPS=OFF -DFHR_WARNINGS_AS_ERRORS=OFF && \
    cmake --build /opt/src/fhr/build -j${JOBS} && \
    ctest --test-dir /opt/src/fhr/build --output-on-failure && \
    cmake --install /opt/src/fhr/build && \
    cp /opt/src/fhr/scripts/read_poses.py /opt/fhr/bin/ && \
    rm -rf /opt/src

# Unprivileged runtime user; outputs are written with umask 077.
RUN useradd --create-home --uid 10001 fhr
USER fhr
ENV PATH=/opt/fhr/bin:/opt/colmap/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/colmap/lib:/opt/opencv/lib:/opt/openmvs/lib \
    OMP_NUM_THREADS=8

ENTRYPOINT ["/bin/sh", "-c", "umask 077 && exec /opt/fhr/bin/fhr_reconstruct \"$@\"", "--"]
