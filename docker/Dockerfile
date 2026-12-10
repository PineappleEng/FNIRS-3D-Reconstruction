# syntax=docker/dockerfile:1
#
# fnirs_head_recon: CUDA image with COLMAP (CUDA), OpenMVS (CUDA), OpenCV and
# this project. Build:
#
#   docker build -f docker/Dockerfile -t fhr:0.1.0 \
#       --build-arg CUDA_ARCHS="89" --build-arg JOBS=4 .
#
# CUDA_ARCHS: compute capability of the target GPU(s); one value builds much
# faster. 75 = RTX 20xx/T4, 86 = RTX 30xx/A5000, 89 = RTX 40xx/L40S,
# 90 = H100, 120 = RTX 50xx. JOBS: parallel compile jobs; COLMAP's CUDA units
# need ~2 GB RAM each (Docker Desktop on Windows: see the WSL memory limit).
#
# Run (no network, one GPU):
#   docker run --rm --gpus '"device=0"' --network none \
#       -v /data/scan:/in:ro -v /scratch/ws:/ws -v /results:/out \
#       fhr:0.1.0 --config /opt/fhr/share/fhr/configs/default.yaml \
#       --scan-id S001 --images /in --workspace /ws --output /out
#
# The *_REF defaults are the versions this project was verified with
# (same as scripts/build_deps.sh).
#
# The host's NVIDIA driver must support the CUDA version of the base image
# (CUDA 12.8 needs driver >= 570; also required for RTX 50xx / sm_120).

ARG CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG CUDA_ARCHS="75-real;86-real;89-real;120"
ARG COLMAP_REF=4.2.1
ARG OPENMVS_REF=v2.4.0
ARG VCG_REF=658ba36d0a5666650da6e066b4794efc5a463407
ARG NANOFLANN_REF=v1.10.0
ARG OPENCV_REF=4.14.0
ARG OIIO_REF=v2.5.19.1
ARG CGAL_REF=v6.0.3
ARG JOBS=4

ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC

# Build dependencies (Ubuntu 24.04 package names). COLMAP 4.x uses
# OpenImageIO and Qt6; the GUI is disabled below but Qt6 Core is still
# referenced by some COLMAP versions. Ubuntu's OpenImageIO is NOT used: it
# links Ubuntu's OpenCV 4.6, which would be loaded next to the OpenCV 4.14
# built below (duplicate symbols); OpenImageIO is built without OpenCV instead.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build git ca-certificates pkg-config \
      libboost-program-options-dev libboost-graph-dev libboost-system-dev \
      libboost-iostreams-dev libboost-serialization-dev libboost-filesystem-dev libboost-thread-dev \
      libeigen3-dev libopenexr-dev libimath-dev robin-map-dev libdeflate-dev libmetis-dev \
      libgoogle-glog-dev libgflags-dev libgtest-dev libgmock-dev libsqlite3-dev \
      libglew-dev qt6-base-dev libqt6opengl6-dev libqt6openglwidgets6 \
      libcgal-dev libceres-dev libsuitesparse-dev libflann-dev libfreeimage-dev libopenblas-dev liblapack-dev \
      libcurl4-openssl-dev libssl-dev libjpeg-dev libpng-dev libtiff-dev libjxl-dev zlib1g-dev \
      nlohmann-json3-dev libspdlog-dev libfmt-dev libyaml-cpp-dev \
      python3 python3-numpy \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/src

# ---- OpenCV (>= 4.7 for objdetect ArucoDetector/CharucoDetector, >= 4.11 for
#      OpenMVS 2.4 (IMWRITE_JPEGXL_QUALITY); Ubuntu 24.04 ships 4.6) -------------------------------------------------
RUN git clone --depth 1 --branch ${OPENCV_REF} https://github.com/opencv/opencv.git && \
    cmake -S opencv -B opencv/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/opencv \
      -DBUILD_LIST=core,imgproc,imgcodecs,objdetect,calib3d,features2d,flann,dnn,photo,video,highgui \
      -DWITH_QT=OFF -DWITH_GTK=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_V4L=OFF -DWITH_VTK=OFF \
      -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
      -DWITH_CUDA=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DOPENCV_GENERATE_PKGCONFIG=OFF && \
    cmake --build opencv/build -j${JOBS} && cmake --install opencv/build && rm -rf opencv

# ---- OpenImageIO (for COLMAP; no OpenCV, no tools/Python) ------------------
RUN git clone --depth 1 --branch ${OIIO_REF} https://github.com/AcademySoftwareFoundation/OpenImageIO.git oiio && \
    cmake -S oiio -B oiio/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/oiio \
      -DUSE_PYTHON=OFF -DOIIO_BUILD_TESTS=OFF -DOIIO_BUILD_TOOLS=OFF -DBUILD_TESTING=OFF \
      -DBUILD_DOCS=OFF -DINSTALL_DOCS=OFF -DUSE_QT=OFF \
      -DENABLE_OpenCV=OFF -DENABLE_FFmpeg=OFF -DENABLE_Libheif=OFF -DENABLE_LibRaw=OFF \
      -DENABLE_OpenVDB=OFF -DENABLE_Ptex=OFF -DENABLE_DCMTK=OFF -DENABLE_GIF=OFF \
      -DENABLE_OpenColorIO=OFF -DENABLE_Freetype=OFF -DENABLE_OpenJPEG=OFF -DENABLE_WebP=OFF \
      -DENABLE_JXL=OFF -DENABLE_Nuke=OFF && \
    cmake --build oiio/build -j${JOBS} && cmake --install oiio/build && rm -rf oiio

# ---- COLMAP (CUDA) ----------------------------------------------------------------
# DOWNLOAD_ENABLED=OFF: COLMAP must never fetch vocab trees / models at runtime.
# COLMAP 4.2 fetches PoseLib and faiss sources at BUILD time (FetchContent);
# the resulting binaries make no network calls.
RUN git clone https://github.com/colmap/colmap.git && cd colmap && git checkout ${COLMAP_REF} && cd .. && \
    cmake -S colmap -B colmap/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/colmap -DCMAKE_PREFIX_PATH=/opt/oiio \
      -DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DDOWNLOAD_ENABLED=OFF -DONNX_ENABLED=OFF -DTESTS_ENABLED=OFF \
      -DCCACHE_ENABLED=OFF -DIPO_ENABLED=OFF -DCGAL_ENABLED=ON && \
    cmake --build colmap/build -j${JOBS} && cmake --install colmap/build && rm -rf colmap

# ---- CGAL 6 (header-only; OpenMVS 2.4 needs >= 6.0 for AABB_traits_3.h).
#      Ubuntu 24.04 has 5.6, which COLMAP keeps using. ---------------------------
RUN git clone --depth 1 --branch ${CGAL_REF} https://github.com/CGAL/cgal.git && \
    cmake -S cgal -B cgal/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/cgal && \
    cmake --install cgal/build && rm -rf cgal

# ---- OpenMVS (CUDA) -------------------------------------------------------------
RUN git clone https://github.com/jlblancoc/nanoflann.git && cd nanoflann && git checkout ${NANOFLANN_REF} && cd .. && \
    cmake -S nanoflann -B nanoflann/build -G Ninja -DCMAKE_INSTALL_PREFIX=/opt/openmvs \
      -DNANOFLANN_BUILD_EXAMPLES=OFF -DNANOFLANN_BUILD_TESTS=OFF && cmake --install nanoflann/build && \
    git clone https://github.com/cdcseacave/VCG.git vcglib && cd vcglib && git checkout ${VCG_REF} && cd .. && \
    git clone --recurse-submodules https://github.com/cdcseacave/openMVS.git && \
    cd openMVS && git checkout ${OPENMVS_REF} && git submodule update --init --recursive && cd .. && \
    cmake -S openMVS -B openMVS/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/openmvs -DCMAKE_PREFIX_PATH="/opt/cgal;/opt/openmvs;/opt/opencv" \
      -DCGAL_DIR=/opt/cgal/lib/cmake/CGAL -DOpenCV_DIR=/opt/opencv/lib/cmake/opencv4 \
      -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
      -DVCG_ROOT=/opt/src/vcglib -DOpenMVS_USE_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" -DOpenMVS_BUILD_VIEWER=OFF \
      -DOpenMVS_USE_PYTHON=OFF -DOpenMVS_USE_BREAKPAD=OFF -DOpenMVS_ENABLE_TESTS=OFF -DOpenMVS_ENABLE_IPO=OFF && \
    cmake --build openMVS/build -j${JOBS} && cmake --install openMVS/build && \
    rm -rf openMVS vcglib nanoflann
# OpenMVS installs its tools under <prefix>/bin/OpenMVS on most versions;
# expose them at /opt/openmvs/bin (the default dense.openmvs.bin_dir).
RUN if [ -d /opt/openmvs/bin/OpenMVS ]; then ln -s /opt/openmvs/bin/OpenMVS/* /opt/openmvs/bin/; fi && \
    test -x /opt/openmvs/bin/DensifyPointCloud

# ---- fnirs_head_recon --------------------------------------------------------
COPY . /opt/src/fhr
RUN cmake -S /opt/src/fhr -B /opt/src/fhr/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/fhr -DCMAKE_PREFIX_PATH="/opt/colmap;/opt/oiio;/opt/opencv" \
      -DFHR_FETCH_MISSING_DEPS=OFF -DFHR_WARNINGS_AS_ERRORS=OFF && \
    cmake --build /opt/src/fhr/build -j${JOBS} && \
    ctest --test-dir /opt/src/fhr/build --output-on-failure && \
    cmake --install /opt/src/fhr/build && \
    cp /opt/src/fhr/scripts/read_poses.py /opt/fhr/bin/ && \
    rm -rf /opt/src

WORKDIR /
# Unprivileged runtime user; outputs are written with umask 077.
# /ws and /out exist and belong to it, so named Docker volumes mounted there
# are writable (Docker copies the mount point's ownership into a new volume).
RUN useradd --create-home --uid 10001 fhr && mkdir -p /ws /out && chown fhr:fhr /ws /out
USER fhr
ENV PATH=/opt/fhr/bin:/opt/colmap/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/colmap/lib:/opt/oiio/lib:/opt/opencv/lib:/opt/openmvs/lib \
    OMP_NUM_THREADS=8

ENTRYPOINT ["/bin/sh", "-c", "umask 077 && exec /opt/fhr/bin/fhr_reconstruct \"$@\"", "--"]
