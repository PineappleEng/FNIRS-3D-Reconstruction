# syntax=docker/dockerfile:1
#
# fnirs_head_recon: CUDA image with COLMAP (CUDA), OpenMVS (CUDA), OpenCV and
# this project. Two stages: "build" compiles everything and runs the unit
# tests; the final stage is a small CUDA *runtime* image that only contains
# the programs, the shared libraries they load and third-party licences.
#
#   docker build -f docker/Dockerfile -t fhr:0.1.0 --build-arg JOBS=4 .
#
# CUDA_ARCHS: GPU generations to compile for (default: RTX 20xx/T4 = 75,
# RTX 30xx/A5000 = 86, RTX 40xx/L40S = 89, RTX 50xx = 120 + PTX for newer).
# One value (e.g. --build-arg CUDA_ARCHS=89) builds much faster for a single
# machine. JOBS: parallel compile jobs; COLMAP's CUDA units need ~2 GB RAM each
# (Docker Desktop on Windows: see the WSL memory limit).
#
# Run (no network, GPU):
#   docker run --rm --gpus all --network none \
#       -v /data/scan:/in:ro -v fhr_ws:/ws -v /results:/out \
#       fhr:0.1.0 --config /opt/fhr/share/fhr/configs/local_8gb.yaml \
#       --scan-id S001 --images /in --workspace /ws --output /out
#
# The *_REF defaults are the versions this project was verified with.
# The host's NVIDIA driver must support CUDA 12.8 (driver >= 570).
# Third-party licences: /usr/share/doc/fhr-third-party/ (SOURCES.txt lists the
# exact source revisions; OpenMVS is AGPL-3.0, VCG and parts of CGAL are GPL).

ARG CUDA_BUILD_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:12.8.1-base-ubuntu24.04

# =============================================================================
FROM ${CUDA_BUILD_IMAGE} AS build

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

# Build dependencies (Ubuntu 24.04 package names). Ubuntu's OpenImageIO is NOT
# used: it links Ubuntu's OpenCV 4.6, which would be loaded next to the OpenCV
# 4.14 built below (duplicate symbols); OpenImageIO is built without OpenCV.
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
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/src
# Licence files of everything compiled from source are kept in /licenses.
RUN mkdir -p /licenses && printf '%s\n' \
      "Third-party components compiled into this image (source revisions):" \
      "OpenCV        https://github.com/opencv/opencv                          ${OPENCV_REF}" \
      "OpenImageIO   https://github.com/AcademySoftwareFoundation/OpenImageIO  ${OIIO_REF}" \
      "COLMAP        https://github.com/colmap/colmap                          ${COLMAP_REF} (incl. PoseLib, faiss)" \
      "CGAL          https://github.com/CGAL/cgal                              ${CGAL_REF}" \
      "nanoflann     https://github.com/jlblancoc/nanoflann                    ${NANOFLANN_REF}" \
      "VCG           https://github.com/cdcseacave/VCG                         ${VCG_REF}" \
      "OpenMVS       https://github.com/cdcseacave/openMVS                     ${OPENMVS_REF}" \
      "Ubuntu packages: see /usr/share/doc/<package>/copyright" \
      > /licenses/SOURCES.txt

# ---- OpenCV (>= 4.7 for objdetect ArucoDetector/CharucoDetector, >= 4.11 for
#      OpenMVS 2.4 (IMWRITE_JPEGXL_QUALITY); Ubuntu 24.04 ships 4.6) ----------
RUN git clone --depth 1 --branch ${OPENCV_REF} https://github.com/opencv/opencv.git && \
    cmake -S opencv -B opencv/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/opencv \
      -DBUILD_LIST=core,imgproc,imgcodecs,objdetect,calib3d,features2d,flann,dnn,photo,video,highgui \
      -DWITH_QT=OFF -DWITH_GTK=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_V4L=OFF -DWITH_VTK=OFF \
      -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
      -DWITH_CUDA=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DOPENCV_GENERATE_PKGCONFIG=OFF && \
    cmake --build opencv/build -j${JOBS} && cmake --install opencv/build && \
    mkdir -p /licenses/opencv && cp opencv/LICENSE /licenses/opencv/ && \
    rm -rf opencv

# ---- OpenImageIO (for COLMAP; no OpenCV, no tools/Python) ------------------
RUN git clone --depth 1 --branch ${OIIO_REF} https://github.com/AcademySoftwareFoundation/OpenImageIO.git oiio && \
    cmake -S oiio -B oiio/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/oiio \
      -DUSE_PYTHON=OFF -DOIIO_BUILD_TESTS=OFF -DOIIO_BUILD_TOOLS=OFF -DBUILD_TESTING=OFF \
      -DBUILD_DOCS=OFF -DINSTALL_DOCS=OFF -DUSE_QT=OFF \
      -DENABLE_OpenCV=OFF -DENABLE_FFmpeg=OFF -DENABLE_Libheif=OFF -DENABLE_LibRaw=OFF \
      -DENABLE_OpenVDB=OFF -DENABLE_Ptex=OFF -DENABLE_DCMTK=OFF -DENABLE_GIF=OFF \
      -DENABLE_OpenColorIO=OFF -DENABLE_Freetype=OFF -DENABLE_OpenJPEG=OFF -DENABLE_WebP=OFF \
      -DENABLE_JXL=OFF -DENABLE_Nuke=OFF && \
    cmake --build oiio/build -j${JOBS} && cmake --install oiio/build && \
    mkdir -p /licenses/openimageio && cp oiio/LICENSE.md oiio/THIRD-PARTY.md /licenses/openimageio/ && \
    rm -rf oiio

# ---- COLMAP (CUDA) ----------------------------------------------------------
# DOWNLOAD_ENABLED=OFF: COLMAP must never fetch vocab trees / models at runtime.
# COLMAP 4.2 fetches PoseLib and faiss sources at BUILD time (FetchContent);
# the resulting binaries make no network calls.
RUN git clone https://github.com/colmap/colmap.git && cd colmap && git checkout ${COLMAP_REF} && cd .. && \
    cmake -S colmap -B colmap/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/colmap -DCMAKE_PREFIX_PATH=/opt/oiio \
      -DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DGUI_ENABLED=OFF -DOPENGL_ENABLED=OFF -DDOWNLOAD_ENABLED=OFF -DONNX_ENABLED=OFF -DTESTS_ENABLED=OFF \
      -DCCACHE_ENABLED=OFF -DIPO_ENABLED=OFF -DCGAL_ENABLED=ON && \
    cmake --build colmap/build -j${JOBS} && cmake --install colmap/build && \
    mkdir -p /licenses/colmap /licenses/poselib /licenses/faiss && \
    cp colmap/COPYING.txt /licenses/colmap/ && \
    cp colmap/build/_deps/poselib-src/LICENSE /licenses/poselib/ && \
    cp colmap/build/_deps/faiss-src/LICENSE /licenses/faiss/ && \
    rm -rf colmap

# ---- CGAL 6 (header-only; OpenMVS 2.4 needs >= 6.0 for AABB_traits_3.h).
#      Ubuntu 24.04 has 5.6, which COLMAP keeps using. ------------------------
RUN git clone --depth 1 --branch ${CGAL_REF} https://github.com/CGAL/cgal.git && \
    cmake -S cgal -B cgal/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/cgal && \
    cmake --install cgal/build && \
    mkdir -p /licenses/cgal && cp cgal/LICENSE.md cgal/Installation/LICENSE* /licenses/cgal/ && \
    rm -rf cgal

# ---- OpenMVS (CUDA) ---------------------------------------------------------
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
    mkdir -p /licenses/openmvs /licenses/vcg /licenses/nanoflann && \
    cp openMVS/LICENSE /licenses/openmvs/ && cp vcglib/LICENSE.txt /licenses/vcg/ && \
    cp nanoflann/COPYING /licenses/nanoflann/ && \
    rm -rf openMVS vcglib nanoflann

# ---- fnirs_head_recon: build, run the unit tests, assemble the runtime -------
COPY . /opt/src/fhr
RUN cmake -S /opt/src/fhr -B /opt/src/fhr/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/fhr -DCMAKE_PREFIX_PATH="/opt/colmap;/opt/oiio;/opt/opencv" \
      -DFHR_FETCH_MISSING_DEPS=OFF -DFHR_WARNINGS_AS_ERRORS=OFF && \
    cmake --build /opt/src/fhr/build -j${JOBS} && \
    ctest --test-dir /opt/src/fhr/build --output-on-failure && \
    cmake --install /opt/src/fhr/build && \
    bash /opt/src/fhr/docker/collect_runtime.sh && \
    rm -rf /opt/src

# =============================================================================
FROM ${CUDA_RUNTIME_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC

# Exactly the Ubuntu/CUDA packages whose libraries the shipped programs load
# (computed in the build stage by docker/collect_runtime.sh).
COPY --from=build /dist/runtime-packages.txt /tmp/runtime-packages.txt
RUN apt-get update && \
    xargs -a /tmp/runtime-packages.txt apt-get install -y --no-install-recommends && \
    rm -rf /var/lib/apt/lists/* /tmp/runtime-packages.txt

COPY --from=build /dist/opt/ /opt/
COPY --from=build /licenses/ /usr/share/doc/fhr-third-party/
COPY LICENSE /usr/share/doc/fhr/LICENSE

ENV PATH=/opt/fhr/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/colmap/lib:/opt/oiio/lib:/opt/opencv/lib:/opt/openmvs/lib \
    OMP_NUM_THREADS=8

# Fail the build if any shipped program cannot resolve a library (except the
# NVIDIA driver library, which --gpus injects from the host at run time).
RUN ! (for b in /opt/fhr/bin/* /opt/openmvs/bin/*; do ldd "$b"; done | grep 'not found' | grep -v 'libcuda.so.1') && \
    /opt/fhr/bin/fhr_reconstruct --version >/dev/null

# Unprivileged runtime user; outputs are written with umask 077.
# /ws and /out exist and belong to it, so named Docker volumes mounted there
# are writable (Docker copies the mount point's ownership into a new volume).
RUN useradd --create-home --uid 10001 fhr && mkdir -p /ws /out && chown fhr:fhr /ws /out
USER fhr
WORKDIR /home/fhr

ENTRYPOINT ["/bin/sh", "-c", "umask 077 && exec /opt/fhr/bin/fhr_reconstruct \"$@\"", "--"]
