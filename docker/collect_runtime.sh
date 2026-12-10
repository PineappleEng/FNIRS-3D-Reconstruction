#!/bin/bash
# Build-stage helper for docker/Dockerfile: assemble the runtime payload in
# /dist so the final image needs no compilers, headers or -dev packages.
#
#   /dist/opt/...              shipped programs + the /opt shared libraries they load
#   /dist/runtime-packages.txt Ubuntu/CUDA packages that own every other library
#                              they load (from ldd + dpkg -S, so it cannot drift)
#
# libcuda.so.1 is the NVIDIA driver library: the container runtime injects it
# from the host (--gpus), so it is expected to be missing here.
set -euo pipefail

DIST=/dist
mkdir -p "$DIST/opt/fhr/bin" "$DIST/opt/fhr/share" "$DIST/opt/openmvs/bin"

# Programs that are shipped.
cp -a /opt/fhr/bin/fhr_reconstruct /opt/fhr/bin/fhr_sanitize /opt/fhr/bin/fhr_pose_reader "$DIST/opt/fhr/bin/"
cp -a /opt/fhr/share/fhr "$DIST/opt/fhr/share/"
for tool in InterfaceCOLMAP DensifyPointCloud ReconstructMesh RefineMesh TextureMesh; do
  src=$(find -L /opt/openmvs/bin -maxdepth 2 -type f -name "$tool" | head -n1)
  [[ -n "$src" ]] || { echo "OpenMVS tool $tool not found" >&2; exit 1; }
  cp -L "$src" "$DIST/opt/openmvs/bin/$tool"
done

export LD_LIBRARY_PATH=/opt/colmap/lib:/opt/oiio/lib:/opt/opencv/lib:/opt/openmvs/lib
: >"$DIST/libs.txt"
for bin in "$DIST"/opt/fhr/bin/* "$DIST"/opt/openmvs/bin/*; do
  ldd "$bin" >>"$DIST/libs.txt"
done

missing=$(grep 'not found' "$DIST/libs.txt" | awk '{print $1}' | sort -u | grep -vx 'libcuda.so.1' || true)
[[ -z "$missing" ]] || { echo "unresolved libraries: $missing" >&2; exit 1; }

: >"$DIST/packages.raw"
awk '$2 == "=>" && $3 ~ /^\// {print $1, $3}' "$DIST/libs.txt" | sort -u | while read -r soname path; do
  if [[ "$path" == /opt/* ]]; then
    # Our own builds: copy the real file under its soname (what the loader looks up).
    mkdir -p "$DIST$(dirname "$path")"
    cp -L "$path" "$DIST$(dirname "$path")/$soname"
    continue
  fi
  real=$(readlink -f "$path")
  owner=""
  for candidate in "$path" "/usr$path" "$real" "/usr$real"; do
    owner=$(dpkg -S "$candidate" 2>/dev/null | grep -m1 ': /' | cut -d: -f1) && [[ -n "$owner" ]] && break
  done
  [[ -n "$owner" ]] || { echo "no package owns $path ($real)" >&2; exit 1; }
  echo "$owner" >>"$DIST/packages.raw"
done
sort -u "$DIST/packages.raw" >"$DIST/runtime-packages.txt"

# Debug symbols are not needed at runtime (CUDA fatbins are kept by strip).
find "$DIST/opt" -type f \( -perm -u+x -o -name '*.so*' \) -exec sh -c \
  'head -c4 "$1" | grep -q ELF && strip --strip-unneeded "$1" || true' _ {} \;

echo "runtime packages: $(wc -l <"$DIST/runtime-packages.txt")"
cat "$DIST/runtime-packages.txt"
du -sh "$DIST/opt"
