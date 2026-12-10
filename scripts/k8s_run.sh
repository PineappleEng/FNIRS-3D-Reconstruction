#!/bin/bash
# Run one scan on a Kubernetes GPU cluster with a pod-only account (no Jobs,
# PVCs, Secrets or registries needed) and bring the results back:
#
#   scripts/k8s_run.sh <sanitized_images_dir> <local_output_dir> <config.yaml> [key=value ...]
#
#   1. refuses image folders that are not anonymised (run fhr_sanitize first:
#      it strips EXIF/GPS and renames to img_0001.jpg ...);
#   2. creates a pod on $NODE (Arch Linux image + the NVIDIA runtime), installs
#      the runtime libraries, uploads this machine's build ($PREFIX + binaries;
#      the build must come from an Arch Linux machine, see scripts/build_deps.sh);
#   3. uploads the images, runs fhr_reconstruct (paths are overridden, so the
#      config may contain local paths), streams the log to <out>/cluster_run.log;
#   4. downloads <output> and the workspace logs to <local_output_dir>;
#   5. ALWAYS deletes the pod (trap), so patient images never outlive the run.
#
# Environment:
#   NODE     REQUIRED: node to pin to (kubernetes.io/hostname). Its NVIDIA driver
#            must support the CUDA version of this build, and the build must
#            include its GPU architecture (CUDA_ARCHS in scripts/build_deps.sh).
#   GPUS     GPUs to request  (default 1; COLMAP uses all GPUs in the pod.
#            GPUs are time-shared: a 2nd GPU may be the same physical card)
#   CPUS / MEM_GB            (default 16 / 64; sized for configs/cluster_l40s.yaml)
#   PROFILE  optional hardware profile layered UNDER <config.yaml> (later file
#            wins), e.g. PROFILE=configs/cluster_l40s.yaml for a 48 GB GPU.
#            Extra key=value arguments override both.
#   PREFIX   dependency prefix built by scripts/build_deps.sh (default ~/opt/fhr-deps)
#   BUILD    build dir with apps/fhr_reconstruct (default build/release)
#   KEEP_POD=1               keep the pod after the run (debugging only!)
#   MAX_HOURS                hard pod lifetime (default 6)
#
# Exit code: the pipeline's (0 ok, 2 QA failed - results still downloaded, 1 error).
#
# Privacy: the cluster namespace is shared; users with pods/exec in it can
# usually read other users' pods. Upload only sanitised images, check that your
# ethics approval / data agreement covers processing there, and keep KEEP_POD=0.
set -euo pipefail

usage() { sed -n '2,6p' "$0" >&2; exit 64; }
[[ $# -ge 3 ]] || usage
IMAGES="$(realpath "$1")"; OUT="$(realpath -m "$2")"; CONFIG="$(realpath "$3")"; shift 3
EXTRA_SETS=("$@")

REPO="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${PROFILE-}"
[[ -n "${NODE-}" ]] || { echo "k8s_run: set NODE=<node hostname> (see: kubectl get nodes)" >&2; exit 64; }
GPUS="${GPUS:-1}"; CPUS="${CPUS:-16}"; MEM_GB="${MEM_GB:-64}"; MAX_HOURS="${MAX_HOURS:-6}"
PREFIX="$(realpath "${PREFIX:-$HOME/opt/fhr-deps}")"
BUILD="$(realpath "${BUILD:-$REPO/build/release}")"
POD="fhr-$(head -c4 /dev/urandom | od -An -tx1 | tr -d ' \n')"   # no identifiers in pod names

die() { echo "k8s_run: $*" >&2; exit 1; }

# ---- 1. preflight (local, before anything is uploaded) ------------------------
[[ -d "$IMAGES" ]] || die "images folder not found"
[[ -f "$CONFIG" ]] || die "config not found"
local_cfgs=(--config "$CONFIG"); remote_cfgs=(--config /root/config.yaml)
if [[ -n "$PROFILE" ]]; then
  PROFILE="$(realpath "$PROFILE")"; [[ -f "$PROFILE" ]] || die "profile not found: $PROFILE"
  local_cfgs=(--config "$PROFILE" "${local_cfgs[@]}"); remote_cfgs=(--config /root/profile.yaml "${remote_cfgs[@]}")
fi
[[ -x "$BUILD/apps/fhr_reconstruct" ]] || die "build $BUILD/apps/fhr_reconstruct first"
[[ -d "$PREFIX/lib" ]] || die "dependency prefix $PREFIX missing (scripts/build_deps.sh)"
command -v kubectl >/dev/null || die "kubectl not found"
bad=$(find "$IMAGES" -mindepth 1 -maxdepth 1 ! -regex '.*/img_[0-9][0-9][0-9][0-9]\.\(jpg\|jpeg\|png\)' | head -1)
[[ -z "$bad" ]] || die "images folder is not sanitised (unexpected entry found). Run:
  $BUILD/apps/fhr_sanitize <photos> <upload_dir> <local_name_map.json>"
n=$(find "$IMAGES" -maxdepth 1 -name 'img_*' | wc -l)
[[ "$n" -gt 0 ]] || die "no images"
for f in "$IMAGES"/img_*.jp*g; do   # sanitiser output must carry no EXIF (APP1) segment
  [[ -e "$f" ]] || break
  if head -c 65536 "$f" | grep -qa 'Exif'; then die "$(basename "$f") still has EXIF metadata; run fhr_sanitize"; fi
done
# Overrides shared by the local check and the remote run (only paths differ).
# GPU selection: the default gpu.device_index "-1" = every GPU in the pod.
common=(--set dense.openmvs.bin_dir="$PREFIX/bin")
for s in "${EXTRA_SETS[@]}"; do common+=(--set "$s"); done
check=(--set paths.images="$IMAGES" --set paths.workspace="$OUT/.config_check" --set paths.output="$OUT/.config_check"
       "${common[@]}")
cfg_err=$("$BUILD/apps/fhr_reconstruct" "${local_cfgs[@]}" "${check[@]}" --print-config 2>&1 >/dev/null) \
  || die "config rejected locally (fix before uploading anything): $cfg_err"
# Run the ingest stage locally too (counts, decoding, duplicates, image sizes):
# its errors otherwise only show up after the upload. Uses a throw-away
# workspace; no GPU needed.
ING="$(mktemp -d)"
ing_err=$("$BUILD/apps/fhr_reconstruct" "${local_cfgs[@]}" "${common[@]}" --set paths.images="$IMAGES" \
  --set paths.workspace="$ING/ws" --set paths.output="$ING/out" --until ingest 2>&1 >/dev/null) \
  || { rm -rf "$ING"; die "ingest check failed locally (nothing uploaded): $(printf '%s' "$ing_err" | grep -m1 -i error)"; }
rm -rf "$ING"
mkdir -p "$OUT"; [[ -z "$(ls -A "$OUT")" ]] || die "local output folder is not empty"
kubectl auth can-i create pods >/dev/null || die "kubectl cannot create pods (login expired?)"

TMP="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP"
  if [[ "${KEEP_POD:-0}" == 1 ]]; then
    echo "k8s_run: KEEP_POD=1 -> pod $POD left running; delete with: kubectl delete pod $POD" >&2
  else
    kubectl delete pod "$POD" --wait=false >/dev/null 2>&1 && echo "k8s_run: pod $POD deleted" >&2 || true
  fi
}
trap cleanup EXIT

# ---- 2. pod + runtime ---------------------------------------------------------
echo "k8s_run: creating pod $POD on $NODE ($GPUS GPU, $CPUS CPU, ${MEM_GB}G; profile: $(if [[ -n "$PROFILE" ]]; then basename "$PROFILE"; else echo none; fi))"
kubectl create -f - >/dev/null <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: $POD
  labels: {app: fhr}
spec:
  restartPolicy: Never
  activeDeadlineSeconds: $((MAX_HOURS * 3600))
  nodeSelector: {kubernetes.io/hostname: $NODE}
  containers:
    - name: fhr
      image: archlinux:latest
      command: ["sh", "-c", "sleep infinity"]
      resources:
        limits:   {memory: ${MEM_GB}G, cpu: $CPUS, nvidia.com/gpu: $GPUS}
        requests: {memory: ${MEM_GB}G, cpu: $CPUS, nvidia.com/gpu: $GPUS}
EOF
for _ in $(seq 120); do   # account cannot "watch" -> poll
  phase=$(kubectl get pod "$POD" -o jsonpath='{.status.phase}' 2>/dev/null || true)
  [[ "$phase" == Running ]] && break
  [[ "$phase" == Failed ]] && die "pod failed to start: $(kubectl describe pod "$POD" | tail -5)"
  sleep 5
done
[[ "$phase" == Running ]] || die "pod not running after 10 min (no free GPU on $NODE?): $(kubectl get events \
  --field-selector involvedObject.name="$POD" -o jsonpath='{.items[-1:].message}')"
kx() { kubectl exec "$POD" -- "$@"; }

# Verified transfers: one archive per transfer + SHA-256 on both ends, retried.
# (Plain `kubectl cp` of large trees can stop half-way without an error.)
put_tar() {  # put_tar <local_tar> <remote_tar>
  local want got
  want=$(sha256sum "$1" | cut -d' ' -f1)
  for try in 1 2 3 4 5 6; do
    kubectl cp "$1" "$POD:$2" >/dev/null 2>&1 || true
    got=$(kx sha256sum "$2" 2>/dev/null | cut -d' ' -f1 || true)
    [[ "$got" == "$want" ]] && return 0
    echo "k8s_run: upload checksum mismatch (try $try), retrying" >&2
  done
  die "upload of $(basename "$1") failed 6 times"
}
get_dir() {  # get_dir <remote_parent> <name> <local_dest>
  # Large `kubectl exec` streams often arrive corrupted (seen: 50-80 % of
  # 50 MB transfers). Compress, split into 16 MB chunks, verify and retry each
  # chunk on its own, then verify the reassembled archive.
  local want n i try got cw
  want=$(kx sh -c "cd '$1' && rm -rf '/tmp/dl_$2' && mkdir -p '/tmp/dl_$2' && tar czf '/tmp/dl_$2/all.tgz' '$2' \
    && sha256sum '/tmp/dl_$2/all.tgz' && cd '/tmp/dl_$2' && split -b 16M -d -a 4 all.tgz part_ && rm all.tgz" \
    | cut -d' ' -f1) || return 1
  n=$(kx sh -c "ls /tmp/dl_$2 | wc -l") || return 1
  mkdir -p "$TMP/dl_$2"
  for ((i = 0; i < n; i++)); do
    local part; part=$(printf 'part_%04d' "$i")
    cw=$(kx sha256sum "/tmp/dl_$2/$part" | cut -d' ' -f1) || return 1
    for try in 1 2 3 4 5 6 7 8; do
      kubectl exec "$POD" -- cat "/tmp/dl_$2/$part" >"$TMP/dl_$2/$part" 2>/dev/null || true
      got=$(sha256sum "$TMP/dl_$2/$part" | cut -d' ' -f1)
      [[ "$got" == "$cw" ]] && break
      [[ "$try" == 8 ]] && { echo "k8s_run: chunk $part of $2 failed 8 times" >&2; return 1; }
    done
  done
  cat "$TMP/dl_$2"/part_* >"$TMP/$2.tgz"
  got=$(sha256sum "$TMP/$2.tgz" | cut -d' ' -f1)
  [[ "$got" == "$want" ]] || { echo "k8s_run: reassembled $2 archive checksum mismatch" >&2; return 1; }
  mkdir -p "$3" && tar xzf "$TMP/$2.tgz" -C "$3" && rm -rf "$TMP/$2.tgz" "$TMP/dl_$2"
  kx rm -rf "/tmp/dl_$2" || true
}

echo "k8s_run: installing runtime libraries in the pod (~5 GB download, CUDA)"
# Library set = Arch packages owning everything fhr_reconstruct/colmap/OpenMVS
# load. The NVIDIA container runtime injects driver files, hence the
# assume-installed / overwrite flags.
PKGS="aom blas boost-libs cblas ceres-solver cuda cudnn gflags glew google-glog lapack libavif libjpeg-turbo libjxl
libpng libtiff libwebp onetbb opencv-cuda openexr openimageio openjpeg2 suitesparse sqlite yaml-cpp"
kx sh -c "pacman -Syu --noconfirm --needed --overwrite /usr/lib/libGLX_indirect.so.0 \
  --assume-installed opencl-nvidia=999 --assume-installed nvidia-utils=999 $(echo $PKGS) >/tmp/pacman.log 2>&1 \
  || { tail -20 /tmp/pacman.log; exit 1; }; rm -rf /var/cache/pacman/pkg/*" || die "package install failed"

echo "k8s_run: uploading build"
tar czf "$TMP/bundle.tgz" -C / "${PREFIX#/}/bin" "${PREFIX#/}/lib" "${PREFIX#/}/opencv4/lib" \
  -C "$BUILD/apps" fhr_reconstruct fhr_pose_reader
put_tar "$TMP/bundle.tgz" /root/bundle.tgz
kx sh -c 'cd / && tar xzf /root/bundle.tgz && mkdir -p /opt/fhr /data /work && mv /fhr_reconstruct /fhr_pose_reader /opt/fhr/ && rm /root/bundle.tgz'
missing=$(kx sh -c "ldd /opt/fhr/fhr_reconstruct $PREFIX/bin/colmap $PREFIX/bin/OpenMVS/* 2>/dev/null | grep 'not found' | sort -u" || true)
[[ -z "$missing" ]] || die "libraries missing in pod (Arch package versions moved on? rebuild locally after pacman -Syu):
$missing"
kx /opt/fhr/fhr_reconstruct --check-gpu >/dev/null || die "GPU check failed in pod"
# GPUs are time-sliced: show what the card is already doing (other pods' load
# is not otherwise visible and can make GPU stages several times slower).
gpu_state=$(kx nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true)
echo "k8s_run: GPU before start: ${gpu_state:-unknown} (util %, memory used/total)"

# ---- 3. data + run ------------------------------------------------------------
echo "k8s_run: uploading $n images"
tar cf "$TMP/images.tar" -C "$IMAGES" .
put_tar "$TMP/images.tar" /data/images.tar
kx sh -c 'mkdir -p /data/images && tar xf /data/images.tar -C /data/images && rm /data/images.tar'
rm -f "$TMP/images.tar"
kubectl cp "$CONFIG" "$POD:/root/config.yaml"
[[ -z "$PROFILE" ]] || kubectl cp "$PROFILE" "$POD:/root/profile.yaml"
sets=(--set paths.images=/data/images --set paths.workspace=/work/ws --set paths.output=/work/out "${common[@]}")
{ printf '#!/bin/bash\n'; printf '%q ' /opt/fhr/fhr_reconstruct "${remote_cfgs[@]}" "${sets[@]}"
  printf '> /work/run.log 2>&1\necho $? > /work/rc\n'; } >"$TMP/run.sh"
kubectl cp "$TMP/run.sh" "$POD:/root/run.sh"

# Detached inside the pod: a dropped kubectl connection must not kill a long run.
echo "k8s_run: running pipeline (log: $OUT/cluster_run.log)"
kx sh -c 'nohup bash /root/run.sh >/dev/null 2>&1 &'
: >"$OUT/cluster_run.log"
shown=0
fails=0   # consecutive failed status queries (API hiccups / token refresh are normal on long runs)
while :; do
  sleep 20
  st=$(kubectl get pod "$POD" -o jsonpath='{.status.phase}' 2>&1) || st="ERR:$st"
  case "$st" in
    Running) fails=0 ;;
    Failed | Succeeded) die "pod stopped while running (phase: $st; MAX_HOURS deadline or OOM-kill?)" ;;
    *NotFound*) die "pod disappeared while running (deleted externally?)" ;;
    *)
      fails=$((fails + 1))
      echo "k8s_run: pod status query failed ($fails/15): ${st:0:120}" >&2
      [[ "$fails" -lt 15 ]] || die "pod status unknown for ~5 min; last answer: ${st:0:200}"
      continue ;;
  esac
  if new=$(kx tail -n +$((shown + 1)) /work/run.log 2>/dev/null); then
    if [[ -n "$new" ]]; then
      printf '%s\n' "$new" | tee -a "$OUT/cluster_run.log"
      shown=$(wc -l <"$OUT/cluster_run.log")
    fi
  fi
  rc=$(kx cat /work/rc 2>/dev/null || true)
  [[ -n "$rc" ]] && break
done
new=$(kx tail -n +$((shown + 1)) /work/run.log 2>/dev/null || true)
[[ -n "$new" ]] && printf '%s\n' "$new" | tee -a "$OUT/cluster_run.log"

# ---- 4. results ---------------------------------------------------------------
echo "k8s_run: downloading results"
dl_ok=1
if kx test -d /work/out; then
  get_dir /work out "$TMP/dl" && mv "$TMP/dl/out" "$OUT/output" || dl_ok=0
else
  echo "k8s_run: pipeline produced no output folder" >&2
fi
get_dir /work/ws logs "$OUT" || echo "k8s_run: could not download workspace logs" >&2
[[ -f "$OUT/output/qa_report.txt" ]] && cat "$OUT/output/qa_report.txt"
if [[ "$dl_ok" == 0 ]]; then
  if [[ "${KEEP_POD:-0}" != 1 ]]; then
    echo "k8s_run: results download FAILED; re-run with KEEP_POD=1 to retrieve them manually" >&2
  fi
  exit 1
fi
echo "k8s_run: pipeline exit code $rc; results in $OUT (download verified by SHA-256)"
exit "$rc"
