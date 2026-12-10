# FNIRS-3D-Reconstruction — Stage 1: metric head surface + camera poses

`fhr_reconstruct` turns 20–200 photographs of a patient's head into:

1. a cleaned, as-watertight-as-possible **surface mesh in millimetres** (PLY + OBJ, optionally textured),
2. a **dense point cloud**,
3. **per-image intrinsics and extrinsics** (COLMAP text/binary + a self-describing JSON), for both the
   original and the **undistorted (pinhole)** images,
4. the **undistorted images**, with identifying metadata stripped,

plus a QA report (reprojection error, point counts, mesh statistics, scale uncertainty, pass/fail flags).
A downstream module (out of scope) consumes the mesh, images and poses to locate 3D landmarks.

SfM/MVS are **not** reimplemented: COLMAP (library) does features, matching, SfM, undistortion, PatchMatch and
Poisson meshing. OpenMVS (command-line tools) is an alternative dense/mesh backend and provides texturing.
OpenCV does ArUco/ChArUco detection. This project adds orchestration, metric scale, checkpointing, export, QA
and privacy handling around them.

---

## Key design decisions and assumptions

| Decision | Rationale |
|---|---|
| **Backend-independent core** (`fhr_core`: Eigen + nlohmann_json + spdlog only) holds config, checkpoints, geometry, scale estimation, pose export, PLY/COLMAP-text I/O, mesh stats and QA. | The parts that need the most care are unit-tested without COLMAP or CUDA. The COLMAP text format is documented and stable, so it is the hand-off between the core and the backends. |
| **Every stage sits behind an interface** (`include/fhr/interfaces/`): `IFeatureExtractor`, `IMatcher`, `ISfMSolver`, `IUndistorter`, `IDenseReconstructor`, `IMesher`, `ITexturer`, `IScaleEstimator`, `IMarkerDetector`, `IMaskProvider`, `IExporter`. | Backends can be swapped (`dense.backend: colmap|openmvs`). The pipeline test runs every stage with fake backends. |
| **Scale is applied right after SfM**: one `Sim(3)` is applied to the sparse model, before undistortion and MVS. | Undistorted cameras, depth maps, the dense cloud, the mesh and all poses are then produced in millimetres, so they are consistent by construction rather than by rescaling four different artefacts. Re-running `scale` invalidates every later stage. |
| **Scale from rigid targets**: every ArUco marker or ChArUco board is a known 3D layout in mm. Its points are triangulated, then a RANSAC Umeyama fit gives one scale per target. Scale bars use the distance between the two marker centres. Targets are combined with median/MAD outlier rejection and an inlier mean. | One sample per *physical target* keeps measurements independent, so the reported std and standard error mean something. A wrongly configured or misprinted marker is rejected and reported. |
| **Pixel convention**: COLMAP puts the centre of the top-left pixel at (0.5, 0.5); OpenCV puts it at (0, 0). | OpenCV detections are shifted by +0.5 at the boundary (`kOpenCVToColmapPixelOffset`). The JSON states the convention and also gives `cx_opencv`/`cy_opencv`. Getting this wrong causes a half-pixel bias. |
| **Checkpoints = a manifest plus a fingerprint chain.** Each stage's fingerprint hashes its own config sections, the previous stage's fingerprint and the software version. A stage is skipped only if it is `done`, its fingerprint matches and its outputs exist. Writes are atomic (temp file + rename). A `flock` stops two jobs sharing a workspace. | Killed or requeued Slurm jobs resume at the failed stage. Changing a parameter re-runs exactly the affected stages. |
| **Pre-flight before any work**: required backends and a usable GPU are checked before the first stage runs. | A misconfigured cluster job fails in seconds, not after an hour of SfM. |
| **OpenMVS runs as its CLI tools** (fork/execv, no shell) instead of being linked. | OpenMVS's C++ API is not consistently installed or stable across versions; the CLI is. |
| **Privacy by default**: images are renamed `img_0001.jpg…` on ingest. The original-name map lives in `<ws>/private/` with mode 0600. Paths outside the workspace are logged as `<external>`. `scan_id` must match `[A-Za-z0-9_-]{1,64}`. EXIF/GPS/XMP/IPTC/comments are stripped losslessly (segment removal, no re-encode). Vocab-tree URLs are refused. No telemetry. | Patient data. COLMAP can download vocabulary trees given a URL, so only local files are accepted, and the container is built with `DOWNLOAD_ENABLED=OFF`. |

**Assumptions:** one session per scan, with the subject static during capture; mostly a single camera body and lens
(`camera.single_camera`); JPEG/PNG input (TIFF is accepted, but its metadata cannot be stripped losslessly); the
scale reference is rigid and its printed size has been measured; Linux/POSIX cluster nodes with NVIDIA GPUs.

---

## Directory layout

```
CMakeLists.txt, CMakePresets.json, vcpkg.json, .clang-format, .clang-tidy
cmake/                FhrDependencies (find_package + FetchContent fallback), flags, build provenance header
include/fhr/
  interfaces/         abstract stage interfaces (one header each)
  core/               config, checkpoint manifest + workspace lock, errors, logging, GPU query, process runner, SparseModel
  geometry/           Rigid3/Sim3, Umeyama, COLMAP camera models (distort/undistort), triangulation, robust stats
  io/                 COLMAP text model I/O, PLY/OBJ, lossless metadata stripping, atomic file utils
  scale/              marker / rig / manual estimators + robust aggregation
  mesh/               mesh cleanup + statistics
  export/             pose JSON writer/reader, exporters
  qa/                 QA report
  pipeline/           stage runner, workspace layout, ingest + mask providers, provenance
  backends/{colmap,openmvs,opencv}/
src/                  implementations (same layout)
apps/fhr_reconstruct  pipeline CLI
apps/fhr_pose_reader  example: load poses JSON, project a 3D point
apps/fhr_sanitize     anonymise + strip EXIF/GPS from a photo folder before it leaves the machine
tests/                GoogleTest: geometry, config, checkpoint, IO, mesh, pose export, scale (synthetic), pipeline (fake backends)
scripts/              read_poses.py (NumPy reader), build_deps.sh (COLMAP/OpenMVS with CUDA),
                      k8s_run.sh (run one scan on a pod-only Kubernetes GPU cluster)
configs/              default.yaml (all options, documented), example_{charuco,rig,manual}.yaml,
                      hardware profiles layered under a scan config: cluster_l40s.yaml (~48 GB GPU),
                      local_8gb.yaml (single 8 GB consumer GPU)
docker/               Dockerfile (CUDA), fhr.def (Apptainer)
slurm/                fhr_single.sbatch, fhr_array.sbatch, fhr_chain.sh, scans.example.tsv
```

---

## Building

### Dependencies

| Library | Needed for | How it is found |
|---|---|---|
| CMake ≥ 3.24, C++17 compiler | everything | |
| Eigen ≥ 3.4 (5.x OK), nlohmann_json ≥ 3.11, spdlog ≥ 1.10 | core | `find_package`, else FetchContent (configure time only) |
| yaml-cpp (optional) | YAML configs | `find_package`; JSON configs always work |
| GoogleTest | tests | `find_package`, else FetchContent |
| CUDA toolkit (optional) | GPU device query / fail-fast | `find_package(CUDAToolkit)` |
| **COLMAP ≥ 4.0, built with CUDA** | features, matching, SfM, undistortion, PatchMatch, Poisson | `find_package(colmap)` (`colmap::colmap`) |
| **OpenCV ≥ 4.7** (`objdetect`) | ArUco/ChArUco, decode + sharpness check | `find_package(OpenCV)` |
| OpenMVS (optional, CLI) | `dense.backend=openmvs`, `mesh.backend=openmvs`, texturing | `dense.openmvs.bin_dir` at runtime |

```bash
# Core library + tests only (no COLMAP/GPU needed) - laptops, CI
cmake --preset core-only && cmake --build --preset core-only && ctest --preset core-only

# Full build against a COLMAP/OpenCV install
cmake --preset release -DCMAKE_PREFIX_PATH="$HOME/opt/fhr-deps"
cmake --build --preset release
```

CMake options: `FHR_WITH_COLMAP`, `FHR_WITH_OPENCV`, `FHR_WITH_CUDA`, `FHR_WITH_YAML`, `FHR_BUILD_TESTS`,
`FHR_FETCH_MISSING_DEPS` (set `OFF` on air-gapped clusters), `FHR_ENABLE_CLANG_TIDY`, `FHR_WARNINGS_AS_ERRORS`.

### Building COLMAP and OpenMVS with CUDA

`scripts/build_deps.sh` (bare metal) and `docker/Dockerfile` (container) both do this. Notes:

* Set `CMAKE_CUDA_ARCHITECTURES` to your GPUs (70 V100, 75 T4, 80 A100, 86 A40/RTX30, 89 L40/RTX40, 90 H100).
  The node's driver must support the toolkit's CUDA version.
* Build COLMAP with `CUDA_ENABLED=ON GUI_ENABLED=OFF DOWNLOAD_ENABLED=OFF`. **Pin `COLMAP_REF`** to a tag or
  commit. The wrapper targets the COLMAP ≥ 4.0 API. COLMAP 3.x differs in the feature-extraction and matching
  option structs; those places are marked `TODO(colmap-3.x)`.
* COLMAP's PatchMatch stereo has **no CPU implementation**. For CPU-only runs use `dense.backend: openmvs`.
* SIFT with `estimate_affine_shape` or `domain_size_pooling` runs on the CPU even when `use_gpu=true`, so both are
  off by default.
* OpenMVS needs VCG, CGAL, Boost, OpenCV and Eigen; build it with `OpenMVS_USE_CUDA=ON`. Its tools usually install
  into `<prefix>/bin/OpenMVS`.
* A link error like `-lMETIS_LIBRARIES-NOTFOUND` means a dependency of the *installed* COLMAP was removed or
  upgraded after COLMAP was built. Rebuild COLMAP.

### Container images

```bash
docker build -f docker/Dockerfile -t fhr:0.1.0 --build-arg JOBS=4 .   # all GPU generations (75/86/89/120)
docker build -f docker/Dockerfile -t fhr:0.1.0 --build-arg CUDA_ARCHS=89 --build-arg JOBS=4 .   # one GPU type, faster
apptainer build fhr_0.1.0.sif docker/fhr.def          # bootstraps from the local docker image
```

The Dockerfile pins the versions this project was verified with (COLMAP 4.2.1, OpenMVS 2.4.0, OpenCV 4.14,
OpenImageIO 2.5, CGAL 6.0). It has two stages: the build stage compiles everything and runs the unit tests,
and `docker/collect_runtime.sh` works out (with `ldd` + `dpkg -S`) exactly which shared libraries and Ubuntu/CUDA
runtime packages the shipped programs need. The final image is based on `nvidia/cuda:12.8.1-base` and holds
only those: about 1.1 GB unpacked, 0.3 GB compressed. Its build fails if any program has an unresolved library
(apart from the NVIDIA driver library, which `--gpus` injects). Third-party licences and the exact source
revisions are in `/usr/share/doc/fhr-third-party/` (OpenMVS is AGPL-3.0; VCG and parts of CGAL are GPL).

For a single 8 GB consumer GPU (e.g. Windows + Docker Desktop/WSL2) use
`--config /opt/fhr/share/fhr/configs/local_8gb.yaml`. The entrypoint sets `umask 077`, and the container runs
as an unprivileged user (uid 10001) that owns `/ws` and `/out`, so named volumes there are writable. On a Linux
host, bind-mounted folders keep their host permissions: run with `--user "$(id -u):$(id -g)"` and bind-mount the
workspace too (`-v ~/scans/ws:/ws`) so the container can write as you. Docker Desktop on Windows/macOS does not
have this restriction.

---

## Running

```bash
fhr_reconstruct --config configs/example_charuco.yaml \
    --scan-id SUBJ007_S01 --images /data/in --workspace /scratch/ws/SUBJ007_S01 --output /results/SUBJ007_S01 \
    --set dense.max_image_size=2000

fhr_reconstruct --config my.yaml --until sfm          # stop after a stage
fhr_reconstruct --config my.yaml --force scale        # re-run scale (+ everything after it)
fhr_reconstruct --config my.yaml --from dense         # re-run from dense on
fhr_reconstruct --list-stages | --check-gpu | --version | --config my.yaml --print-config
```

Exit codes: `0` ok · `1` error (see `<ws>/logs/pipeline.log`, `<ws>/manifest.json`) · `2` finished but QA failed ·
`64` usage/config error.

Configuration is YAML/JSON merged over the defaults (`configs/default.yaml` documents every key).
`--config` can be repeated: files are merged in order, key by key, and later files win (arrays are replaced
whole). This lets you keep a hardware profile separate from the scan config:

```bash
fhr_reconstruct --config configs/cluster_l40s.yaml --config my_scan.yaml   # ~48 GB data-centre GPU
fhr_reconstruct --config configs/local_8gb.yaml   --config my_scan.yaml   # 8 GB laptop/desktop GPU
```

A scan config that spells out a key the profile also sets (for example a copied `dense:` block) overrides
the profile. Keep scan configs to the keys you actually change. `--set a.b=value` overrides every file; the
value is parsed as JSON where possible. **Unknown keys and type
mismatches are errors.** The resolved config and full provenance (library versions, compiler, git revision,
CUDA runtime/driver, GPUs) are written to `<ws>/run_config.json` and `<ws>/provenance.json`, and copied to the
output folder.

### Stages and resources

| Stage | Bound | Notes |
|---|---|---|
| `ingest` | I/O | extension/count/decoder/duplicate checks, optional sharpness, anonymised copy |
| `masking` | CPU/GPU (external) | `none` \| `directory` (precomputed `<name>.png`) \| `command` (your local segmenter; `{image}`/`{mask}`) |
| `features` | **GPU** | COLMAP SiftGPU |
| `matching` | **GPU** + CPU | `auto`: exhaustive ≤ 120 images, else vocab tree (local file) or sequential with overlap |
| `sfm` | **CPU** | incremental SfM + bundle adjustment (Ceres); keeps the largest model |
| `scale` | CPU (light) | marker / rig / manual scale + Z-up alignment; writes `scale_report.json`, then Sim(3) → `sparse/metric` |
| `undistort` | I/O | PINHOLE cameras + undistorted images |
| `dense` | **GPU** (dominant) | PatchMatch + fusion (fusion: CPU/RAM), or OpenMVS DensifyPointCloud |
| `mesh` | **CPU/RAM** | Screened Poisson (or OpenMVS), then cleanup (largest component, degenerate faces, optional crop), optional OpenMVS texturing |
| `export`, `qa` | I/O | deliverables + QA report |

**Suggested Slurm request** (12–24 MP images): 1 GPU with 16–24 GB, 16 CPUs, 64 GB RAM, 2–6 h.
GPU stages typically take 10–60 min (dense dominates). SfM takes 5–30 min on 16 cores. Poisson at depth 11 uses
roughly 16–32 GB of RAM, and each extra depth level costs about 4–8× more. To avoid holding a GPU during CPU
stages, `slurm/fhr_chain.sh` splits a scan into four dependent jobs (GPU → CPU → GPU → CPU) that hand over through
the checkpoints.

### GPU selection

Slurm/Docker/Apptainer expose the allocated GPU(s) through `CUDA_VISIBLE_DEVICES`. `gpu.device_index` uses COLMAP
syntax (`-1` = all visible, `0`, `0,1`) and is **relative to the visible set**. With `gpu.require: true` (the
default), the pipeline lists the visible devices and aborts before the first GPU stage if CUDA is unusable. The
error message names the likely cause: no `--gres`, missing `--nv`/`--gpus`, or a driver/runtime mismatch.

### Cluster scripts

```bash
sbatch --export=ALL,SCAN_ID=S001,IMAGES=/data/S001/images slurm/fhr_single.sbatch          # one scan, all stages
sbatch --array=1-$(grep -vc '^#' slurm/scans.tsv)%8 slurm/fhr_array.sbatch slurm/scans.tsv  # one scan per GPU
SCAN_ID=S001 IMAGES=/data/S001/images slurm/fhr_chain.sh                                    # GPU/CPU split
```

Keep `WORK_ROOT` on persistent storage. Resubmitting a failed or preempted job resumes after the last completed
stage. Jobs use `--signal=B:TERM@300` + `--requeue`.

---

## Running on a Kubernetes GPU cluster (pod-only account)

`scripts/k8s_run.sh` runs one scan on a cluster where you may only create and
exec into pods (no Jobs, volumes, Secrets or private registries). It reuses
this machine's build, so pick a node whose NVIDIA driver supports the CUDA
version you built with (`NODE=...`).

```bash
# 1. anonymise + strip EXIF/GPS locally; the name map never leaves this machine
build/release/apps/fhr_sanitize ~/photos/SUBJ001 ~/upload/SUBJ001 ~/private/SUBJ001_names.json
# 2. run remotely, results come back to ~/results/SUBJ001
NODE=<gpu-node> PROFILE=configs/cluster_l40s.yaml \
  scripts/k8s_run.sh ~/upload/SUBJ001 ~/results/SUBJ001 ~/scans/SUBJ001.yaml [key=value ...]
```

The script refuses non-sanitised folders and validates the config locally
before uploading anything. It creates a pod, installs the runtime libraries
(~5 GB, mostly CUDA) and uploads the build, images and config. The pipeline
runs detached inside the pod, so a dropped connection doesn't kill it.
Every transfer is checked with SHA-256 and retried, because a plain `kubectl
cp` of a large tree was seen to stop half-way without an error, and large
`kubectl exec` streams often arrive corrupted. Downloads are therefore compressed and moved in 16 MB chunks,
each verified and retried on its own. The pod is
always deleted at the end (`KEEP_POD=1` keeps it for debugging), and
`MAX_HOURS` (default 6) is a hard pod lifetime.

### Hardware profile and pod resources

The defaults are sized for an 8 GB GPU, and the pipeline does not scale them to the GPU it gets. On a large
GPU, pass a hardware profile with `PROFILE=configs/cluster_l40s.yaml`; the script layers it under your scan
config, and your config and any `key=value` arguments still override it:

| Key | Default (8 GB) | `cluster_l40s.yaml` (~48 GB) |
|---|---|---|
| `features.max_image_size` | 3200 | 4000 |
| `features.max_num_features` | 16384 | 32768 |
| `matching.exhaustive_max_images` | 120 | 200 (every pair is compared for up to 200 photos) |
| `matching.max_num_matches` | 16384 | 32768 |
| `dense.max_image_size` | 2400 | 2000 (see the benchmark below) |
| `dense.num_src_images` | 20 | 10 (neighbour views per depth map; time grows linearly with it) |

The pod requests `CPUS=16` and `MEM_GB=64` by default; Kubernetes kills a pod that exceeds its memory request. GPUs are time-shared, and GPU memory is not
partitioned between the pods sharing a card. If a run fails with GPU out-of-memory while another job uses the
card, lower `matching.max_num_matches` or `dense.max_image_size`:

```bash
NODE=<gpu-node> PROFILE=configs/cluster_l40s.yaml \
  scripts/k8s_run.sh ~/upload/SUBJ001 ~/results/SUBJ001 ~/scans/SUBJ001.yaml dense.max_image_size=2400
```

### Benchmark: quality vs. time (public Buddha set)

The [AliceVision Buddha dataset](https://doi.org/10.5281/zenodo.1203283) has 67 PNG images (2736x1540),
an idle L40S, and the cluster profile. All 67 images registered, with a reprojection error of 0.50 px.
After a similarity alignment, camera centres are within 0.047 % (median) of the camera-ring radius of the
dataset's reference cameras. Dense variants are scored against the full-resolution cloud with a voxel
F-score at a tolerance of 0.1 % of the bounding-box diagonal:

| Dense setting | Dense + mesh | Precision | Recall | F |
|---|---|---|---|---|
| full resolution (2736 px), 10 neighbours, 5 iterations | 48 min | reference | reference | reference |
| full resolution, 6 neighbours, 4 iterations | 37 min | 0.998 | 0.941 | 0.968 |
| **2000 px, 10 neighbours, 5 iterations** (profile) | **35 min** | 0.964 | 0.996 | **0.980** |

End to end, with the profile (pod setup, about 2.5 min of SfM, dense, mesh, download), one scan takes about
45 min. To go faster, `dense.num_iterations=4` is the next setting to try (not benchmarked). Dense dominates
the run time, and a time-shared GPU can be twice as slow when another job is on the same card. The script
prints the card's load at start-up.

### Where the data lives

The account cannot create persistent volumes, so images, workspace and results exist only in the pod's
temporary filesystem. The script downloads `<output>` to `<local_output_dir>/output/` (the mesh is in
`output/mesh/`) and the tool logs to `<local_output_dir>/logs/`, then deletes the pod. Checkpoints are not
downloaded, so a changed setting means a full re-run. If the download fails after three verified attempts,
the script exits with 1 and the results are lost with the pod. Run with `KEEP_POD=1` to keep the pod for
manual recovery (`kubectl delete pod <name>` afterwards). Deleting the pod frees the node's disk space but
does not securely wipe it.

### Multiple GPUs

`GPUS=2` gives COLMAP two GPUs (features, matching and PatchMatch). GPUs on
shared clusters are often time-sliced, so the second GPU is not guaranteed to
be a different physical card. A scan cannot span nodes; run one pod per scan
instead.

Privacy: a shared namespace usually lets other users exec into your pod. Upload
only sanitised images, and confirm that your ethics approval or data agreement
covers the cluster.

## Outputs

```
output/
  metadata.json                      units, scale, conventions, file index, scan_id
  mesh/head_mesh.ply | head_mesh.obj cleaned mesh, mm, vertex colours (PLY stores double-precision vertices)
  mesh/textured/                     head_textured.obj/.mtl/.jpg (when OpenMVS TextureMesh is available; built from
                                     a copy decimated by mesh.texture_decimate)
  dense/dense_cloud.ply              fused cloud with normals + colours
  cameras/poses_distorted.json       original images: full lens model
  cameras/poses_undistorted.json     undistorted images: PINHOLE  <- use this downstream
  cameras/colmap_{distorted,undistorted}/{text,binary}/
  images_undistorted/                img_XXXX.* matching poses_undistorted.json
  qa_report.json | qa_report.txt, scale_report.json, provenance.json, run_config.json
```

### Coordinate conventions (also embedded in every pose file under `"conventions"`)

* **Units:** millimetres, for poses, points, meshes and clouds.
* **World frame:** right-handed and metric. With `align.method: camera_up` (the default) it is **Z-up**: +Z is the
  vertical estimated from the photos, the origin is the point the cameras look at (about the head centre), and the
  rotation about Z (where the nose points) is arbitrary. With `align.method: none` it is the arbitrary SfM frame.
  Either way it is **not anatomical**; the downstream module defines head coordinates (e.g. from landmarks).
  See [Vertical alignment](#vertical-alignment).
* **Camera frame:** right-handed, **+X right, +Y down, +Z forward** (optical axis), the OpenCV/COLMAP convention.
* **`world_to_camera`** (COLMAP `cam_from_world`, i.e. extrinsics): `X_cam = R · X_world + t`, as a 4×4
  `[[R, t], [0, 0, 0, 1]]`. **`camera_to_world`** is its inverse; its last column is the camera centre.
* Matrices are **row-major nested arrays** (`M[row][col]`).
* `rotation_quaternion_wxyz` is the unit **Hamilton** quaternion of R, ordered **[w, x, y, z]** (as in COLMAP
  `images.txt`).
* **Pixels:** COLMAP convention, centre of the top-left pixel = (0.5, 0.5). For OpenCV use
  `intrinsics.cx_opencv`/`cy_opencv` (= cx − 0.5).
* **Projection:** `x_n = X_cam.xy / X_cam.z`; `x_d = distort(x_n)` using COLMAP's equations for `camera.model`;
  `u = fx·x_d + cx`, `v = fy·y_d + cy`. Distortion is zero for `poses_undistorted.json`.

Reading the poses:

```bash
python3 scripts/read_poses.py output/cameras/poses_undistorted.json 10 -20 30      # NumPy only
build/release/apps/fhr_pose_reader output/cameras/poses_undistorted.json 10 -20 30   # C++ (fhr::LoadPoseJson)
```

```python
from read_poses import load_poses, project
meta, images = load_poses("poses_undistorted.json")
uv = project(images["img_0001.jpg"], np.array([10.0, -20.0, 30.0]))   # pixel (COLMAP convention) or None
```

---

## Vertical alignment

`align.method: camera_up` (default) puts every output (sparse/dense/mesh, poses, COLMAP models) into a Z-up frame.
The alignment is combined with the metric scale into a single similarity transform, applied right after SfM, so it
needs no extra hardware or capture step.

* **Vertical, from level horizons.** A handheld photo's horizon is level, so the vertical is perpendicular to the
  photo's horizontal image axis: X for an upright photo, Y for one taken with the phone turned 90 degrees. This holds
  however far the camera looks up or down. The estimate is a consensus over camera pairs, refined by least squares
  over the photos that agree (`align.level_tolerance_deg`, default 5 deg of horizon tilt).
* **Up versus down** is decided by majority vote of the upright photos.
* **Origin:** the point closest to all optical axes, i.e. the point the cameras look at (about the head centre).
* **Cross-check:** if the camera centres form a ring plane, its normal must agree within `align.max_disagreement_deg`.
* **Yaw is not observable** from the photos. Facing direction needs anatomical landmarks and is left to the
  downstream module.

`scale_report.json` → `alignment` records the rotation, origin and diagnostics. QA adds a `vertical_alignment`
check, which fails if fewer than half the photos are level for any common vertical, if they look in too similar
directions, if fewer than 3 upright photos decide the sign, or if the ring-plane cross-check fails. A failed
check means the transform is still applied but the frame should not be trusted.

Verified on synthetic captures (tests) and on real photos:

* **Buddha:** a dome capture where half the photos were taken sideways. 61 of 67 photos were level, with a median
  horizon tilt of 1.1 deg. Camera height and viewing pitch correlate at -0.97: the highest cameras look down, the
  steepest by 83 deg.

For best results, keep the phone in one orientation and the horizon level, and walk around the head at one or two
heights.

## Metric scale

Choose with `scale.method`:

1. **`marker`**: ArUco markers (`aruco_markers`: id(s) + black-square edge length), ChArUco boards
   (`charuco_boards`: squares, square/marker size, dictionary, `legacy_pattern`, `first_marker_id`) and/or scale
   bars (`scale_bars`: two marker ids + centre-to-centre distance). Detection uses OpenCV with sub-pixel corner
   refinement on the original images. Points are triangulated from ≥ `triangulation.min_views` registered views
   (DLT + Gauss-Newton with the full lens model, plus angle and reprojection gates). Each rigid target then gets a
   RANSAC Umeyama fit. When a run starts, the ChArUco corner-id layout is checked against OpenCV's
   `getChessboardCorners()`.
2. **`rig`**: calibrated rig. Image names (the original names, matched in private) are parsed by `rig.image_regex`
   into (camera, shot). Each shot in which two cameras with a known baseline are both registered gives one sample.
   Baselines come from `rig.baselines` and/or all pairs of `rig.camera_centers_mm`.
3. **`manual`**: one or more known distances between two points. Each point is either a sparse `point3d_id` or
   ≥ 2 clicked pixels in workspace images (`pixel_convention: opencv|colmap`).
4. `none`: scale 1. Outputs are flagged as **not metric**, and QA fails if `qa.require_metric_scale` is set.

`scale_report.json` records the scale (mm per SfM unit), the **std across independent measurements**, the
**standard error**, `relative_uncertainty = std_error / scale`, every measurement with its inlier flag and residual
RMS (mm), bootstrap std per target, and warnings. Warnings are raised when relative uncertainty exceeds
`scale.max_relative_uncertainty` (default 0.2 % ≈ 0.4 mm over 200 mm), when there are fewer than `min_measurements`
inliers, when outliers are rejected, or when only one measurement exists. If a scale method is configured and no
valid scale is found, the stage **fails**; it never silently continues unscaled.

As a safety check, the scaled model's mean reprojection error must equal the unscaled one, because a similarity
transform cannot change it.

`tests/test_scale_estimation.cpp` builds a synthetic head capture in mm: 36 cameras with OPENCV distortion, six
30 mm ArUco markers, one 7×5 ChArUco board, and 0.3 px detection noise. It moves the scene into an arbitrary SfM
frame (scale 1/37.2, rotation, translation) and checks that the scale is recovered within 0.2 % (exactly when
noise-free). It also checks that a marker printed 20 % too large is rejected as an outlier, that the uncertainty
warning fires, and that the rig and manual estimators recover the same scale.

---

## QA report

`qa_report.json` / `.txt` list metrics and pass/fail checks against `qa.*`: registered fraction, mean reprojection
error, sparse/dense point counts, mean track length, mesh faces, watertightness (optional), boundary and
non-manifold edges, area/volume/bbox, metric scale + uncertainty (with mm error at 200 mm), and whether every
exported image's metadata could be stripped. If any check fails, the exit code is `2`.

## Data protection

* No network calls, no telemetry. The container and Apptainer can run with networking disabled
  (`--network none`).
* Workspace images are anonymised. The name map is `0600` inside a `0700` directory. Logs and errors refer to
  workspace names or input indices, never original file names. Absolute paths outside the workspace are redacted.
* `scan_id` is validated to look like a pseudonym (no spaces, ≤ 64 characters).
* Exported JPEG/PNG files lose APP1 (EXIF incl. GPS, XMP), APP3–13/15 (IPTC, …), COM, and PNG
  tEXt/zTXt/iTXt/eXIf/tIME. ICC profiles and Adobe colour transforms are kept. No pixels are re-encoded.
* Ingest renames workspace copies but does **not** strip their metadata (COLMAP reads the EXIF focal length
  from them). Before photos leave the machine, run `fhr_sanitize <photos> <upload_dir> <name_map.json>`:
  it renames to `img_0001.jpg…`, strips metadata losslessly, and writes the name map (`0600`) outside the
  upload folder. `scripts/k8s_run.sh` refuses folders that weren't sanitised.
* `.gitignore`/`.dockerignore` exclude `data/`, `workspace*/` and `results/`.

## Testing and code quality

```bash
ctest --preset core-only          # 42 tests: geometry, camera models, triangulation, Umeyama, config, checkpoints,
                                  # COLMAP text + PLY I/O, metadata stripping, mesh, pose JSON, scale, pipeline
cmake -B build -DFHR_ENABLE_CLANG_TIDY=ON   # or: run-clang-tidy -p build
clang-format -i $(git ls-files '*.cpp' '*.hpp')
```

`tests/test_pipeline.cpp` runs all 11 stages with fake backends. It checks checkpoint skipping, invalidation
after a parameter change, `--until`/`--force`, metric camera centres in the exported JSON, metadata stripping,
the QA exit code, and that no original file name leaks into any output.

## Verification status

* **Unit tests:** all 50 pass (GCC 16, CUDA 13.5, Eigen 5.0, OpenCV 5.1).
* **End-to-end run on real photos** (public 11-image dataset, RTX 4060 Laptop 8 GB; dependencies built with
  `scripts/build_deps.sh`: COLMAP 4.2.1 with CUDA, OpenMVS 2.4.0 with CUDA). All 11 stages ran: GPU SIFT, GPU
  matching, SfM (11/11 registered, 0.55 px), CUDA PatchMatch (~4.5 min), Poisson, OpenMVS texturing, export, QA.
  The same build ran on an L40S through `scripts/k8s_run.sh`, and QA passed.
  Projecting all 49k sparse observations through `poses_distorted.json` with `scripts/read_poses.py` reproduces
  COLMAP's reprojection error exactly (0.5497 px), which validates the matrices, pixel convention and
  distortion model.
* **OpenMVS CLI flags** are verified against `--help` of v2.4.0.
* **Not yet verified:** metric accuracy on heads with markers (needs a phantom/real capture);
  `dense.backend: openmvs` and `mesh.backend: openmvs` (the run used COLMAP for dense/mesh and OpenMVS only for
  texturing); whether COLMAP 4.x accepts text models without `rigs.txt`/`frames.txt` (only relevant to
  `WriteColmapTextModel`).

### Workstation setup (no sudo)

```bash
PREFIX=$HOME/opt/fhr-deps CUDA_ARCHS=89 scripts/build_deps.sh   # ~30-40 min on 16 cores
cmake --preset release -DCMAKE_PREFIX_PATH=$HOME/opt/fhr-deps && cmake --build --preset release
# in your config:  dense.openmvs.bin_dir: /home/<you>/opt/fhr-deps/bin
```

On 8 GB GPUs keep `matching.max_num_matches` at 16384 or below: COLMAP's GPU matcher memory grows with the
square of this value, and with guided matching it runs two workers.

## Known limitations

* **Accuracy is not validated yet.** Sub-millimetre results depend on sharp, well-exposed, overlapping images,
  a rigid and accurately measured scale reference, and a static subject. Validate against a phantom with known
  geometry (for example a 3D-printed head with CT/caliper references) before clinical or research use.
* Hair, skin specularity and motion (breathing, blinking) cause noisy or missing surface. Use masking plus
  `mesh.crop_radius_factor`, and cap or wet-comb hair where the protocol allows. Poisson closes holes smoothly;
  with `poisson_trim` > 0 the mesh may have boundaries. Watertightness is reported, not enforced, and there is no
  explicit hole filling.
* Only the largest SfM model is kept. A disconnected capture loses images; check `registered_fraction`.
* The world frame is Z-up from the photos' level horizons (`align.method: camera_up`). Yaw (facing direction) and
  anatomical alignment are left to the downstream module.
* Supported camera models: SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV (no fisheye).
* OpenMVS 2.4 `TextureMesh` crashed (`unordered_map::at`) on a ~3M-face mesh. The textured copy is therefore
  decimated (`mesh.texture_decimate`, default 0.5). If it still fails, the error suggests lowering that value.
* Texturing requires OpenMVS. COLMAP's `MeshTextureMapping` is not wired in yet. Without OpenMVS the mesh has
  vertex colours only, with a logged warning.
* `rig` scale assumes simultaneous shots (the subject does not move between rig cameras within one shot).
* Metadata in TIFF outputs cannot be stripped losslessly; it is reported in QA. Use JPEG/PNG.
* The container is a single-stage *devel* image (large). A slim runtime stage is a TODO.
* POSIX only (`fork`/`execv`, `flock`).
