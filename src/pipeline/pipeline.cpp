#include "fhr/pipeline/pipeline.hpp"

#include <chrono>
#include <cmath>

#include <spdlog/spdlog.h>

#include "fhr/build_info.hpp"
#include "fhr/core/error.hpp"
#include "fhr/core/gpu.hpp"
#include "fhr/core/logging.hpp"
#include "fhr/export/pose_io.hpp"
#include "fhr/geometry/alignment.hpp"
#include "fhr/io/colmap_text_io.hpp"
#include "fhr/io/file_utils.hpp"
#include "fhr/io/ply_io.hpp"
#include "fhr/mesh/mesh_processing.hpp"
#include "fhr/pipeline/provenance.hpp"
#include "fhr/qa/qa_report.hpp"
#include "fhr/scale/rig_scale_estimator.hpp"

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

const std::vector<Stage>& AllStages() {
  static const std::vector<Stage> kStages = {Stage::kIngest, Stage::kMasking, Stage::kFeatures,  Stage::kMatching,
                                             Stage::kSfM,    Stage::kScale,   Stage::kUndistort, Stage::kDense,
                                             Stage::kMesh,   Stage::kExport,  Stage::kQa};
  return kStages;
}

std::string StageName(Stage s) {
  switch (s) {
    case Stage::kIngest:
      return "ingest";
    case Stage::kMasking:
      return "masking";
    case Stage::kFeatures:
      return "features";
    case Stage::kMatching:
      return "matching";
    case Stage::kSfM:
      return "sfm";
    case Stage::kScale:
      return "scale";
    case Stage::kUndistort:
      return "undistort";
    case Stage::kDense:
      return "dense";
    case Stage::kMesh:
      return "mesh";
    case Stage::kExport:
      return "export";
    case Stage::kQa:
      return "qa";
  }
  return "?";
}

Stage StageFromName(const std::string& name) {
  for (Stage s : AllStages()) {
    if (StageName(s) == name) return s;
  }
  FHR_THROW(ConfigError, "unknown stage '" << name << "'");
}

namespace {

/// Config sections that influence each stage (fingerprinted).
std::vector<std::string> StageSections(Stage s) {
  switch (s) {
    case Stage::kIngest:
      return {"paths.images", "ingest", "privacy.anonymize_filenames", "camera.single_camera"};
    case Stage::kMasking:
      return {"masking", "paths.masks"};
    case Stage::kFeatures:
      return {"features", "camera"};
    case Stage::kMatching:
      return {"matching", "paths.vocab_tree"};
    case Stage::kSfM:
      return {"sfm"};
    case Stage::kScale:
      return {"scale", "align"};
    case Stage::kUndistort:
      return {"undistort"};
    case Stage::kDense:
      return {"dense"};
    case Stage::kMesh:
      return {"mesh"};
    case Stage::kExport:
      return {"export", "privacy", "paths.output"};
    case Stage::kQa:
      return {"qa", "scale.max_relative_uncertainty"};
  }
  return {};
}

bool IsGpuStage(Stage s) {
  return s == Stage::kFeatures || s == Stage::kMatching || s == Stage::kDense;
}

void RemoveIfExists(const fs::path& p) {
  std::error_code ec;
  fs::remove_all(p, ec);
  FHR_CHECK_T(IoError, !ec, "cannot clear " << p.filename().string() << ": " << ec.message());
}

double MeanTrackLength(const SparseModel& m) {
  return m.points3d.empty() ? 0.0 : static_cast<double>(m.NumObservations()) / static_cast<double>(m.points3d.size());
}

}  // namespace

Pipeline::Pipeline(Config config, Backends backends)
    : config_(std::move(config)), b_(std::move(backends)), ws_(config_.Workspace()), manifest_(config_.Workspace()) {}

template <typename T>
T& Pipeline::Require(const std::unique_ptr<T>& p, const char* what) const {
  FHR_CHECK_T(BackendUnavailableError, p != nullptr,
              "no " << what << " backend available in this build (was the project built with COLMAP/OpenCV?)");
  return *p;
}

std::vector<std::pair<Stage, std::string>> Pipeline::Fingerprints() const {
  std::vector<std::pair<Stage, std::string>> out;
  // Root: software version. Upgrading the pipeline invalidates checkpoints.
  std::string chain = std::string(build_info::kProjectVersion) + "|" + build_info::kColmapVersion;
  for (Stage s : AllStages()) {
    chain = HexU64(Fnv1a64(chain + "|" + StageName(s) + "|" + config_.Fingerprint(StageSections(s))));
    out.emplace_back(s, chain);
  }
  return out;
}

int Pipeline::Run(const RunOptions& opt) {
  fs::create_directories(ws_.root);
  fs::create_directories(ws_.logs());
  fs::create_directories(ws_.reports());
  WriteJsonAtomic(ws_.root / "run_config.json", config_.Json());
  WriteJsonAtomic(ws_.root / "provenance.json", CollectProvenance());
  manifest_.Load();

  const auto fps = Fingerprints();

  // Pass 1: decide which stages run (a re-run stage forces all downstream).
  std::vector<std::pair<Stage, std::string>> plan;
  bool rerun_downstream = false;
  for (const auto& [stage, fp] : fps) {
    const std::string name = StageName(stage);
    const bool forced = rerun_downstream || (opt.from && stage >= *opt.from) || opt.force.count(stage) > 0;
    if (forced || !manifest_.IsComplete(name, fp)) {
      rerun_downstream = true;
      plan.emplace_back(stage, fp);
    } else {
      spdlog::info("[{}] up to date (checkpoint), skipping", name);
      if (stage == Stage::kQa) {
        const auto rec = manifest_.Get(name);
        qa_exit_code_ = (rec && rec->summary.value("passed", false)) ? kExitOk : kExitQaFailed;
      }
    }
    if (opt.until && stage == *opt.until) break;
  }

  // Pass 2: pre-flight so a cluster job fails in seconds, not after hours of GPU
  // time, when a backend or the GPU is missing.
  bool needs_gpu = false;
  for (const auto& [stage, fp] : plan) {
    switch (stage) {
      case Stage::kMasking:
        Require(b_.masker, "masking");
        break;
      case Stage::kFeatures:
        Require(b_.extractor, "feature extraction");
        break;
      case Stage::kMatching:
        Require(b_.matcher, "matching");
        break;
      case Stage::kSfM:
        Require(b_.sfm, "SfM");
        break;
      case Stage::kScale:
        Require(b_.scale, "scale estimation");
        Require(b_.sfm, "SfM model transform");
        break;
      case Stage::kUndistort:
        Require(b_.undistorter, "undistortion");
        break;
      case Stage::kDense:
        Require(b_.dense, "dense reconstruction");
        break;
      case Stage::kMesh:
        Require(b_.mesher, "meshing");
        break;
      default:
        break;
    }
    if (IsGpuStage(stage)) {
      const std::string key = stage == Stage::kDense ? "dense.use_gpu" : StageName(stage) + ".use_gpu";
      needs_gpu = needs_gpu || config_.Get<bool>(key);
    }
  }
  if (needs_gpu) {
    const GpuInfo gpus = QueryGpus();
    CheckGpuRequirements(gpus, config_.Get<bool>("gpu.require"), config_.Get<std::string>("gpu.device_index"));
    for (const auto& d : gpus.devices) {
      spdlog::info("GPU {}: {} ({} MiB)", d.index, d.name, d.total_memory_bytes / (1024 * 1024));
    }
  }

  // Pass 3: execute.
  for (const auto& [stage, fp] : plan) {
    const std::string name = StageName(stage);
    spdlog::info("[{}] starting", name);
    manifest_.MarkRunning(name, fp);
    const auto t0 = std::chrono::steady_clock::now();
    try {
      StageOutput out = RunStage(stage);
      std::vector<std::string> rel;
      rel.reserve(out.outputs.size());
      for (const auto& p : out.outputs) rel.push_back(ws_.Rel(p));
      const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      out.summary["wall_time_s"] = secs;
      manifest_.MarkDone(name, rel, out.summary);
      spdlog::info("[{}] done in {:.1f} s", name, secs);
    } catch (const std::exception& e) {
      manifest_.MarkFailed(name, e.what());
      spdlog::error("[{}] FAILED: {}", name, e.what());
      throw;
    }
  }
  if (opt.until) spdlog::info("Stopped after stage '{}' as requested", StageName(*opt.until));
  return qa_exit_code_;
}

Pipeline::StageOutput Pipeline::RunStage(Stage s) {
  switch (s) {
    case Stage::kIngest:
      return Ingest();
    case Stage::kMasking:
      return Masking();
    case Stage::kFeatures:
      return Features();
    case Stage::kMatching:
      return Matching();
    case Stage::kSfM:
      return SfM();
    case Stage::kScale:
      return Scale();
    case Stage::kUndistort:
      return Undistort();
    case Stage::kDense:
      return Dense();
    case Stage::kMesh:
      return Mesh();
    case Stage::kExport:
      return Export();
    case Stage::kQa:
      return Qa();
  }
  FHR_THROW(StageError, "unhandled stage");
}

// ---- Stages -------------------------------------------------------------------

Pipeline::StageOutput Pipeline::Ingest() {
  RemoveIfExists(ws_.images());
  const IngestResult r = IngestImages(config_, ws_, b_.inspector);
  return {{ws_.images(), ws_.images_manifest(), ws_.name_map()}, r.summary};
}

Pipeline::StageOutput Pipeline::Masking() {
  RemoveIfExists(ws_.masks());
  MaskRequest req{ws_.images(), LoadIngestedImageNames(ws_), ws_.masks(), ws_.logs()};
  json summary;
  const bool produced = Require(b_.masker, "masking").Prepare(req, &summary);
  summary["masks_produced"] = produced;
  const fs::path report = ws_.reports() / "masking.json";
  WriteJsonAtomic(report, summary);
  std::vector<fs::path> outs = {report};
  if (produced) outs.push_back(ws_.masks());
  return {outs, summary};
}

Pipeline::StageOutput Pipeline::Features() {
  RemoveIfExists(ws_.database());  // a fresh database: features + matches are rebuilt together
  const json masking = ReadJsonFile(ws_.reports() / "masking.json");
  FeatureExtractionRequest req;
  req.database_path = ws_.database();
  req.image_dir = ws_.images();
  req.mask_dir = masking.value("masks_produced", false) ? ws_.masks() : fs::path();
  req.image_names = LoadIngestedImageNames(ws_);
  req.camera_model = config_.Get<std::string>("camera.model");
  req.single_camera = config_.Get<bool>("camera.single_camera");
  req.initial_params = config_.Get<std::string>("camera.initial_params");
  req.default_focal_length_factor = config_.Get<double>("camera.default_focal_length_factor");
  json summary = Require(b_.extractor, "feature extraction").Extract(req);
  return {{ws_.database()}, summary};
}

Pipeline::StageOutput Pipeline::Matching() {
  const auto names = LoadIngestedImageNames(ws_);
  const auto vocab = config_.Get<std::string>("paths.vocab_tree");
  MatchingRequest req;
  req.database_path = ws_.database();
  req.num_images = names.size();
  req.strategy = ResolveMatchingStrategy(config_.Get<std::string>("matching.strategy"), names.size(),
                                         config_.Get<std::size_t>("matching.exhaustive_max_images"),
                                         !vocab.empty() && fs::exists(vocab));
  json summary = Require(b_.matcher, "matching").Match(req);
  const fs::path report = ws_.reports() / "matching.json";
  WriteJsonAtomic(report, summary);
  return {{ws_.database(), report}, summary};
}

Pipeline::StageOutput Pipeline::SfM() {
  RemoveIfExists(ws_.sparse_raw());
  SfMRequest req{ws_.database(), ws_.images(), ws_.sparse_raw()};
  json summary = Require(b_.sfm, "SfM").Reconstruct(req);
  // Independent verification with the backend-agnostic reader.
  const SparseModel model = ReadColmapTextModel(ws_.sparse_raw());
  summary["num_registered_images"] = model.images.size();
  summary["num_points3d"] = model.points3d.size();
  summary["mean_track_length"] = MeanTrackLength(model);
  summary["mean_reprojection_error_px"] = model.ComputeMeanReprojectionError();
  FHR_CHECK_T(StageError, model.images.size() >= 3, "SfM registered only " << model.images.size() << " images");
  return {{ws_.sparse_raw() / "cameras.txt", ws_.sparse_raw() / "images.txt", ws_.sparse_raw() / "points3D.txt"},
          summary};
}

Pipeline::StageOutput Pipeline::Scale() {
  RemoveIfExists(ws_.sparse_metric());
  const SparseModel raw = ReadColmapTextModel(ws_.sparse_raw());
  IScaleEstimator& est = Require(b_.scale, "scale estimation");
  if (auto* rig = dynamic_cast<RigScaleEstimator*>(&est)) {
    // Rig regex is matched against original names (kept in private/; never logged).
    std::map<std::string, std::string> m;
    const json name_map = ReadJsonFile(ws_.name_map());  // keep alive: C++17 range-for temporaries
    for (const auto& [k, v] : name_map.at("workspace_to_original").items()) {
      m[k] = v.get<std::string>();
    }
    rig->SetNameMap(std::move(m));
  }
  ScaleEstimate e = est.Estimate(raw, ScaleContext{ws_.images()});
  for (const auto& w : e.warnings) spdlog::warn("[scale] {}", w);
  WriteJsonAtomic(ws_.scale_report(), e.ToJson());

  if (!e.valid && config_.Get<std::string>("scale.method") != "none") {
    FHR_THROW(StageError, "metric scale estimation failed (" << e.method << "); see reports/scale_report.json");
  }
  spdlog::info("[scale] {} mm/unit, rel. uncertainty {:.2e} ({} of {} measurements inliers)", e.scale,
               e.relative_uncertainty, e.num_inliers, e.num_measurements);

  // World frame: metric scale, then (optionally) Z-up alignment, composed into
  // ONE similarity so every downstream product shares the frame:
  //   x_out = s * R * (x_sfm - origin)
  Sim3 out_from_sfm = Sim3::PureScale(e.scale);
  json scale_report = e.ToJson();
  json align_summary = {{"method", "none"}};
  if (config_.Get<std::string>("align.method") == "camera_up") {
    std::vector<Rigid3> poses;
    poses.reserve(raw.images.size());
    for (const auto& [id, img] : raw.images) poses.push_back(img.cam_from_world);
    CameraUpOptions ao;
    ao.level_tolerance_deg = config_.Get<double>("align.level_tolerance_deg");
    ao.max_plane_eigen_ratio = config_.Get<double>("align.max_plane_eigen_ratio");
    ao.max_disagreement_deg = config_.Get<double>("align.max_disagreement_deg");
    const CameraUpAlignment a = EstimateCameraUpAlignment(poses, ao);
    for (const auto& w : a.warnings) spdlog::warn("[align] {}", w);
    out_from_sfm = Sim3(e.scale, a.aligned_from_world.rotation, e.scale * a.aligned_from_world.translation);
    align_summary = a.ToJson();
    spdlog::info("[align] Z-up: {} of {} photos level (median horizon tilt {:.1f} deg, {} rotated 90 deg){}{}",
                 a.num_level_inliers, a.num_cameras, a.median_horizon_tilt_deg, a.num_rotated_photos,
                 a.plane_checked ? fmt::format(", ring plane within {:.1f} deg", a.plane_vs_level_deg) : "",
                 a.valid ? "" : " - UNRELIABLE, see QA");
  }
  scale_report["alignment"] = align_summary;
  WriteJsonAtomic(ws_.scale_report(), scale_report);

  Require(b_.sfm, "SfM").TransformModel(ws_.sparse_raw(), ws_.sparse_metric(), out_from_sfm);

  // Sanity check: a similarity must not change reprojection errors.
  const SparseModel metric = ReadColmapTextModel(ws_.sparse_metric());
  const double err_raw = raw.ComputeMeanReprojectionError();
  const double err_metric = metric.ComputeMeanReprojectionError();
  FHR_CHECK_T(NumericalError, std::abs(err_raw - err_metric) <= 1e-6 + 1e-6 * err_raw,
              "scaling changed reprojection error (" << err_raw << " -> " << err_metric << ")");

  json summary = {{"scale_mm_per_model_unit", e.scale},
                  {"alignment", align_summary.value("method", "none")},
                  {"alignment_valid", align_summary.value("valid", false)},
                  {"relative_uncertainty", e.relative_uncertainty},
                  {"valid", e.valid},
                  {"num_inliers", e.num_inliers},
                  {"num_warnings", e.warnings.size()}};
  return {{ws_.scale_report(), ws_.sparse_metric() / "cameras.txt", ws_.sparse_metric() / "images.txt",
           ws_.sparse_metric() / "points3D.txt"},
          summary};
}

Pipeline::StageOutput Pipeline::Undistort() {
  RemoveIfExists(ws_.undistorted());
  UndistortionRequest req{ws_.sparse_metric(), ws_.images(), ws_.undistorted()};
  json summary = Require(b_.undistorter, "undistortion").Undistort(req);
  const fs::path sparse = ws_.undistorted() / "sparse";
  FHR_CHECK_T(StageError, HasColmapTextModel(sparse), "undistorter did not write a text model to undistorted/sparse");
  const SparseModel m = ReadColmapTextModel(sparse);
  for (const auto& [id, c] : m.cameras) {
    FHR_CHECK_T(StageError, c.IsPinhole(), "undistorted camera " << id << " is not PINHOLE");
  }
  summary["num_images"] = m.images.size();
  return {{ws_.undistorted() / "images", sparse / "cameras.txt", sparse / "images.txt"}, summary};
}

Pipeline::StageOutput Pipeline::Dense() {
  RemoveIfExists(ws_.dense_dir());
  fs::create_directories(ws_.dense_dir());
  // COLMAP PatchMatch writes depth/normal maps into undistorted/stereo/ and
  // SKIPS views whose maps already exist, so a re-run after a dense.* change
  // would silently reuse stale maps. Clear them (keep the *.cfg files).
  for (const char* sub : {"depth_maps", "normal_maps", "consistency_graphs"}) {
    const fs::path d = ws_.undistorted() / "stereo" / sub;
    if (fs::exists(d)) {
      RemoveIfExists(d);
      fs::create_directories(d);
    }
  }
  DenseRequest req{ws_.undistorted(), ws_.dense_dir(), ws_.dense_ply(), ws_.logs()};
  json summary = Require(b_.dense, "dense reconstruction").Reconstruct(req);
  FHR_CHECK_T(StageError, fs::exists(ws_.dense_ply()), "dense backend produced no point cloud");
  const TriangleMesh cloud = ReadPly(ws_.dense_ply());
  summary["num_points"] = cloud.vertices.size();
  FHR_CHECK_T(StageError, !cloud.vertices.empty(), "dense point cloud is empty");
  return {{ws_.dense_ply()}, summary};
}

Pipeline::StageOutput Pipeline::Mesh() {
  RemoveIfExists(ws_.mesh_dir());
  fs::create_directories(ws_.mesh_dir());
  MeshRequest req{ws_.dense_ply(), ws_.undistorted(), ws_.mesh_dir() / "work", ws_.mesh_raw(), ws_.logs()};
  json summary;
  summary["mesher"] = Require(b_.mesher, "meshing").Mesh(req);

  TriangleMesh mesh = ReadPly(ws_.mesh_raw());
  FHR_CHECK_T(StageError, !mesh.faces.empty(), "mesher produced no faces");
  MeshCleanupOptions co;
  co.keep_largest_component = config_.Get<bool>("mesh.keep_largest_component");
  co.min_component_fraction = config_.Get<double>("mesh.min_component_fraction");
  co.crop_radius_factor = config_.Get<double>("mesh.crop_radius_factor");
  summary["cleanup"] = CleanupMesh(mesh, co);
  WritePly(ws_.mesh_clean(), mesh);
  const MeshStats stats = ComputeMeshStats(mesh);
  summary["stats"] = stats.ToJson();
  if (!stats.IsWatertight()) {
    spdlog::warn("[mesh] mesh is not watertight: {} boundary edges, {} non-manifold edges", stats.num_boundary_edges,
                 stats.num_nonmanifold_edges);
  }

  std::vector<fs::path> outs = {ws_.mesh_raw(), ws_.mesh_clean()};
  if (config_.Get<bool>("mesh.texture")) {
    if (b_.texturer) {
      TextureRequest tr{ws_.mesh_clean(), ws_.undistorted(), ws_.mesh_dir() / "texture_work", ws_.textured_dir(),
                        ws_.logs()};
      summary["texture"] = b_.texturer->Texture(tr);
      outs.push_back(ws_.textured_dir());
    } else {
      const std::string w =
          "mesh.texture=true but no texturer is available (OpenMVS TextureMesh not found); "
          "exporting vertex-coloured mesh only";
      spdlog::warn("[mesh] {}", w);
      summary["texture_warning"] = w;
    }
  }
  return {outs, summary};
}

Pipeline::StageOutput Pipeline::Export() {
  const fs::path out = config_.OutputDir();
  fs::create_directories(out);
  ExportContext ctx;
  ctx.config = &config_;
  ctx.workspace = ws_.root;
  ctx.output_dir = out;
  ctx.metric_model_dir = ws_.sparse_metric();
  ctx.undistorted_dir = ws_.undistorted();
  ctx.dense_ply = ws_.dense_ply();
  ctx.mesh_ply = ws_.mesh_clean();
  ctx.textured_dir = ws_.textured_dir();
  ctx.scale_report = ws_.scale_report();

  json summary = json::object();
  for (auto& e : b_.exporters) {
    spdlog::info("[export] {}", e->Name());
    summary[e->Name()] = e->Export(ctx);
  }
  const json scale = ReadJsonFile(ws_.scale_report());
  fs::copy_file(ws_.scale_report(), out / "scale_report.json", fs::copy_options::overwrite_existing);
  fs::copy_file(ws_.root / "provenance.json", out / "provenance.json", fs::copy_options::overwrite_existing);
  fs::copy_file(ws_.root / "run_config.json", out / "run_config.json", fs::copy_options::overwrite_existing);

  json meta;
  meta["format"] = "fhr.output_metadata";
  meta["version"] = 1;
  meta["scan_id"] = config_.Get<std::string>("scan_id");
  meta["units"] = scale.value("valid", false) ? "millimetre" : "model_units (NOT metric)";
  meta["scale"] = {{"mm_per_sfm_unit", scale.value("scale_mm_per_model_unit", 1.0)},
                   {"relative_uncertainty", scale.value("relative_uncertainty", 0.0)},
                   {"method", scale.value("method", "")}};
  meta["conventions"] = ConventionsJson(WorldFrameDescription(scale));
  meta["files"] = {{"mesh", "mesh/head_mesh.ply, mesh/head_mesh.obj"},
                   {"textured_mesh", "mesh/textured/ (if present)"},
                   {"dense_cloud", "dense/dense_cloud.ply"},
                   {"poses_distorted", "cameras/poses_distorted.json"},
                   {"poses_undistorted", "cameras/poses_undistorted.json"},
                   {"undistorted_images", "images_undistorted/"},
                   {"colmap_models", "cameras/colmap_{distorted,undistorted}/{text,binary}/"},
                   {"qa", "qa_report.json, qa_report.txt"}};
  meta["generated_utc"] = UtcNowIso8601();
  WriteJsonAtomic(out / "metadata.json", meta);
  WriteJsonAtomic(ws_.reports() / "export.json", summary);
  return {{out / "metadata.json", ws_.reports() / "export.json"}, summary};
}

Pipeline::StageOutput Pipeline::Qa() {
  QaInputs in;
  in.scan_id = config_.Get<std::string>("scan_id");
  if (const auto ing = manifest_.Get("ingest")) in.num_input_images = ing->summary.value("num_images", 0);
  if (const auto sfm = manifest_.Get("sfm"); sfm && sfm->status == StageStatus::kDone) {
    in.num_registered_images = sfm->summary.value("num_registered_images", std::size_t{0});
    in.mean_reprojection_error_px = sfm->summary.value("mean_reprojection_error_px", 0.0);
    in.num_sparse_points = sfm->summary.value("num_points3d", std::size_t{0});
    in.mean_track_length = sfm->summary.value("mean_track_length", 0.0);
  }
  if (const auto d = manifest_.Get("dense"); d && d->status == StageStatus::kDone) {
    in.num_dense_points = d->summary.value("num_points", std::size_t{0});
  }
  if (fs::exists(ws_.mesh_clean())) in.mesh_stats = ComputeMeshStats(ReadPly(ws_.mesh_clean()));
  if (fs::exists(ws_.scale_report())) in.scale_report = ReadJsonFile(ws_.scale_report());
  if (fs::exists(ws_.reports() / "export.json")) in.export_summary = ReadJsonFile(ws_.reports() / "export.json");

  const QaReport r = BuildQaReport(in, config_);
  const json j = r.ToJson();
  const std::string txt = r.ToText();
  WriteJsonAtomic(ws_.reports() / "qa_report.json", j);
  WriteTextAtomic(ws_.reports() / "qa_report.txt", txt);
  const fs::path out = config_.OutputDir();
  fs::create_directories(out);
  WriteJsonAtomic(out / "qa_report.json", j);
  WriteTextAtomic(out / "qa_report.txt", txt);
  spdlog::info("QA {}:\n{}", r.passed ? "PASSED" : "FAILED", txt);
  qa_exit_code_ = r.passed ? kExitOk : kExitQaFailed;
  return {{ws_.reports() / "qa_report.json", out / "qa_report.json"}, {{"passed", r.passed}}};
}

}  // namespace fhr
