// COLMAP backend. Every call below was checked against the COLMAP 4.2.0.dev
// headers (colmap/controllers/*.h, colmap/mvs/*.h). Signatures differ in
// COLMAP <= 3.11 - marked TODO(colmap-3.x).

#include "fhr/backends/colmap/colmap_backend.hpp"

#include <fstream>
#include <sstream>

#include <colmap/controllers/feature_extraction.h>
#include <colmap/controllers/feature_matching.h>
#include <colmap/controllers/image_reader.h>
#include <colmap/controllers/incremental_pipeline.h>
#include <colmap/controllers/pairing.h>
#include <colmap/controllers/undistorters.h>
#include <colmap/estimators/two_view_geometry.h>
#include <colmap/feature/extractor.h>
#include <colmap/feature/matcher.h>
#include <colmap/feature/sift.h>
#include <colmap/geometry/sim3.h>
#include <colmap/image/undistortion.h>
#include <colmap/mvs/fusion.h>
#include <colmap/mvs/patch_match.h>
#include <colmap/mvs/poisson_meshing.h>
#include <colmap/scene/database.h>
#include <colmap/scene/reconstruction.h>
#include <colmap/scene/reconstruction_manager.h>
#include <colmap/util/ply.h>
#include <colmap/util/version.h>
#include <spdlog/spdlog.h>

#include "fhr/backends/colmap/colmap_version.hpp"
#include "fhr/core/error.hpp"
#include "fhr/io/file_utils.hpp"

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

std::string ColmapVersionString() {
  return colmap::GetVersionInfo() + " / " + colmap::GetBuildInfo();
}

namespace {

/// COLMAP controllers report most failures through glog (LOG(ERROR)) and
/// return normally, so every wrapper verifies its outputs explicitly.
void RunThread(std::unique_ptr<colmap::Thread> t, const char* what) {
  FHR_CHECK_T(StageError, t != nullptr, "COLMAP failed to create " << what << " controller");
  t->Start();
  t->Wait();
}

void WriteBinaryAndText(const colmap::Reconstruction& r, const fs::path& dir) {
  fs::create_directories(dir);
  r.WriteBinary(dir);
  r.WriteText(dir);
}

}  // namespace

// ---- Features -----------------------------------------------------------------

ColmapFeatureExtractor::ColmapFeatureExtractor(const Config& c) : config_(c) {}

json ColmapFeatureExtractor::Extract(const FeatureExtractionRequest& req) {
  colmap::ImageReaderOptions reader;
  reader.image_path = req.image_dir;
  if (!req.mask_dir.empty()) reader.mask_path = req.mask_dir;
  reader.image_names = req.image_names;
  reader.camera_model = req.camera_model;
  reader.camera_params = req.initial_params;
  reader.single_camera = req.single_camera;
  reader.default_focal_length_factor = req.default_focal_length_factor;

  colmap::FeatureExtractionOptions opts(colmap::FeatureExtractorType::SIFT);
  opts.use_gpu = config_.Get<bool>("features.use_gpu");
  opts.gpu_index = config_.Get<std::string>("gpu.device_index");
  opts.max_image_size = config_.Get<int>("features.max_image_size");
  opts.num_threads = config_.Get<int>("features.num_threads");
  FHR_CHECK_T(StageError, opts.sift != nullptr, "COLMAP SIFT options not initialised");
  opts.sift->max_num_features = config_.Get<int>("features.max_num_features");
  opts.sift->first_octave = config_.Get<int>("features.first_octave");
  // NOTE: affine shape / DSP use the covariant VLFeat extractor on the CPU,
  // even when use_gpu=true.
  opts.sift->estimate_affine_shape = config_.Get<bool>("features.estimate_affine_shape");
  opts.sift->domain_size_pooling = config_.Get<bool>("features.domain_size_pooling");
  if (opts.sift->estimate_affine_shape || opts.sift->domain_size_pooling) {
    spdlog::warn("[features] affine shape / domain-size pooling enabled: extraction runs on the CPU");
  }

  // TODO(colmap-3.x): CreateFeatureExtractorController(reader, sift_options)
  RunThread(colmap::CreateFeatureExtractorController(req.database_path, reader, opts), "feature extraction");

  const auto db = colmap::Database::Open(req.database_path);
  const std::size_t n_images = db->NumImages();
  const std::size_t n_kp = db->NumKeypoints();
  FHR_CHECK_T(StageError, n_images == req.image_names.size(),
              "feature extraction stored " << n_images << " of " << req.image_names.size()
                                           << " images (unreadable images or GPU failure - see log)");
  FHR_CHECK_T(StageError, n_kp > 0, "no keypoints extracted");
  return {{"num_images", n_images},
          {"num_keypoints", n_kp},
          {"mean_keypoints_per_image", static_cast<double>(n_kp) / static_cast<double>(n_images)}};
}

// ---- Matching -----------------------------------------------------------------

ColmapMatcher::ColmapMatcher(const Config& c) : config_(c) {}

json ColmapMatcher::Match(const MatchingRequest& req) {
  colmap::FeatureMatchingOptions mopts(colmap::FeatureMatcherType::SIFT_BRUTEFORCE);
  mopts.use_gpu = config_.Get<bool>("matching.use_gpu");
  mopts.gpu_index = config_.Get<std::string>("gpu.device_index");
  mopts.num_threads = config_.Get<int>("matching.num_threads");
  mopts.max_num_matches = config_.Get<int>("matching.max_num_matches");
  mopts.guided_matching = config_.Get<bool>("matching.guided_matching");
  FHR_CHECK_T(StageError, mopts.sift != nullptr, "COLMAP SIFT matching options not initialised");
  mopts.sift->max_ratio = config_.Get<double>("matching.max_ratio");
  mopts.sift->cross_check = true;

  colmap::TwoViewGeometryOptions geom;  // COLMAP defaults (RANSAC thresholds etc.)
  const std::string vocab = config_.Get<std::string>("paths.vocab_tree");

  std::string strategy;
  switch (req.strategy) {
    case MatchingStrategy::kExhaustive: {
      strategy = "exhaustive";
      colmap::ExhaustivePairingOptions p;
      RunThread(colmap::CreateExhaustiveFeatureMatcher(p, mopts, geom, req.database_path), "exhaustive matcher");
      break;
    }
    case MatchingStrategy::kSequential: {
      strategy = "sequential";
      colmap::SequentialPairingOptions p;
      p.overlap = config_.Get<int>("matching.sequential_overlap");
      p.quadratic_overlap = true;
      // Loop closure (last images back to first) via vocab tree, if available
      // locally. Never let COLMAP resolve a default (downloadable) vocabulary.
      p.loop_detection = !vocab.empty();
      if (p.loop_detection) p.vocab_tree_path = vocab;
      RunThread(colmap::CreateSequentialFeatureMatcher(p, mopts, geom, req.database_path), "sequential matcher");
      break;
    }
    case MatchingStrategy::kVocabTree: {
      strategy = "vocab_tree";
      FHR_CHECK_T(ConfigError, !vocab.empty() && fs::exists(vocab), "vocab tree file missing");
      colmap::VocabTreePairingOptions p;
      p.vocab_tree_path = vocab;
      p.num_images = config_.Get<int>("matching.vocab_tree_num_images");
      RunThread(colmap::CreateVocabTreeFeatureMatcher(p, mopts, geom, req.database_path), "vocab tree matcher");
      break;
    }
  }
  const auto db = colmap::Database::Open(req.database_path);
  const std::size_t verified = db->NumVerifiedImagePairs();
  FHR_CHECK_T(StageError, verified > 0,
              "no geometrically verified image pairs. If the COLMAP log shows 'Not enough GPU memory to match', "
              "lower matching.max_num_matches (GPU memory grows with its square) or features.max_num_features; "
              "otherwise check image overlap/texture");
  return {{"strategy", strategy},
          {"matched_pairs", db->NumMatchedImagePairs()},
          {"verified_pairs", verified},
          {"inlier_matches", db->NumInlierMatches()}};
}

// ---- SfM ----------------------------------------------------------------------

ColmapSfMSolver::ColmapSfMSolver(const Config& c) : config_(c) {}

json ColmapSfMSolver::Reconstruct(const SfMRequest& req) {
  auto options = std::make_shared<colmap::IncrementalPipelineOptions>();
  options->min_num_matches = config_.Get<int>("sfm.min_num_matches");
  options->min_model_size = config_.Get<int>("sfm.min_model_size");
  options->multiple_models = config_.Get<bool>("sfm.multiple_models");
  options->ba_refine_focal_length = config_.Get<bool>("sfm.ba_refine_focal_length");
  options->ba_refine_principal_point = config_.Get<bool>("sfm.ba_refine_principal_point");
  options->ba_refine_extra_params = config_.Get<bool>("sfm.ba_refine_extra_params");
  options->num_threads = config_.Get<int>("sfm.num_threads");
  options->extract_colors = true;
  options->image_path = req.image_dir;

  auto database = colmap::Database::Open(req.database_path);
  auto manager = std::make_shared<colmap::ReconstructionManager>();
  colmap::IncrementalPipeline pipeline(options, database, manager);
  pipeline.Run();

  FHR_CHECK_T(StageError, manager->Size() > 0, "incremental SfM produced no model (too few matches / bad overlap?)");
  std::size_t best = 0;
  for (std::size_t i = 1; i < manager->Size(); ++i) {
    if (manager->Get(i)->NumRegImages() > manager->Get(best)->NumRegImages()) best = i;
  }
  const auto rec = manager->Get(best);
  WriteBinaryAndText(*rec, req.output_model_dir);
  if (manager->Size() > 1) {
    spdlog::warn("[sfm] {} disconnected models; kept the largest ({} images)", manager->Size(), rec->NumRegImages());
  }
  return {{"num_models", manager->Size()},
          {"colmap_num_registered_images", rec->NumRegImages()},
          {"colmap_num_points3d", rec->NumPoints3D()},
          {"colmap_mean_reprojection_error_px", rec->ComputeMeanReprojectionError()}};
}

void ColmapSfMSolver::TransformModel(const fs::path& input_dir, const fs::path& output_dir, const Sim3& t) {
  colmap::Reconstruction rec;
  rec.Read(input_dir);
  const colmap::Sim3d sim(t.scale, t.rotation, t.translation);
  rec.Transform(sim);
  WriteBinaryAndText(rec, output_dir);
}

// ---- Undistortion -----------------------------------------------------------

ColmapUndistorter::ColmapUndistorter(const Config& c) : config_(c) {}

json ColmapUndistorter::Undistort(const UndistortionRequest& req) {
  colmap::Reconstruction rec;
  rec.Read(req.model_dir);
  colmap::COLMAPUndistorter::Options opts;
  opts.jpeg_quality = -1;  // maximum quality: downstream landmark detection
  colmap::UndistortCameraOptions cam_opts;
  cam_opts.max_image_size = config_.Get<int>("undistort.max_image_size");
  cam_opts.blank_pixels = config_.Get<double>("undistort.blank_pixels");
  fs::create_directories(req.output_dir);
  colmap::COLMAPUndistorter undistorter(opts, cam_opts, rec, req.image_dir, req.output_dir);
  undistorter.Run();

  // The undistorter writes the PINHOLE model to <out>/sparse (binary). Add the
  // text version for backend-agnostic readers.
  const fs::path sparse = req.output_dir / "sparse";
  colmap::Reconstruction und;
  und.Read(sparse);
  und.WriteText(sparse);
  FHR_CHECK_T(StageError, und.NumRegImages() == rec.NumRegImages(),
              "undistorted " << und.NumRegImages() << " of " << rec.NumRegImages() << " images");
  return {{"num_images", und.NumRegImages()},
          {"max_image_size", cam_opts.max_image_size},
          {"blank_pixels", cam_opts.blank_pixels}};
}

// ---- Dense ----------------------------------------------------------------------

ColmapDenseReconstructor::ColmapDenseReconstructor(const Config& c) : config_(c) {}

json ColmapDenseReconstructor::Reconstruct(const DenseRequest& req) {
  FHR_CHECK_T(BackendUnavailableError, config_.Get<bool>("dense.use_gpu"),
              "COLMAP PatchMatch stereo requires CUDA; use dense.backend=openmvs for CPU-only runs");
  colmap::mvs::PatchMatchOptions pm;
  pm.max_image_size = config_.Get<int>("dense.max_image_size");
  pm.window_radius = config_.Get<int>("dense.window_radius");
  pm.num_iterations = config_.Get<int>("dense.num_iterations");
  pm.geom_consistency = config_.Get<bool>("dense.geom_consistency");
  pm.filter = config_.Get<bool>("dense.filter");
  pm.gpu_index = config_.Get<std::string>("gpu.device_index");
  // Depth range: COLMAP derives it per image from the sparse points when
  // depth_min/max < 0 (default), which is correct for our metric model.

  // Source images per reference view. The undistorter writes
  // stereo/patch-match.cfg with "__auto__, 20" (COLMAP's default) for every
  // image; PatchMatch cost grows ~linearly with that number. Rewrite it into
  // the dense work dir with our value and pass it explicitly.
  const int num_src = config_.Get<int>("dense.num_src_images");
  const fs::path cfg_in = req.undistorted_dir / "stereo" / "patch-match.cfg";
  FHR_CHECK_T(StageError, fs::exists(cfg_in), "undistorted workspace has no stereo/patch-match.cfg");
  fs::create_directories(req.work_dir);
  const fs::path cfg_out = req.work_dir / "patch-match.cfg";
  {
    std::ifstream in(cfg_in);
    std::ostringstream out;
    std::size_t rewritten = 0;
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("__auto__", 0) == 0) {
        line = "__auto__, " + std::to_string(num_src);
        ++rewritten;
      }
      out << line << '\n';
    }
    FHR_CHECK_T(StageError, rewritten > 0, "patch-match.cfg has no __auto__ source-image entries to rewrite");
    WriteTextAtomic(cfg_out, out.str());
  }

  // "COLMAP" workspace format + "option-all" mirror the CLI defaults of
  // `colmap patch_match_stereo`.
  colmap::mvs::PatchMatchController controller(pm, req.undistorted_dir, "COLMAP", "option-all", cfg_out);
  controller.Run();

  colmap::mvs::StereoFusionOptions fo;
  fo.max_image_size = pm.max_image_size;
  fo.min_num_pixels = config_.Get<int>("dense.fusion_min_num_pixels");
  fo.max_reproj_error = config_.Get<double>("dense.fusion_max_reproj_error");
  fo.max_depth_error = config_.Get<double>("dense.fusion_max_depth_error");
  fo.max_normal_error = config_.Get<double>("dense.fusion_max_normal_error");
  const std::string input_type = pm.geom_consistency ? "geometric" : "photometric";
  colmap::mvs::StereoFusion fusion(fo, req.undistorted_dir, "COLMAP", "option-all", input_type);
  fusion.Run();
  const auto& points = fusion.GetFusedPoints();
  FHR_CHECK_T(StageError, !points.empty(), "stereo fusion produced no points (PatchMatch failed? see log)");
  colmap::WriteBinaryPlyPoints(req.output_ply, points, /*write_normal=*/true, /*write_rgb=*/true);
  return {{"backend", "colmap"},
          {"input_type", input_type},
          {"num_src_images", num_src},
          {"fused_points", points.size()}};
}

// ---- Meshing --------------------------------------------------------------------

ColmapPoissonMesher::ColmapPoissonMesher(const Config& c) : config_(c) {}

json ColmapPoissonMesher::Mesh(const MeshRequest& req) {
  colmap::mvs::PoissonMeshingOptions po;
  po.depth = config_.Get<int>("mesh.poisson_depth");
  po.trim = config_.Get<double>("mesh.poisson_trim");
  fs::create_directories(req.output_ply.parent_path());
  FHR_CHECK_T(StageError, colmap::mvs::PoissonMeshing(po, req.dense_ply, req.output_ply), "Poisson meshing failed");
  return {{"backend", "colmap_poisson"}, {"depth", po.depth}, {"trim", po.trim}};
}

}  // namespace fhr
