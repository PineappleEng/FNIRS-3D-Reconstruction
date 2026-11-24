#pragma once

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fhr/core/checkpoint.hpp"
#include "fhr/core/config.hpp"
#include "fhr/interfaces/dense_reconstructor.hpp"
#include "fhr/interfaces/exporter.hpp"
#include "fhr/interfaces/feature_extractor.hpp"
#include "fhr/interfaces/marker_detector.hpp"
#include "fhr/interfaces/mask_provider.hpp"
#include "fhr/interfaces/matcher.hpp"
#include "fhr/interfaces/mesher.hpp"
#include "fhr/interfaces/scale_estimator.hpp"
#include "fhr/interfaces/sfm_solver.hpp"
#include "fhr/interfaces/undistorter.hpp"
#include "fhr/pipeline/ingest.hpp"
#include "fhr/pipeline/workspace.hpp"

namespace fhr {

/// Stage order is fixed. Compute profile (see README "Resources"):
///   ingest     CPU / IO        masking   CPU or GPU (external tool)
///   features   GPU (SiftGPU)   matching  GPU (SIFT matching) + CPU (RANSAC)
///   sfm        CPU (Ceres BA, multi-threaded)
///   scale      CPU (light)     undistort CPU / IO
///   dense      GPU (PatchMatch; dominant cost)   fusion: CPU + RAM
///   mesh       CPU (Poisson; RAM grows ~8x per depth level)
///   export, qa CPU / IO
enum class Stage { kIngest, kMasking, kFeatures, kMatching, kSfM, kScale, kUndistort, kDense, kMesh, kExport, kQa };

const std::vector<Stage>& AllStages();
std::string StageName(Stage s);
Stage StageFromName(const std::string& name);  // throws ConfigError

/// Backend instances (created by CreateBackends() from config + build flags).
struct Backends {
  std::unique_ptr<IMaskProvider> masker;
  std::unique_ptr<IFeatureExtractor> extractor;
  std::unique_ptr<IMatcher> matcher;
  std::unique_ptr<ISfMSolver> sfm;
  std::unique_ptr<IScaleEstimator> scale;
  std::unique_ptr<IUndistorter> undistorter;
  std::unique_ptr<IDenseReconstructor> dense;
  std::unique_ptr<IMesher> mesher;
  std::unique_ptr<ITexturer> texturer;  // optional
  std::vector<std::unique_ptr<IExporter>> exporters;
  ImageInspector inspector;  // optional
};

Backends CreateBackends(const Config& config);

struct RunOptions {
  std::optional<Stage> from;   // force re-run from this stage (inclusive)
  std::optional<Stage> until;  // stop after this stage (inclusive)
  std::set<Stage> force;       // force re-run of these stages (and downstream)
};

/// Exit codes for batch schedulers.
enum ExitCode : int { kExitOk = 0, kExitError = 1, kExitQaFailed = 2, kExitUsage = 64 };

class Pipeline {
 public:
  Pipeline(Config config, Backends backends);

  /// Runs stages in order, skipping completed ones whose fingerprint matches.
  /// Returns kExitOk, or kExitQaFailed if the QA stage ran and failed.
  /// Throws on stage failure (after recording it in the manifest).
  int Run(const RunOptions& options);

  /// Fingerprint chain for each stage (exposed for tests / --dry-run).
  [[nodiscard]] std::vector<std::pair<Stage, std::string>> Fingerprints() const;

 private:
  struct StageOutput {
    std::vector<std::filesystem::path> outputs;  // absolute; stored relative
    nlohmann::json summary = nlohmann::json::object();
  };

  StageOutput RunStage(Stage s);
  StageOutput Ingest();
  StageOutput Masking();
  StageOutput Features();
  StageOutput Matching();
  StageOutput SfM();
  StageOutput Scale();
  StageOutput Undistort();
  StageOutput Dense();
  StageOutput Mesh();
  StageOutput Export();
  StageOutput Qa();

  template <typename T>
  T& Require(const std::unique_ptr<T>& p, const char* what) const;

  Config config_;
  Backends b_;
  WorkspaceLayout ws_;
  StageManifest manifest_;
  int qa_exit_code_ = kExitOk;
};

}  // namespace fhr
