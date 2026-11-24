#pragma once

// COLMAP backend. Written and compile-checked against the COLMAP 4.2 (dev)
// headers. COLMAP 3.9-3.11 used different option structs
// (SiftExtractionOptions passed directly, ExhaustiveMatchingOptions, ...);
// see TODO(colmap-3.x) markers in colmap_backend.cpp if you must support them.

#include <string>

#include "fhr/core/config.hpp"
#include "fhr/interfaces/dense_reconstructor.hpp"
#include "fhr/interfaces/feature_extractor.hpp"
#include "fhr/interfaces/matcher.hpp"
#include "fhr/interfaces/mesher.hpp"
#include "fhr/interfaces/sfm_solver.hpp"
#include "fhr/interfaces/undistorter.hpp"

namespace fhr {

class Config;

class ColmapFeatureExtractor final : public IFeatureExtractor {
 public:
  explicit ColmapFeatureExtractor(const Config& config);
  [[nodiscard]] std::string Name() const override { return "colmap_sift"; }
  nlohmann::json Extract(const FeatureExtractionRequest& request) override;

 private:
  Config config_;  // copy: backends must not reference a moved-from Config
};

class ColmapMatcher final : public IMatcher {
 public:
  explicit ColmapMatcher(const Config& config);
  [[nodiscard]] std::string Name() const override { return "colmap"; }
  nlohmann::json Match(const MatchingRequest& request) override;

 private:
  Config config_;  // copy: backends must not reference a moved-from Config
};

class ColmapSfMSolver final : public ISfMSolver {
 public:
  explicit ColmapSfMSolver(const Config& config);
  [[nodiscard]] std::string Name() const override { return "colmap_incremental"; }
  nlohmann::json Reconstruct(const SfMRequest& request) override;
  void TransformModel(const std::filesystem::path& input_dir, const std::filesystem::path& output_dir,
                      const Sim3& new_from_old) override;

 private:
  Config config_;  // copy: backends must not reference a moved-from Config
};

class ColmapUndistorter final : public IUndistorter {
 public:
  explicit ColmapUndistorter(const Config& config);
  [[nodiscard]] std::string Name() const override { return "colmap"; }
  nlohmann::json Undistort(const UndistortionRequest& request) override;

 private:
  Config config_;  // copy: backends must not reference a moved-from Config
};

/// PatchMatch stereo (CUDA only) + depth-map fusion.
class ColmapDenseReconstructor final : public IDenseReconstructor {
 public:
  explicit ColmapDenseReconstructor(const Config& config);
  [[nodiscard]] std::string Name() const override { return "colmap_patchmatch"; }
  nlohmann::json Reconstruct(const DenseRequest& request) override;

 private:
  Config config_;  // copy: backends must not reference a moved-from Config
};

/// Screened Poisson surface reconstruction (Kazhdan & Hoppe) via COLMAP.
class ColmapPoissonMesher final : public IMesher {
 public:
  explicit ColmapPoissonMesher(const Config& config);
  [[nodiscard]] std::string Name() const override { return "colmap_poisson"; }
  nlohmann::json Mesh(const MeshRequest& request) override;

 private:
  Config config_;  // copy: backends must not reference a moved-from Config
};

}  // namespace fhr
