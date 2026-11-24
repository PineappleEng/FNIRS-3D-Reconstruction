// Backend selection from config + build flags.

#include <spdlog/spdlog.h>

#include "fhr/backends/openmvs/openmvs_backend.hpp"
#include "fhr/core/error.hpp"
#include "fhr/export/exporters.hpp"
#include "fhr/interfaces/matcher.hpp"
#include "fhr/pipeline/pipeline.hpp"
#include "fhr/scale/scale_common.hpp"

#ifdef FHR_HAVE_COLMAP
#include "fhr/backends/colmap/colmap_backend.hpp"
#endif
#ifdef FHR_HAVE_OPENCV
#include "fhr/backends/opencv/opencv_backend.hpp"
#endif

namespace fhr {

namespace fs = std::filesystem;

MatchingStrategy ResolveMatchingStrategy(const std::string& configured, std::size_t num_images,
                                         std::size_t exhaustive_max_images, bool have_vocab_tree) {
  if (configured == "exhaustive") return MatchingStrategy::kExhaustive;
  if (configured == "sequential") return MatchingStrategy::kSequential;
  if (configured == "vocab_tree") {
    FHR_CHECK_T(ConfigError, have_vocab_tree, "matching.strategy=vocab_tree but paths.vocab_tree is missing");
    return MatchingStrategy::kVocabTree;
  }
  FHR_CHECK_T(ConfigError, configured == "auto", "unknown matching.strategy '" << configured << "'");
  // Exhaustive matching on <= ~120 images is affordable on a GPU (~7k pairs)
  // and is the most robust choice for a closed loop around a head.
  if (num_images <= exhaustive_max_images) return MatchingStrategy::kExhaustive;
  return have_vocab_tree ? MatchingStrategy::kVocabTree : MatchingStrategy::kSequential;
}

Backends CreateBackends(const Config& c) {
  Backends b;
  const WorkspaceLayout ws(c.Workspace());

  // Masking
  const auto mask_method = c.Get<std::string>("masking.method");
  if (mask_method == "none") {
    b.masker = std::make_unique<NoMaskProvider>();
  } else if (mask_method == "directory") {
    b.masker = std::make_unique<DirectoryMaskProvider>(c.Get<std::string>("paths.masks"), ws.name_map());
  } else {
    b.masker = std::make_unique<CommandMaskProvider>(c.Section("masking.command").get<std::vector<std::string>>());
  }

  std::shared_ptr<IMarkerDetector> detector;
#ifdef FHR_HAVE_OPENCV
  b.inspector = MakeOpenCvImageInspector();
  if (c.Get<std::string>("scale.method") == "marker") {
    detector = std::make_shared<OpenCvMarkerDetector>(c.Section("scale.marker"));
  }
#endif
  b.scale = CreateScaleEstimator(c.Section("scale"), detector);  // throws early if unsatisfiable

#ifdef FHR_HAVE_COLMAP
  b.extractor = std::make_unique<ColmapFeatureExtractor>(c);
  b.matcher = std::make_unique<ColmapMatcher>(c);
  b.sfm = std::make_unique<ColmapSfMSolver>(c);
  b.undistorter = std::make_unique<ColmapUndistorter>(c);
  if (c.Get<std::string>("dense.backend") == "colmap") b.dense = std::make_unique<ColmapDenseReconstructor>(c);
  if (c.Get<std::string>("mesh.backend") == "colmap_poisson") b.mesher = std::make_unique<ColmapPoissonMesher>(c);
#else
  spdlog::warn("Built without COLMAP: features/matching/sfm/undistort stages are unavailable");
#endif

  const OpenMvsTools mvs = OpenMvsTools::Locate(c.Get<std::string>("dense.openmvs.bin_dir"));
  if (c.Get<std::string>("dense.backend") == "openmvs") b.dense = std::make_unique<OpenMvsDenseReconstructor>(c, mvs);
  if (c.Get<std::string>("mesh.backend") == "openmvs") b.mesher = std::make_unique<OpenMvsMesher>(c, mvs);
  if (c.Get<bool>("mesh.texture") && mvs.HasTexturing()) b.texturer = std::make_unique<OpenMvsTexturer>(c, mvs);

  b.exporters = CreateDefaultExporters(c);
  return b;
}

}  // namespace fhr
