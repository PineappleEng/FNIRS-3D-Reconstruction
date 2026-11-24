#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fhr/interfaces/mask_provider.hpp"
#include "fhr/pipeline/workspace.hpp"

namespace fhr {

class Config;

/// Optional decoder-based check (OpenCV backend): verifies the image decodes
/// and returns size + sharpness (variance of Laplacian). nullopt = undecodable.
struct ImageCheck {
  int width = 0;
  int height = 0;
  double sharpness = -1.0;  // < 0: not computed
};
using ImageInspector = std::function<std::optional<ImageCheck>(const std::filesystem::path&)>;

struct IngestResult {
  std::vector<std::string> image_names;  // workspace names, sorted
  nlohmann::json summary;
};

/// Validate the input folder and copy images into the workspace:
///  - extension filter, count within [min_images, max_images],
///  - header/decoder validation, optional sharpness threshold,
///  - duplicate detection (content hash),
///  - optional anonymised renaming (img_0001.jpg ...); the original-name map
///    is written to <ws>/private/name_map.json with 0600 permissions and is
///    never logged.
/// Throws ValidationError with an actionable message on any failure.
IngestResult IngestImages(const Config& config, const WorkspaceLayout& ws, const ImageInspector& inspector);

/// Reads back the workspace image list written by IngestImages.
std::vector<std::string> LoadIngestedImageNames(const WorkspaceLayout& ws);

/// Mask providers.
class NoMaskProvider final : public IMaskProvider {
 public:
  [[nodiscard]] std::string Name() const override { return "none"; }
  bool Prepare(const MaskRequest&, nlohmann::json* summary) override;
};

/// Precomputed masks: <masks_dir>/<original image name>.png (COLMAP convention).
class DirectoryMaskProvider final : public IMaskProvider {
 public:
  DirectoryMaskProvider(std::filesystem::path source_dir, std::filesystem::path name_map_file);
  [[nodiscard]] std::string Name() const override { return "directory"; }
  bool Prepare(const MaskRequest& request, nlohmann::json* summary) override;

 private:
  std::filesystem::path source_dir_;
  std::filesystem::path name_map_file_;
};

/// Runs a local segmentation tool once per image. `argv_template` entries may
/// contain "{image}" and "{mask}" placeholders, e.g.
///   ["/opt/seg/bin/head_segment", "--in", "{image}", "--out", "{mask}"].
/// argv[0] must be an absolute path; no shell is involved.
class CommandMaskProvider final : public IMaskProvider {
 public:
  explicit CommandMaskProvider(std::vector<std::string> argv_template);
  [[nodiscard]] std::string Name() const override { return "command"; }
  bool Prepare(const MaskRequest& request, nlohmann::json* summary) override;

 private:
  std::vector<std::string> argv_template_;
};

}  // namespace fhr
