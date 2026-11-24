#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace fhr {

struct MaskRequest {
  std::filesystem::path image_dir;
  std::vector<std::string> image_names;
  /// Output directory. Convention (COLMAP): mask for "img_0001.jpg" is
  /// "<mask_dir>/img_0001.jpg.png", 8-bit single channel, 0 = ignore pixel.
  std::filesystem::path mask_dir;
  std::filesystem::path log_dir;
};

/// Optional background / subject masking hook. Masks suppress features on
/// the background (walls, people, the rig) which otherwise dominate SfM,
/// and can restrict fusion to the subject.
class IMaskProvider {
 public:
  virtual ~IMaskProvider() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  /// Returns false if no masks are produced (method "none").
  virtual bool Prepare(const MaskRequest& request, nlohmann::json* summary) = 0;
};

}  // namespace fhr
