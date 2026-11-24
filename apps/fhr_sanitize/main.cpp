// Prepare a photo folder for leaving this machine (e.g. upload to a shared
// cluster):
//
//   fhr_sanitize <input_dir> <output_dir> <name_map.json>
//
//  * copies every JPEG/PNG in <input_dir> (flat, sorted by name) to
//    <output_dir>/img_0001.jpg, img_0002.jpg ... - same order/naming as the
//    pipeline's ingest stage;
//  * losslessly strips EXIF (incl. GPS, camera serial, capture time), XMP,
//    IPTC and comments (see StripImageMetadata) - pixels are not re-encoded;
//  * writes the original->anonymised name map to <name_map.json> with 0600
//    permissions. The map must stay local: it is refused inside <output_dir>.
//
// Note: dropping EXIF also drops the focal-length prior COLMAP would read from
// it; the pipeline then starts from camera.default_focal_length_factor and
// refines the focal length in bundle adjustment (sfm.ba_refine_focal_length).
//
// Exit codes: 0 ok, 1 error, 64 usage.

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fhr/core/error.hpp"
#include "fhr/io/file_utils.hpp"
#include "fhr/io/image_metadata.hpp"

namespace fs = std::filesystem;

namespace {

std::string LowerExt(const fs::path& p) {
  std::string e = p.extension().string();
  std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return e;
}

bool IsInside(const fs::path& child, const fs::path& dir) {
  const fs::path c = fs::weakly_canonical(child);
  const fs::path d = fs::weakly_canonical(dir);
  auto ci = c.begin();
  for (auto di = d.begin(); di != d.end(); ++di, ++ci) {
    if (ci == c.end() || *ci != *di) return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: " << argv[0] << " <input_dir> <output_dir> <name_map.json>\n";
    return 64;
  }
  try {
    const fs::path in = argv[1];
    const fs::path out = argv[2];
    const fs::path map_path = argv[3];
    FHR_CHECK(fs::is_directory(in), "input is not a directory");
    FHR_CHECK(!IsInside(map_path, out), "name map must not be written inside the output (upload) folder");
    FHR_CHECK(!fs::exists(out) || fs::is_empty(out), "output folder exists and is not empty");

    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(in)) {
      if (!e.is_regular_file()) continue;
      const std::string ext = LowerExt(e.path());
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
        files.push_back(e.path());
      } else {
        std::cerr << "skipping a non-JPEG/PNG file (" << ext << ")\n";
      }
    }
    FHR_CHECK(!files.empty(), "no JPEG/PNG images found");
    std::sort(files.begin(), files.end());

    fs::create_directories(out);
    nlohmann::json map = nlohmann::json::object();
    std::size_t stripped = 0;
    for (std::size_t i = 0; i < files.size(); ++i) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "img_%04zu", i + 1);
      const std::string name = std::string(buf) + LowerExt(files[i]);
      const auto r = fhr::StripImageMetadata(files[i], out / name);
      FHR_CHECK(r != fhr::StripResult::kUnsupportedFormat, name << ": unsupported/corrupt image, nothing written");
      if (r == fhr::StripResult::kStripped) ++stripped;
      map[files[i].filename().string()] = name;
    }

    if (map_path.has_parent_path()) fs::create_directories(map_path.parent_path());
    fhr::WriteTextAtomic(map_path, map.dump(2) + "\n");
    fhr::RestrictPermissions(map_path);

    std::cout << "sanitized " << files.size() << " images (" << stripped << " had metadata removed) -> " << out.string()
              << "\nname map (keep local, 0600): " << map_path.string() << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
