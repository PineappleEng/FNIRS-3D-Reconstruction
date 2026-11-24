#include "fhr/pipeline/ingest.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <regex>
#include <set>

#include <spdlog/spdlog.h>

#include "fhr/core/config.hpp"
#include "fhr/core/error.hpp"
#include "fhr/core/process.hpp"
#include "fhr/io/file_utils.hpp"
#include "fhr/io/image_metadata.hpp"

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

/// Natural sort so that "img2" < "img10" (capture order matters for
/// sequential matching).
bool NaturalLess(const std::string& a, const std::string& b) {
  std::size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (std::isdigit(static_cast<unsigned char>(a[i])) && std::isdigit(static_cast<unsigned char>(b[j]))) {
      std::size_t i2 = i, j2 = j;
      while (i2 < a.size() && std::isdigit(static_cast<unsigned char>(a[i2]))) ++i2;
      while (j2 < b.size() && std::isdigit(static_cast<unsigned char>(b[j2]))) ++j2;
      const std::string na = a.substr(i, i2 - i), nb = b.substr(j, j2 - j);
      const auto sa = na.find_first_not_of('0'), sb = nb.find_first_not_of('0');
      const std::string ta = sa == std::string::npos ? "" : na.substr(sa);
      const std::string tb = sb == std::string::npos ? "" : nb.substr(sb);
      if (ta.size() != tb.size()) return ta.size() < tb.size();
      if (ta != tb) return ta < tb;
      i = i2;
      j = j2;
    } else {
      if (a[i] != b[j]) return a[i] < b[j];
      ++i;
      ++j;
    }
  }
  return a.size() - i < b.size() - j;
}

std::map<std::string, std::string> LoadNameMap(const fs::path& p) {
  std::map<std::string, std::string> m;
  if (!fs::exists(p)) return m;
  const json j = ReadJsonFile(p);  // keep alive: C++17 range-for temporaries
  for (const auto& [k, v] : j.at("workspace_to_original").items()) m[k] = v.get<std::string>();
  return m;
}

}  // namespace

IngestResult IngestImages(const Config& cfg, const WorkspaceLayout& ws, const ImageInspector& inspector) {
  const fs::path src = cfg.ImageDir();
  FHR_CHECK_T(ValidationError, fs::is_directory(src), "paths.images is not a directory");
  std::set<std::string> exts;
  for (const auto& e : cfg.Section("ingest.extensions")) exts.insert(e.get<std::string>());

  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(src)) {
    if (e.is_regular_file() && exts.count(LowerExtension(e.path())) > 0) files.push_back(e.path());
  }
  std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
    return NaturalLess(a.filename().string(), b.filename().string());
  });

  const auto n = static_cast<int>(files.size());
  const auto min_n = cfg.Get<int>("ingest.min_images");
  const auto max_n = cfg.Get<int>("ingest.max_images");
  FHR_CHECK_T(ValidationError, n >= min_n, "found " << n << " images, need >= " << min_n);
  FHR_CHECK_T(ValidationError, n <= max_n,
              "found " << n << " images, max is " << max_n << " (raise ingest.max_images if intended)");

  const bool anonymize = cfg.Get<bool>("privacy.anonymize_filenames");
  const bool reject_dups = cfg.Get<bool>("ingest.reject_duplicates");
  const double min_sharp = cfg.Get<double>("ingest.min_sharpness");
  const bool uniform = cfg.Get<bool>("ingest.require_uniform_size");
  static const std::regex kSafeName(R"(^[A-Za-z0-9._-]+$)");

  fs::create_directories(ws.images());
  fs::create_directories(ws.private_dir());
  RestrictPermissions(ws.private_dir());

  std::map<std::uint64_t, std::string> hashes;
  json name_map = json::object();
  json images = json::array();
  std::vector<std::string> names;
  std::set<std::pair<int, int>> sizes;
  std::size_t blurry = 0;

  for (int i = 0; i < n; ++i) {
    const fs::path& f = files[static_cast<std::size_t>(i)];
    const std::string orig = f.filename().string();
    std::string ws_name;
    if (anonymize) {
      char buf[32];
      std::snprintf(buf, sizeof(buf), "img_%04d", i + 1);
      ws_name = std::string(buf) + LowerExtension(f);
    } else {
      FHR_CHECK_T(ValidationError, std::regex_match(orig, kSafeName),
                  "image #" << i + 1 << " has unsafe characters in its name; enable privacy.anonymize_filenames");
      ws_name = orig;
    }
    // Errors reference the workspace name / index only, never the original name.
    const std::uint64_t h = HashFile(f);
    if (reject_dups) {
      const auto it = hashes.find(h);
      FHR_CHECK_T(ValidationError, it == hashes.end(), ws_name << " is a byte-identical duplicate of " << it->second);
    }
    hashes[h] = ws_name;

    ImageCheck chk;
    if (inspector) {
      const auto c = inspector(f);
      FHR_CHECK_T(ValidationError, c.has_value(), ws_name << " (input #" << i + 1 << ") cannot be decoded");
      chk = *c;
    } else {
      const auto hdr = ReadImageHeader(f);
      FHR_CHECK_T(ValidationError, hdr.has_value(),
                  ws_name << " (input #" << i + 1 << ") has an unreadable header (only JPEG/PNG without OpenCV)");
      chk.width = hdr->width;
      chk.height = hdr->height;
    }
    FHR_CHECK_T(ValidationError, chk.width > 0 && chk.height > 0, ws_name << " has invalid dimensions");
    if (min_sharp > 0 && chk.sharpness >= 0 && chk.sharpness < min_sharp) {
      ++blurry;
      spdlog::warn("{} sharpness {:.1f} below ingest.min_sharpness {:.1f}", ws_name, chk.sharpness, min_sharp);
    }
    sizes.insert({chk.width, chk.height});

    fs::copy_file(f, ws.images() / ws_name, fs::copy_options::overwrite_existing);
    name_map[ws_name] = orig;
    images.push_back({{"name", ws_name},
                      {"width", chk.width},
                      {"height", chk.height},
                      {"sharpness", chk.sharpness},
                      {"content_hash", HexU64(h)}});
    names.push_back(ws_name);
  }
  if (uniform) {
    FHR_CHECK_T(ValidationError, sizes.size() == 1,
                "images have " << sizes.size() << " different sizes but "
                               << "ingest.require_uniform_size=true");
  }
  if (sizes.size() > 1 && cfg.Get<bool>("camera.single_camera")) {
    FHR_THROW(ValidationError, "images have " << sizes.size() << " different sizes but camera.single_camera=true; "
                                              << "set camera.single_camera=false or remove odd-sized images");
  }

  WriteJsonAtomic(ws.name_map(), {{"workspace_to_original", name_map}});
  RestrictPermissions(ws.name_map());
  WriteJsonAtomic(ws.images_manifest(), {{"images", images}});

  IngestResult r;
  r.image_names = std::move(names);
  r.summary = {{"num_images", n},
               {"num_distinct_sizes", sizes.size()},
               {"num_below_sharpness", blurry},
               {"anonymized", anonymize}};
  spdlog::info("Ingested {} images ({} distinct size(s))", n, sizes.size());
  return r;
}

std::vector<std::string> LoadIngestedImageNames(const WorkspaceLayout& ws) {
  std::vector<std::string> names;
  const json j = ReadJsonFile(ws.images_manifest());
  for (const auto& e : j.at("images")) names.push_back(e.at("name").get<std::string>());
  return names;
}

// ---- Mask providers ----------------------------------------------------------

bool NoMaskProvider::Prepare(const MaskRequest&, json* summary) {
  if (summary) *summary = {{"method", "none"}};
  return false;
}

DirectoryMaskProvider::DirectoryMaskProvider(fs::path source_dir, fs::path name_map_file)
    : source_dir_(std::move(source_dir)), name_map_file_(std::move(name_map_file)) {}

bool DirectoryMaskProvider::Prepare(const MaskRequest& req, json* summary) {
  FHR_CHECK_T(ValidationError, fs::is_directory(source_dir_), "paths.masks is not a directory");
  const auto name_map = LoadNameMap(name_map_file_);
  fs::create_directories(req.mask_dir);
  for (const auto& name : req.image_names) {
    const auto it = name_map.find(name);
    const std::string orig = it != name_map.end() ? it->second : name;
    const fs::path m = source_dir_ / (orig + ".png");
    FHR_CHECK_T(ValidationError, fs::exists(m), "missing mask for " << name << " (expected <original name>.png)");
    fs::copy_file(m, req.mask_dir / (name + ".png"), fs::copy_options::overwrite_existing);
  }
  if (summary) *summary = {{"method", "directory"}, {"num_masks", req.image_names.size()}};
  return true;
}

CommandMaskProvider::CommandMaskProvider(std::vector<std::string> argv_template)
    : argv_template_(std::move(argv_template)) {
  FHR_CHECK_T(ConfigError, !argv_template_.empty() && fs::path(argv_template_[0]).is_absolute(),
              "masking.command[0] must be an absolute path to a local executable");
}

bool CommandMaskProvider::Prepare(const MaskRequest& req, json* summary) {
  fs::create_directories(req.mask_dir);
  for (const auto& name : req.image_names) {
    const fs::path img = req.image_dir / name;
    const fs::path mask = req.mask_dir / (name + ".png");
    std::vector<std::string> argv;
    for (std::string a : argv_template_) {
      for (const auto& [ph, val] : {std::pair<std::string, std::string>{"{image}", img.string()},
                                    std::pair<std::string, std::string>{"{mask}", mask.string()}}) {
        for (auto pos = a.find(ph); pos != std::string::npos; pos = a.find(ph)) a.replace(pos, ph.size(), val);
      }
      argv.push_back(a);
    }
    RunProcess(argv, req.mask_dir, req.log_dir / "masking.log");
    FHR_CHECK_T(StageError, fs::exists(mask), "masking command produced no mask for " << name);
  }
  if (summary) *summary = {{"method", "command"}, {"num_masks", req.image_names.size()}};
  return true;
}

}  // namespace fhr
