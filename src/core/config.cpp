#include "fhr/core/config.hpp"

#include <fstream>
#include <regex>
#include <sstream>

#include "fhr/io/file_utils.hpp"

#ifdef FHR_HAVE_YAML
#include <yaml-cpp/yaml.h>
#endif

namespace fhr {

namespace fs = std::filesystem;
using nlohmann::json;

// Keep in sync with configs/default.yaml (tests/test_config.cpp checks this).
static const char* kDefaultConfig = R"json(
{
  "scan_id": "",
  "paths": {
    "images": "",
    "workspace": "",
    "output": "",
    "masks": "",
    "vocab_tree": ""
  },
  "logging": { "level": "info", "redact_paths": true },
  "gpu": { "require": true, "device_index": "-1" },
  "privacy": {
    "anonymize_filenames": true,
    "strip_image_metadata": true
  },
  "ingest": {
    "min_images": 20,
    "max_images": 200,
    "extensions": [".jpg", ".jpeg", ".png", ".tif", ".tiff"],
    "reject_duplicates": true,
    "min_sharpness": 0.0,
    "require_uniform_size": false
  },
  "masking": {
    "method": "none",
    "command": []
  },
  "camera": {
    "model": "OPENCV",
    "single_camera": true,
    "initial_params": "",
    "default_focal_length_factor": 1.2
  },
  "features": {
    "backend": "colmap",
    "use_gpu": true,
    "max_image_size": 3200,
    "max_num_features": 16384,
    "first_octave": -1,
    "estimate_affine_shape": false,
    "domain_size_pooling": false,
    "num_threads": -1
  },
  "matching": {
    "backend": "colmap",
    "strategy": "auto",
    "exhaustive_max_images": 120,
    "sequential_overlap": 15,
    "vocab_tree_num_images": 50,
    "use_gpu": true,
    "guided_matching": true,
    "max_ratio": 0.8,
    "max_num_matches": 16384,
    "num_threads": -1
  },
  "sfm": {
    "backend": "colmap",
    "min_num_matches": 15,
    "min_model_size": 10,
    "multiple_models": false,
    "ba_refine_focal_length": true,
    "ba_refine_principal_point": false,
    "ba_refine_extra_params": true,
    "num_threads": -1
  },
  "align": {
    "method": "camera_up",
    "level_tolerance_deg": 5.0,
    "max_plane_eigen_ratio": 0.25,
    "max_disagreement_deg": 20.0
  },
  "scale": {
    "method": "marker",
    "max_relative_uncertainty": 0.002,
    "min_measurements": 2,
    "outlier_k_sigma": 3.0,
    "triangulation": {
      "min_views": 3,
      "min_angle_deg": 3.0,
      "max_reprojection_error_px": 2.0
    },
    "marker": {
      "dictionary": "DICT_4X4_50",
      "aruco_markers": [],
      "charuco_boards": [],
      "scale_bars": [],
      "ransac_threshold_mm": 1.0,
      "ransac_iterations": 500,
      "bootstrap_samples": 200
    },
    "rig": {
      "image_regex": "^([^_]+)_([0-9]+)\\.[A-Za-z]+$",
      "baselines": [],
      "camera_centers_mm": {}
    },
    "manual": {
      "distances": []
    }
  },
  "undistort": {
    "max_image_size": -1,
    "blank_pixels": 0.0
  },
  "dense": {
    "backend": "colmap",
    "use_gpu": true,
    "max_image_size": 2400,
    "window_radius": 5,
    "num_iterations": 5,
    "num_src_images": 20,
    "geom_consistency": true,
    "filter": true,
    "fusion_min_num_pixels": 5,
    "fusion_max_reproj_error": 2.0,
    "fusion_max_depth_error": 0.01,
    "fusion_max_normal_error": 10.0,
    "openmvs": {
      "bin_dir": "/opt/openmvs/bin",
      "resolution_level": 1,
      "number_views": 8,
      "extra_args": []
    }
  },
  "mesh": {
    "backend": "colmap_poisson",
    "poisson_depth": 11,
    "poisson_trim": 7.0,
    "keep_largest_component": true,
    "min_component_fraction": 0.01,
    "crop_radius_factor": 0.0,
    "texture": true,
    "texture_decimate": 0.5,
    "openmvs_refine": true
  },
  "export": {
    "mesh_formats": ["ply", "obj"],
    "colmap_text": true,
    "colmap_binary": true,
    "undistorted_images": true
  },
  "qa": {
    "min_registered_fraction": 0.9,
    "max_mean_reprojection_error_px": 1.0,
    "min_sparse_points": 2000,
    "min_dense_points": 100000,
    "min_mesh_faces": 20000,
    "require_metric_scale": true,
    "require_watertight": false
  }
}
)json";

json Config::DefaultConfig() {
  return json::parse(kDefaultConfig);
}

Config::Config() : j_(DefaultConfig()) {}

void MergeChecked(json& base, const json& patch, const std::string& path) {
  if (!patch.is_object()) {
    FHR_THROW(ConfigError, "config section '" << (path.empty() ? "<root>" : path) << "' must be an object");
  }
  for (auto it = patch.begin(); it != patch.end(); ++it) {
    const std::string key_path = path.empty() ? it.key() : path + "." + it.key();
    if (!base.contains(it.key())) {
      // Free-form object (e.g. scale.rig.camera_centers_mm): accept new keys.
      if (base.is_object() && base.empty() && !path.empty()) {
        base[it.key()] = it.value();
        continue;
      }
      FHR_THROW(ConfigError, "unknown config key '" << key_path << "'");
    }
    json& dst = base[it.key()];
    const json& src = it.value();
    if (dst.is_object() && !dst.empty()) {
      MergeChecked(dst, src, key_path);
      continue;
    }
    // Type check (numbers are interchangeable int/float; null clears strings).
    const bool both_numbers = dst.is_number() && src.is_number();
    const bool ok = both_numbers || dst.type() == src.type() || (dst.is_object() && src.is_object());
    if (!ok) {
      FHR_THROW(ConfigError,
                "config key '" << key_path << "' expects " << dst.type_name() << ", got " << src.type_name());
    }
    if (both_numbers && dst.is_number_integer() && !src.is_number_integer()) {
      FHR_THROW(ConfigError, "config key '" << key_path << "' expects an integer");
    }
    dst = src;
  }
}

#ifdef FHR_HAVE_YAML
namespace {
json YamlNodeToJson(const YAML::Node& n) {
  switch (n.Type()) {
    case YAML::NodeType::Null:
    case YAML::NodeType::Undefined:
      return nullptr;
    case YAML::NodeType::Sequence: {
      json arr = json::array();
      for (const auto& e : n) {
        arr.push_back(YamlNodeToJson(e));
      }
      return arr;
    }
    case YAML::NodeType::Map: {
      json obj = json::object();
      for (const auto& kv : n) {
        obj[kv.first.as<std::string>()] = YamlNodeToJson(kv.second);
      }
      return obj;
    }
    case YAML::NodeType::Scalar: {
      const std::string s = n.Scalar();
      if (n.Tag() == "!") {  // explicitly quoted -> always a string
        return s;
      }
      if (s == "true" || s == "True" || s == "TRUE") return true;
      if (s == "false" || s == "False" || s == "FALSE") return false;
      if (s == "null" || s == "~") return nullptr;
      static const std::regex kInt(R"(^[-+]?[0-9]+$)");
      static const std::regex kFloat(R"(^[-+]?([0-9]*\.[0-9]+|[0-9]+\.?[0-9]*)([eE][-+]?[0-9]+)?$)");
      if (std::regex_match(s, kInt)) return std::stoll(s);
      if (std::regex_match(s, kFloat)) return std::stod(s);
      return s;
    }
  }
  return nullptr;
}
}  // namespace

json YamlToJson(const std::string& yaml_text) {
  try {
    return YamlNodeToJson(YAML::Load(yaml_text));
  } catch (const YAML::Exception& e) {
    FHR_THROW(ConfigError, "invalid YAML: " << e.what());
  }
}
#else
json YamlToJson(const std::string& /*yaml_text*/) {
  FHR_THROW(ConfigError, "this build has no YAML support (rebuild with FHR_WITH_YAML=ON) - use a .json config");
}
#endif

Config Config::FromJson(const json& user, const std::vector<std::string>& overrides) {
  json merged = DefaultConfig();
  if (!user.is_null()) {
    MergeChecked(merged, user);
  }
  Config cfg(std::move(merged));
  for (const auto& o : overrides) {
    cfg.ApplyOverride(o);
  }
  return cfg;
}

namespace {
json ReadConfigFile(const fs::path& file) {
  std::ifstream in(file);
  FHR_CHECK_T(ConfigError, in.good(), "cannot open config file " << file.filename().string());
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string ext = LowerExtension(file);
  json user;
  if (ext == ".yaml" || ext == ".yml") {
    user = YamlToJson(ss.str());
  } else if (ext == ".json") {
    try {
      user = json::parse(ss.str());
    } catch (const json::exception& e) {
      FHR_THROW(ConfigError, "invalid JSON config: " << e.what());
    }
  } else {
    FHR_THROW(ConfigError, "config must be .json, .yaml or .yml");
  }
  return user;
}
}  // namespace

Config Config::Load(const fs::path& file, const std::vector<std::string>& overrides) {
  return FromJson(ReadConfigFile(file), overrides);
}

Config Config::Load(const std::vector<fs::path>& files, const std::vector<std::string>& overrides) {
  json merged = DefaultConfig();
  for (const auto& f : files) {
    const json layer = ReadConfigFile(f);
    if (layer.is_null()) continue;  // empty file
    try {
      MergeChecked(merged, layer);
    } catch (const ConfigError& e) {
      FHR_THROW(ConfigError, f.filename().string() << ": " << e.what());
    }
  }
  Config cfg(std::move(merged));
  for (const auto& o : overrides) cfg.ApplyOverride(o);
  return cfg;
}

void Config::ApplyOverride(const std::string& assignment) {
  const auto eq = assignment.find('=');
  FHR_CHECK_T(ConfigError, eq != std::string::npos && eq > 0,
              "override must be key.path=value, got '" << assignment << "'");
  const std::string key = assignment.substr(0, eq);
  const std::string raw = assignment.substr(eq + 1);
  json value;
  try {
    value = json::parse(raw);
  } catch (const json::exception&) {
    value = raw;  // bare string
  }
  // Build nested patch {"a":{"b":{"c":value}}}
  json patch = value;
  std::vector<std::string> parts;
  std::stringstream ks(key);
  for (std::string p; std::getline(ks, p, '.');) {
    FHR_CHECK_T(ConfigError, !p.empty(), "empty path component in override '" << key << "'");
    parts.push_back(p);
  }
  for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
    json wrapped = json::object();
    wrapped[*it] = std::move(patch);
    patch = std::move(wrapped);
  }
  // A string override for a numeric/bool key may have been typed unquoted but
  // unparsable; MergeChecked will report the type mismatch.
  MergeChecked(j_, patch);
}

const json& Config::Section(const std::string& dotted) const {
  const json* cur = &j_;
  std::stringstream ks(dotted);
  for (std::string p; std::getline(ks, p, '.');) {
    if (!cur->is_object() || !cur->contains(p)) {
      FHR_THROW(ConfigError, "missing config key '" << dotted << "'");
    }
    cur = &(*cur)[p];
  }
  return *cur;
}

fs::path Config::Workspace() const {
  return fs::path(Get<std::string>("paths.workspace"));
}
fs::path Config::ImageDir() const {
  return fs::path(Get<std::string>("paths.images"));
}
fs::path Config::OutputDir() const {
  const auto out = Get<std::string>("paths.output");
  return out.empty() ? Workspace() / "output" : fs::path(out);
}

std::string Config::Fingerprint(const std::vector<std::string>& sections) const {
  json sub = json::object();
  for (const auto& s : sections) {
    sub[s] = Section(s);
  }
  // nlohmann::json objects are std::map-backed => dump() is key-sorted and stable.
  return HexU64(Fnv1a64(sub.dump()));
}

namespace {
void CheckEnum(const Config& c, const std::string& key, const std::vector<std::string>& allowed) {
  const auto v = c.Get<std::string>(key);
  for (const auto& a : allowed) {
    if (v == a) return;
  }
  std::ostringstream os;
  for (const auto& a : allowed) os << a << " ";
  FHR_THROW(ConfigError, "config '" << key << "'='" << v << "' not in {" << os.str() << "}");
}

void CheckRange(const Config& c, const std::string& key, double lo, double hi) {
  const auto v = c.Get<double>(key);
  FHR_CHECK_T(ConfigError, v >= lo && v <= hi,
              "config '" << key << "'=" << v << " outside [" << lo << ", " << hi << "]");
}

bool LooksLikeUrl(const std::string& s) {
  return s.find("://") != std::string::npos || s.rfind("http", 0) == 0 || s.find(';') != std::string::npos;
}
}  // namespace

void Config::Validate() const {
  // Pseudonymous scan id: used in file names and logs, so restrict charset.
  const auto scan_id = Get<std::string>("scan_id");
  static const std::regex kSafeId(R"(^[A-Za-z0-9_-]{1,64}$)");
  FHR_CHECK_T(ConfigError, std::regex_match(scan_id, kSafeId),
              "scan_id must be a pseudonymous id matching [A-Za-z0-9_-]{1,64} (never a patient name or MRN)");
  FHR_CHECK_T(ConfigError, !Get<std::string>("paths.images").empty(), "paths.images is required");
  FHR_CHECK_T(ConfigError, !Get<std::string>("paths.workspace").empty(), "paths.workspace is required");

  // No network: COLMAP accepts "<url>;<name>;<sha256>" URIs for the vocab tree
  // and will download them; we only accept local files.
  const auto vocab = Get<std::string>("paths.vocab_tree");
  FHR_CHECK_T(ConfigError, !LooksLikeUrl(vocab),
              "paths.vocab_tree must be a local file path (network access is disabled)");

  CheckEnum(*this, "logging.level", {"trace", "debug", "info", "warn", "error"});
  CheckEnum(*this, "masking.method", {"none", "directory", "command"});
  CheckEnum(*this, "camera.model", {"SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV"});
  CheckEnum(*this, "features.backend", {"colmap"});
  CheckEnum(*this, "matching.backend", {"colmap"});
  CheckEnum(*this, "matching.strategy", {"auto", "exhaustive", "sequential", "vocab_tree"});
  CheckEnum(*this, "sfm.backend", {"colmap"});
  CheckEnum(*this, "scale.method", {"marker", "rig", "manual", "none"});
  CheckEnum(*this, "dense.backend", {"colmap", "openmvs"});
  CheckEnum(*this, "mesh.backend", {"colmap_poisson", "openmvs"});
  CheckEnum(*this, "align.method", {"camera_up", "none"});
  CheckRange(*this, "align.max_plane_eigen_ratio", 0.0, 1.0);
  CheckRange(*this, "align.level_tolerance_deg", 0.5, 30.0);
  CheckRange(*this, "align.max_disagreement_deg", 0.0, 90.0);

  const auto min_images = Get<int>("ingest.min_images");
  const auto max_images = Get<int>("ingest.max_images");
  FHR_CHECK_T(ConfigError, min_images >= 2 && max_images >= min_images, "ingest.min_images/max_images invalid");
  CheckRange(*this, "scale.max_relative_uncertainty", 0.0, 1.0);
  CheckRange(*this, "scale.outlier_k_sigma", 0.5, 100.0);
  CheckRange(*this, "matching.max_ratio", 0.1, 1.0);
  CheckRange(*this, "undistort.blank_pixels", 0.0, 1.0);
  CheckRange(*this, "mesh.poisson_depth", 5, 16);
  CheckRange(*this, "mesh.texture_decimate", 0.01, 1.0);
  CheckRange(*this, "dense.num_src_images", 1, 100);
  CheckRange(*this, "qa.min_registered_fraction", 0.0, 1.0);

  if (Get<std::string>("matching.strategy") == "vocab_tree") {
    FHR_CHECK_T(ConfigError, !vocab.empty() && fs::exists(vocab),
                "matching.strategy=vocab_tree requires an existing local paths.vocab_tree file");
  }
  if (Get<std::string>("masking.method") == "directory") {
    FHR_CHECK_T(ConfigError, !Get<std::string>("paths.masks").empty(), "masking.method=directory requires paths.masks");
  }
  if (Get<std::string>("masking.method") == "command") {
    FHR_CHECK_T(ConfigError, !Section("masking.command").empty(),
                "masking.method=command requires masking.command argv");
  }

  const auto method = Get<std::string>("scale.method");
  if (method == "marker") {
    const bool any = !Section("scale.marker.aruco_markers").empty() ||
                     !Section("scale.marker.charuco_boards").empty() || !Section("scale.marker.scale_bars").empty();
    FHR_CHECK_T(ConfigError, any,
                "scale.method=marker requires at least one of scale.marker.{aruco_markers,charuco_boards,scale_bars}");
  } else if (method == "rig") {
    FHR_CHECK_T(ConfigError, !Section("scale.rig.baselines").empty() || !Section("scale.rig.camera_centers_mm").empty(),
                "scale.method=rig requires scale.rig.baselines or scale.rig.camera_centers_mm");
  } else if (method == "manual") {
    FHR_CHECK_T(ConfigError, !Section("scale.manual.distances").empty(), "scale.method=manual requires distances");
  }
}

}  // namespace fhr
