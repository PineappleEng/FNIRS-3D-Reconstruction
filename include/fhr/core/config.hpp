#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "fhr/core/error.hpp"

namespace fhr {

/// Pipeline configuration.
///
/// The single source of truth for defaults is DefaultConfig() (see
/// src/core/config.cpp and configs/default.yaml, which mirrors it). Loading
/// deep-merges a user file (JSON, or YAML when built with yaml-cpp) and then
/// `--set a.b.c=value` CLI overrides over the defaults. Unknown keys and type
/// mismatches are hard errors (typos must not silently fall back to defaults).
///
/// The resolved configuration is written to <workspace>/run_config.json and
/// each stage fingerprints its relevant sections for checkpoint invalidation.
class Config {
 public:
  Config();  // defaults only
  static nlohmann::json DefaultConfig();

  /// Load from file (".json", ".yaml", ".yml") and apply overrides.
  static Config Load(const std::filesystem::path& file, const std::vector<std::string>& overrides = {});
  /// Layered load: files are merged in order onto the defaults (a later file
  /// overrides an earlier one, key by key; arrays are replaced whole), then
  /// the overrides are applied. E.g. {configs/cluster_l40s.yaml, scan.yaml}.
  static Config Load(const std::vector<std::filesystem::path>& files, const std::vector<std::string>& overrides = {});
  static Config FromJson(const nlohmann::json& user, const std::vector<std::string>& overrides = {});

  /// Apply a single "dotted.key=value" override. The value is parsed as JSON
  /// when possible (numbers, bools, arrays, quoted strings), else as a string.
  void ApplyOverride(const std::string& assignment);

  /// Semantic validation (ranges, enums, required paths). Throws ConfigError.
  void Validate() const;

  [[nodiscard]] const nlohmann::json& Json() const { return j_; }
  [[nodiscard]] const nlohmann::json& Section(const std::string& dotted) const;

  template <typename T>
  [[nodiscard]] T Get(const std::string& dotted) const {
    const nlohmann::json& v = Section(dotted);
    try {
      return v.get<T>();
    } catch (const nlohmann::json::exception& e) {
      FHR_THROW(ConfigError, "config key '" << dotted << "' has wrong type: " << e.what());
    }
  }

  [[nodiscard]] std::filesystem::path Workspace() const;
  [[nodiscard]] std::filesystem::path OutputDir() const;
  [[nodiscard]] std::filesystem::path ImageDir() const;

  /// Stable hash of the given sections (for checkpoint invalidation).
  [[nodiscard]] std::string Fingerprint(const std::vector<std::string>& sections) const;

 private:
  explicit Config(nlohmann::json j) : j_(std::move(j)) {}
  nlohmann::json j_;
};

/// Deep merge `patch` into `base`, rejecting keys not present in `base`
/// (except below keys whose default value is an array or an empty object,
/// which are free-form). `path` is used for error messages.
void MergeChecked(nlohmann::json& base, const nlohmann::json& patch, const std::string& path = "");

/// Parse YAML text into JSON (requires FHR_HAVE_YAML; throws otherwise).
nlohmann::json YamlToJson(const std::string& yaml_text);

}  // namespace fhr
