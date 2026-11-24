#pragma once

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

namespace fhr {

enum class MatchingStrategy { kExhaustive, kSequential, kVocabTree };

struct MatchingRequest {
  std::filesystem::path database_path;
  MatchingStrategy strategy = MatchingStrategy::kExhaustive;
  std::size_t num_images = 0;
};

/// Pairwise feature matching + two-view geometric verification.
class IMatcher {
 public:
  virtual ~IMatcher() = default;
  [[nodiscard]] virtual std::string Name() const = 0;
  virtual nlohmann::json Match(const MatchingRequest& request) = 0;
};

/// "auto": exhaustive up to `exhaustive_max_images`, else vocab tree if a local
/// vocabulary is configured, else sequential (assumes capture order in names).
MatchingStrategy ResolveMatchingStrategy(const std::string& configured, std::size_t num_images,
                                         std::size_t exhaustive_max_images, bool have_vocab_tree);

}  // namespace fhr
