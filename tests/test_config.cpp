#include <fstream>

#include <gtest/gtest.h>

#include "fhr/core/config.hpp"

#include "test_utils.hpp"

using namespace fhr;
using nlohmann::json;

namespace {
Config Valid(std::vector<std::string> extra = {}) {
  std::vector<std::string> o = {"scan_id=\"S001\"", "paths.images=\"/tmp/in\"", "paths.workspace=\"/tmp/ws\"",
                                "scale.method=\"none\""};
  o.insert(o.end(), extra.begin(), extra.end());
  return Config::FromJson(json::object(), o);
}
}  // namespace

TEST(Config, DefaultsAndOverrides) {
  Config c = Valid({"dense.max_image_size=1600", "matching.strategy=sequential", "features.use_gpu=false"});
  EXPECT_EQ(c.Get<int>("dense.max_image_size"), 1600);
  EXPECT_EQ(c.Get<std::string>("matching.strategy"), "sequential");  // bare string accepted
  EXPECT_FALSE(c.Get<bool>("features.use_gpu"));
  EXPECT_NO_THROW(c.Validate());
  EXPECT_EQ(c.OutputDir(), std::filesystem::path("/tmp/ws/output"));
}

TEST(Config, RejectsUnknownKeysAndBadTypes) {
  EXPECT_THROW(Valid({"dense.max_imag_size=10"}), ConfigError);
  EXPECT_THROW(Valid({"dense.max_image_size=\"big\""}), ConfigError);
  EXPECT_THROW(Valid({"dense.max_image_size=1.5"}), ConfigError);  // int expected
  EXPECT_THROW(Config::FromJson({{"denseX", 1}}), ConfigError);
  EXPECT_NO_THROW(Valid({"scale.max_relative_uncertainty=1"}));  // int into float ok
}

TEST(Config, SemanticValidation) {
  EXPECT_THROW(Valid({"scan_id=\"John Doe\""}).Validate(), ConfigError);  // spaces: likely a name
  EXPECT_THROW(Valid({"paths.vocab_tree=\"https://example.org/vt.bin\""}).Validate(), ConfigError);
  EXPECT_THROW(Valid({"scale.method=\"marker\""}).Validate(), ConfigError);  // no markers configured
  EXPECT_THROW(Valid({"masking.method=\"directory\""}).Validate(), ConfigError);
  EXPECT_THROW(Valid({"ingest.min_images=1"}).Validate(), ConfigError);
}

TEST(Config, FreeFormObjectsAndArrays) {
  Config c = Valid({"scale.rig.camera_centers_mm={\"cam0\":[0,0,0],\"cam1\":[100,0,0]}",
                    "scale.marker.aruco_markers=[{\"id\":3,\"size_mm\":40}]"});
  EXPECT_EQ(c.Section("scale.rig.camera_centers_mm").size(), 2u);
  EXPECT_EQ(c.Section("scale.marker.aruco_markers").size(), 1u);
}

TEST(Config, FingerprintTracksSections) {
  const Config a = Valid();
  const Config b = Valid({"dense.window_radius=7"});
  EXPECT_EQ(a.Fingerprint({"features"}), b.Fingerprint({"features"}));
  EXPECT_NE(a.Fingerprint({"dense"}), b.Fingerprint({"dense"}));
}

#ifdef FHR_HAVE_YAML
TEST(Config, YamlScalarsAndQuoting) {
  const json j = YamlToJson("a: 1\nb: 2.5\nc: true\nd: '123'\ne: hello\nf: [1, 2]\ng: ~\n");
  EXPECT_TRUE(j["a"].is_number_integer());
  EXPECT_TRUE(j["b"].is_number_float());
  EXPECT_TRUE(j["c"].is_boolean());
  EXPECT_TRUE(j["d"].is_string());
  EXPECT_EQ(j["e"], "hello");
  EXPECT_EQ(j["f"].size(), 2u);
  EXPECT_TRUE(j["g"].is_null());
}

TEST(Config, ShippedDefaultYamlMatchesBuiltInDefaults) {
  std::ifstream in(std::string(FHR_SOURCE_DIR) + "/configs/default.yaml");
  ASSERT_TRUE(in.good());
  std::stringstream ss;
  ss << in.rdbuf();
  json y = YamlToJson(ss.str());
  json d = Config::DefaultConfig();
  EXPECT_EQ(y, d) << "configs/default.yaml is out of sync with DefaultConfig():\n" << json::diff(d, y).dump(2);
}

TEST(Config, ExampleConfigsLoad) {
  for (const char* f : {"/configs/example_charuco.yaml", "/configs/example_rig.yaml", "/configs/example_manual.yaml"}) {
    Config c = Config::Load(std::string(FHR_SOURCE_DIR) + f);
    EXPECT_NO_THROW(c.Validate()) << f;
  }
}
#endif
