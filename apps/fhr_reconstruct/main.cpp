// fhr_reconstruct: Stage-1 head surface reconstruction pipeline runner.
//
// Usage:
//   fhr_reconstruct --config [profile.yaml --config] scan.yaml [--images DIR] [--workspace DIR]
//                   [--output DIR] [--scan-id ID] [--set key.path=value]...
//                   [--from STAGE] [--until STAGE] [--force STAGE[,STAGE...]]
//                   [--print-config] [--list-stages] [--check-gpu] [--version]
//
// Exit codes: 0 ok, 1 error, 2 finished but QA failed, 64 usage error.

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include "fhr/build_info.hpp"
#include "fhr/core/config.hpp"
#include "fhr/core/error.hpp"
#include "fhr/core/gpu.hpp"
#include "fhr/core/logging.hpp"
#include "fhr/pipeline/pipeline.hpp"
#include "fhr/pipeline/provenance.hpp"

namespace {

void PrintUsage() {
  std::cerr <<
      R"(fhr_reconstruct - metric multi-view head surface reconstruction (stage 1)

Required:
  --config FILE            YAML or JSON config (see configs/default.yaml). Repeatable:
                           files are layered in order, later ones win, e.g.
                           --config configs/cluster_l40s.yaml --config scan.yaml

Overrides (take precedence over the config file):
  --images DIR             input image folder           (paths.images)
  --workspace DIR          checkpointed work folder     (paths.workspace)
  --output DIR             deliverables folder          (paths.output)
  --scan-id ID             pseudonymous scan id         (scan_id)
  --set key.path=value     any config key; value parsed as JSON if possible

Stage control:
  --from STAGE             re-run from STAGE (inclusive), ignoring checkpoints
  --until STAGE            stop after STAGE
  --force S1[,S2...]       re-run the given stages (and everything downstream)
  --list-stages            print stage names and exit

Diagnostics:
  --print-config           print the resolved config and exit
  --check-gpu              print visible CUDA devices and exit
  --version                print version/provenance and exit

Exit codes: 0 ok, 1 error, 2 QA failed, 64 usage error.
)";
}

struct Args {
  std::vector<std::filesystem::path> config;
  std::vector<std::string> overrides;
  std::optional<std::string> from, until;
  std::vector<std::string> force;
  bool print_config = false;
  bool list_stages = false;
  bool check_gpu = false;
  bool version = false;
};

Args ParseArgs(int argc, char** argv) {
  Args a;
  auto need = [&](int& i, const std::string& flag) -> std::string {
    if (i + 1 >= argc) FHR_THROW(fhr::ConfigError, "missing value for " << flag);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string f = argv[i];
    if (f == "--config")
      a.config.emplace_back(need(i, f));
    else if (f == "--images")
      a.overrides.push_back("paths.images=" + nlohmann::json(need(i, f)).dump());
    else if (f == "--workspace")
      a.overrides.push_back("paths.workspace=" + nlohmann::json(need(i, f)).dump());
    else if (f == "--output")
      a.overrides.push_back("paths.output=" + nlohmann::json(need(i, f)).dump());
    else if (f == "--scan-id")
      a.overrides.push_back("scan_id=" + nlohmann::json(need(i, f)).dump());
    else if (f == "--set")
      a.overrides.push_back(need(i, f));
    else if (f == "--from")
      a.from = need(i, f);
    else if (f == "--until")
      a.until = need(i, f);
    else if (f == "--force") {
      std::stringstream ss(need(i, f));
      for (std::string s; std::getline(ss, s, ',');) a.force.push_back(s);
    } else if (f == "--print-config")
      a.print_config = true;
    else if (f == "--list-stages")
      a.list_stages = true;
    else if (f == "--check-gpu")
      a.check_gpu = true;
    else if (f == "--version")
      a.version = true;
    else if (f == "-h" || f == "--help") {
      PrintUsage();
      std::exit(fhr::kExitOk);
    } else
      FHR_THROW(fhr::ConfigError, "unknown argument '" << f << "'");
  }
  return a;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace fhr;
  Args args;
  try {
    args = ParseArgs(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n\n";
    PrintUsage();
    return kExitUsage;
  }

  if (args.version) {
    std::cout << CollectProvenance().dump(2) << "\n";
    return kExitOk;
  }
  if (args.list_stages) {
    for (Stage s : AllStages()) std::cout << StageName(s) << "\n";
    return kExitOk;
  }
  if (args.check_gpu) {
    const GpuInfo info = QueryGpus();
    std::cout << info.ToJson().dump(2) << "\n";
    try {
      CheckGpuRequirements(info, true, "-1");
    } catch (const GpuError& e) {
      std::cerr << e.what() << "\n";
      return kExitError;
    }
    return kExitOk;
  }
  if (args.config.empty()) {
    std::cerr << "error: --config is required\n\n";
    PrintUsage();
    return kExitUsage;
  }

  try {
    Config config = Config::Load(args.config, args.overrides);
    config.Validate();
    if (args.print_config) {
      std::cout << config.Json().dump(2) << "\n";
      return kExitOk;
    }

    SetPathRedaction(config.Get<bool>("logging.redact_paths"));
    InitLogging(config.Workspace() / "logs" / "pipeline.log", config.Get<std::string>("logging.level"));
    spdlog::info("fhr_reconstruct {} ({}) scan_id={}", build_info::kProjectVersion, build_info::kGitRevision,
                 config.Get<std::string>("scan_id"));

    RunOptions opt;
    if (args.from) opt.from = StageFromName(*args.from);
    if (args.until) opt.until = StageFromName(*args.until);
    for (const auto& s : args.force) opt.force.insert(StageFromName(s));

    WorkspaceLock lock(config.Workspace());
    Backends backends = CreateBackends(config);
    Pipeline pipeline(std::move(config), std::move(backends));
    const int rc = pipeline.Run(opt);
    spdlog::info("Finished with exit code {}", rc);
    return rc;
  } catch (const ConfigError& e) {
    std::cerr << "configuration error: " << e.what() << "\n";
    return kExitUsage;
  } catch (const std::exception& e) {
    // spdlog may not be initialised yet: print to stderr as well.
    std::cerr << "error: " << e.what() << "\n";
    if (spdlog::default_logger()) spdlog::error("{}", e.what());
    return kExitError;
  }
}
