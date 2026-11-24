#include <fstream>

#include <gtest/gtest.h>

#include "fhr/core/checkpoint.hpp"
#include "fhr/core/error.hpp"

#include "test_utils.hpp"

using namespace fhr;

TEST(Checkpoint, LifecycleAndResume) {
  const auto ws = test::TempDir("ckpt");
  {
    StageManifest m(ws);
    m.Load();
    EXPECT_FALSE(m.IsComplete("sfm", "abc"));
    m.MarkRunning("sfm", "abc");
    std::ofstream(ws / "out.txt") << "x";
    m.MarkDone("sfm", {"out.txt"}, {{"n", 3}});
    EXPECT_TRUE(m.IsComplete("sfm", "abc"));
    EXPECT_FALSE(m.IsComplete("sfm", "other"));  // config changed
    m.MarkRunning("dense", "d1");                // simulated crash: never marked done
  }
  StageManifest m2(ws);
  m2.Load();  // "new job"
  EXPECT_TRUE(m2.IsComplete("sfm", "abc"));
  EXPECT_EQ(m2.Get("sfm")->summary["n"], 3);
  EXPECT_FALSE(m2.IsComplete("dense", "d1"));
  EXPECT_EQ(m2.Get("dense")->status, StageStatus::kRunning);

  std::filesystem::remove(ws / "out.txt");  // outputs deleted -> not complete
  EXPECT_FALSE(m2.IsComplete("sfm", "abc"));

  m2.MarkRunning("mesh", "m");
  EXPECT_THROW(m2.MarkDone("mesh", {"missing.ply"}, {}), StageError);
  m2.MarkFailed("mesh", "boom");
  StageManifest m3(ws);
  m3.Load();
  EXPECT_EQ(m3.Get("mesh")->status, StageStatus::kFailed);
  EXPECT_EQ(m3.Get("mesh")->error, "boom");
  EXPECT_EQ(m3.Get("mesh")->attempts, 1);
}

TEST(Checkpoint, WorkspaceLockIsExclusive) {
  const auto ws = test::TempDir("lock");
  WorkspaceLock a(ws);
  EXPECT_THROW(WorkspaceLock b(ws), IoError);
}
