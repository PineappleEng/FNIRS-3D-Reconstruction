#include <fstream>
#include <iterator>

#include <gtest/gtest.h>

#include "fhr/io/colmap_text_io.hpp"
#include "fhr/io/image_metadata.hpp"
#include "fhr/io/ply_io.hpp"

#include "test_utils.hpp"

using namespace fhr;
using namespace fhr::test;
namespace fs = std::filesystem;

TEST(ColmapTextIo, RoundTrip) {
  SparseModel m = MakeRingScene(10);
  AddSpherePoints(m, 60);
  const auto dir = TempDir("colmap_txt");
  WriteColmapTextModel(m, dir);
  ASSERT_TRUE(HasColmapTextModel(dir));
  const SparseModel r = ReadColmapTextModel(dir);
  ASSERT_EQ(r.images.size(), m.images.size());
  ASSERT_EQ(r.points3d.size(), m.points3d.size());
  EXPECT_EQ(r.NumObservations(), m.NumObservations());
  for (const auto& [id, img] : m.images) {
    EXPECT_EQ(r.images.at(id).name, img.name);
    EXPECT_TRUE(r.images.at(id).cam_from_world.ToMatrix4().isApprox(img.cam_from_world.ToMatrix4(), 1e-12));
  }
  EXPECT_NEAR(r.ComputeMeanReprojectionError(), 0.0, 1e-6);
}

TEST(ColmapTextIo, ParsesColmapWrittenFile) {
  const auto dir = TempDir("colmap_txt2");
  std::ofstream(dir / "cameras.txt") << "# Camera list\n1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n";
  std::ofstream(dir / "images.txt") << "# Image list\n1 1 0 0 0 0 0 0 1 a.jpg\n10 20 -1 30 40 0\n"
                                       "2 1 0 0 0 1 0 0 1 b.jpg\n\n";
  std::ofstream(dir / "points3D.txt") << "0 0 0 5 255 0 0 0.5 1 0\n";
  const SparseModel m = ReadColmapTextModel(dir);
  EXPECT_EQ(m.images.size(), 2u);
  EXPECT_EQ(m.images.at(1).points2d.size(), 2u);
  EXPECT_TRUE(m.images.at(2).points2d.empty());
  EXPECT_EQ(m.points3d.at(0).track.size(), 1u);
}

TEST(PlyIo, MeshRoundTripBinaryAndAscii) {
  TriangleMesh m;
  m.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  m.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
  m.colors = {{{255, 0, 0}}, {{0, 255, 0}}, {{0, 0, 255}}, {{9, 9, 9}}};
  m.faces = {{0, 1, 2}, {0, 1, 3}};
  const auto dir = TempDir("ply");
  WritePly(dir / "m.ply", m);
  const TriangleMesh r = ReadPly(dir / "m.ply");
  ASSERT_EQ(r.vertices.size(), 4u);
  ASSERT_EQ(r.faces.size(), 2u);
  EXPECT_TRUE(r.HasNormals());
  EXPECT_EQ(r.colors[3][0], 9);
  EXPECT_TRUE(r.vertices[3].isApprox(m.vertices[3]));

  std::ofstream(dir / "a.ply") << "ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
                                  "property float z\nproperty float confidence\nelement face 1\n"
                                  "property list uchar int vertex_indices\nend_header\n0 0 0 1\n1 0 0 1\n1 1 0 1\n"
                                  "0 1 0 1\n4 0 1 2 3\n";
  const TriangleMesh a = ReadPly(dir / "a.ply");
  EXPECT_EQ(a.faces.size(), 2u);  // quad fan-triangulated
  WriteObj(dir / "m.obj", m);
  EXPECT_TRUE(fs::exists(dir / "m.obj"));
}

namespace {
std::vector<unsigned char> ReadBytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
bool Contains(const std::vector<unsigned char>& d, const std::string& s) {
  return std::search(d.begin(), d.end(), s.begin(), s.end()) != d.end();
}
}  // namespace

TEST(ImageMetadata, StripsJpegExifLosslessly) {
  const auto dir = TempDir("exif");
  // SOI, APP0 JFIF, APP1 Exif (with fake GPS), COM, SOF0 (w=640,h=480), SOS + data, EOI.
  std::vector<unsigned char> j = {0xFF, 0xD8};
  auto seg = [&](unsigned char m, const std::string& payload) {
    j.push_back(0xFF);
    j.push_back(m);
    const auto len = static_cast<unsigned>(payload.size() + 2);
    j.push_back(static_cast<unsigned char>(len >> 8));
    j.push_back(static_cast<unsigned char>(len & 0xFF));
    j.insert(j.end(), payload.begin(), payload.end());
  };
  seg(0xE0, std::string("JFIF\0\x01\x01\0\0\x01\0\x01\0\0", 14));
  seg(0xE1, std::string("Exif\0\0GPSLatitude=PATIENT_HOME", 30));
  seg(0xFE, "John Doe MRN 12345");
  seg(0xC0, std::string("\x08\x01\xE0\x02\x80\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01", 15));
  const std::string scan = "\x0C\x03\x01\x00\x02\x11\x03\x11\x00\x3F\x00";
  seg(0xDA, scan);
  const std::vector<unsigned char> entropy = {0x12, 0x34, 0xFF, 0x00, 0x56};
  j.insert(j.end(), entropy.begin(), entropy.end());
  j.push_back(0xFF);
  j.push_back(0xD9);
  {
    std::ofstream out(dir / "in.jpg", std::ios::binary);
    out.write(reinterpret_cast<const char*>(j.data()), static_cast<std::streamsize>(j.size()));
  }
  const auto hdr = ReadImageHeader(dir / "in.jpg");
  ASSERT_TRUE(hdr.has_value());
  EXPECT_EQ(hdr->width, 640);
  EXPECT_EQ(hdr->height, 480);

  EXPECT_EQ(StripImageMetadata(dir / "in.jpg", dir / "out.jpg"), StripResult::kStripped);
  const auto out = ReadBytes(dir / "out.jpg");
  EXPECT_FALSE(Contains(out, "GPSLatitude"));
  EXPECT_FALSE(Contains(out, "MRN"));
  EXPECT_TRUE(Contains(out, "JFIF"));
  // Entropy-coded data and EOI preserved byte-for-byte.
  EXPECT_TRUE(std::equal(out.end() - 7, out.end() - 2, entropy.begin()));
  EXPECT_EQ(StripImageMetadata(dir / "out.jpg", dir / "out2.jpg"), StripResult::kUnchanged);
}

TEST(ImageMetadata, StripsPngTextChunks) {
  const auto dir = TempDir("png");
  WriteFakePng(dir / "a.png", 64, 32, "Patient: Jane Roe");
  const auto hdr = ReadImageHeader(dir / "a.png");
  ASSERT_TRUE(hdr.has_value());
  EXPECT_EQ(hdr->width, 64);
  EXPECT_EQ(StripImageMetadata(dir / "a.png", dir / "a.png"), StripResult::kStripped);
  const auto d = ReadBytes(dir / "a.png");
  EXPECT_FALSE(Contains(d, "Jane"));
  EXPECT_TRUE(Contains(d, "IHDR"));
  EXPECT_TRUE(Contains(d, "IEND"));
}
