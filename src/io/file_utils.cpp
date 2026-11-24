#include "fhr/io/file_utils.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <iomanip>
#include <sstream>

#include <nlohmann/json.hpp>

#include "fhr/core/error.hpp"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#include <unistd.h>
#define FHR_POSIX 1
#endif

namespace fhr {

namespace fs = std::filesystem;

AtomicTextWriter::AtomicTextWriter(fs::path path) : path_(std::move(path)) {
  if (path_.has_parent_path()) {
    fs::create_directories(path_.parent_path());
  }
#ifdef FHR_POSIX
  const auto pid = static_cast<long>(::getpid());
#else
  const long pid = 0;
#endif
  tmp_ = path_;
  tmp_ += ".tmp." + std::to_string(pid);
  out_.open(tmp_, std::ios::out | std::ios::trunc);
  FHR_CHECK_T(IoError, out_.good(), "cannot open for writing: " << path_.filename().string());
}

AtomicTextWriter::~AtomicTextWriter() {
  if (!committed_) {
    out_.close();
    std::error_code ec;
    fs::remove(tmp_, ec);
  }
}

void AtomicTextWriter::Commit() {
  out_.flush();
  FHR_CHECK_T(IoError, out_.good(), "write failed: " << path_.filename().string());
  out_.close();
  fs::rename(tmp_, path_);  // atomic on POSIX within one filesystem
  committed_ = true;
}

void WriteJsonAtomic(const fs::path& path, const nlohmann::json& j, int indent) {
  AtomicTextWriter w(path);
  w.stream() << j.dump(indent) << "\n";
  w.Commit();
}

void WriteTextAtomic(const fs::path& path, const std::string& text) {
  AtomicTextWriter w(path);
  w.stream() << text;
  w.Commit();
}

nlohmann::json ReadJsonFile(const fs::path& path) {
  std::ifstream in(path);
  FHR_CHECK_T(IoError, in.good(), "cannot open " << path.filename().string());
  try {
    return nlohmann::json::parse(in);
  } catch (const nlohmann::json::exception& e) {
    FHR_THROW(IoError, "invalid JSON in " << path.filename().string() << ": " << e.what());
  }
}

std::uint64_t Fnv1a64(const void* data, std::size_t size, std::uint64_t seed) {
  const auto* p = static_cast<const unsigned char*>(data);
  std::uint64_t h = seed;
  for (std::size_t i = 0; i < size; ++i) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

std::uint64_t Fnv1a64(const std::string& s) {
  return Fnv1a64(s.data(), s.size());
}

std::uint64_t HashFile(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  FHR_CHECK_T(IoError, in.good(), "cannot open " << path.filename().string());
  std::array<char, 1 << 16> buf{};
  std::uint64_t h = 0xcbf29ce484222325ULL;
  while (in) {
    in.read(buf.data(), buf.size());
    const auto n = static_cast<std::size_t>(in.gcount());
    if (n > 0) {
      h = Fnv1a64(buf.data(), n, h);
    }
  }
  return h;
}

std::string HexU64(std::uint64_t v) {
  std::ostringstream os;
  os << std::hex << std::setw(16) << std::setfill('0') << v;
  return os.str();
}

void RestrictPermissions(const fs::path& path) {
#ifdef FHR_POSIX
  std::error_code ec;
  const auto perms = fs::is_directory(path) ? fs::perms::owner_all : (fs::perms::owner_read | fs::perms::owner_write);
  fs::permissions(path, perms, fs::perm_options::replace, ec);
  if (ec) {
    FHR_THROW(IoError, "cannot restrict permissions on " << path.filename().string() << ": " << ec.message());
  }
#else
  (void)path;
#endif
}

std::string LowerExtension(const fs::path& p) {
  std::string e = p.extension().string();
  std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return e;
}

}  // namespace fhr
