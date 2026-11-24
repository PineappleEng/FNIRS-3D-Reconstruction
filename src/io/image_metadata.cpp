#include "fhr/io/image_metadata.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "fhr/core/error.hpp"
#include "fhr/io/file_utils.hpp"

namespace fhr {

namespace fs = std::filesystem;

namespace {

std::vector<std::uint8_t> ReadAll(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  FHR_CHECK_T(IoError, in.good(), "cannot open " << p.filename().string());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void WriteAllAtomic(const fs::path& p, const std::vector<std::uint8_t>& data) {
  const fs::path tmp = fs::path(p).concat(".tmp");
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    FHR_CHECK_T(IoError, out.good(), "cannot write " << p.filename().string());
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    FHR_CHECK_T(IoError, out.good(), "write failed " << p.filename().string());
  }
  fs::rename(tmp, p);
}

std::uint32_t Be16(const std::uint8_t* p) {
  return (std::uint32_t(p[0]) << 8) | p[1];
}
std::uint32_t Be32(const std::uint8_t* p) {
  return (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) | (std::uint32_t(p[2]) << 8) | p[3];
}

constexpr std::uint8_t kPngSig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};

bool IsJpeg(const std::vector<std::uint8_t>& d) {
  return d.size() > 4 && d[0] == 0xFF && d[1] == 0xD8;
}
bool IsPng(const std::vector<std::uint8_t>& d) {
  return d.size() > 8 && std::memcmp(d.data(), kPngSig, 8) == 0;
}

bool IsStandaloneMarker(std::uint8_t m) {
  return m == 0x01 || (m >= 0xD0 && m <= 0xD9);
}
bool IsSof(std::uint8_t m) {
  return m >= 0xC0 && m <= 0xCF && m != 0xC4 && m != 0xC8 && m != 0xCC;
}

bool KeepJpegSegment(std::uint8_t marker, const std::uint8_t* payload, std::size_t len) {
  auto starts_with = [&](const char* s) {
    const std::size_t n = std::strlen(s);
    return len >= n && std::memcmp(payload, s, n) == 0;
  };
  if (marker == 0xFE) return false;                       // COM
  if (marker == 0xE0) return true;                        // APP0 JFIF/JFXX
  if (marker == 0xE2) return starts_with("ICC_PROFILE");  // drop FlashPix/MPF in APP2
  if (marker == 0xEE) return starts_with("Adobe");        // APP14 colour transform
  if (marker >= 0xE1 && marker <= 0xEF) return false;     // other APPn (EXIF, XMP, IPTC, ...)
  return true;
}

}  // namespace

std::optional<ImageHeaderInfo> ReadImageHeader(const fs::path& path) {
  std::vector<std::uint8_t> d;
  try {
    d = ReadAll(path);
  } catch (const IoError&) {
    return std::nullopt;
  }
  if (IsPng(d)) {
    if (d.size() < 24 || std::memcmp(&d[12], "IHDR", 4) != 0) return std::nullopt;
    return ImageHeaderInfo{"png", static_cast<int>(Be32(&d[16])), static_cast<int>(Be32(&d[20]))};
  }
  if (IsJpeg(d)) {
    std::size_t i = 2;
    while (i + 4 <= d.size()) {
      if (d[i] != 0xFF) return std::nullopt;
      const std::uint8_t m = d[i + 1];
      if (m == 0xFF) {
        ++i;
        continue;
      }  // fill byte
      if (IsStandaloneMarker(m)) {
        i += 2;
        continue;
      }
      const std::uint32_t len = Be16(&d[i + 2]);
      if (len < 2 || i + 2 + len > d.size()) return std::nullopt;
      if (IsSof(m)) {
        if (len < 7) return std::nullopt;
        return ImageHeaderInfo{"jpeg", static_cast<int>(Be16(&d[i + 7])), static_cast<int>(Be16(&d[i + 5]))};
      }
      if (m == 0xDA) return std::nullopt;  // SOS before SOF: corrupt
      i += 2 + len;
    }
  }
  return std::nullopt;
}

StripResult StripImageMetadata(const fs::path& src, const fs::path& dst) {
  const std::vector<std::uint8_t> d = ReadAll(src);
  std::vector<std::uint8_t> out;
  out.reserve(d.size());
  bool changed = false;

  if (IsJpeg(d)) {
    out.insert(out.end(), d.begin(), d.begin() + 2);
    std::size_t i = 2;
    while (i < d.size()) {
      FHR_CHECK_T(IoError, i + 1 < d.size() && d[i] == 0xFF, "corrupt JPEG segment structure");
      const std::uint8_t m = d[i + 1];
      if (m == 0xFF) {
        out.push_back(0xFF);
        ++i;
        continue;
      }
      if (IsStandaloneMarker(m)) {
        out.push_back(0xFF);
        out.push_back(m);
        i += 2;
        if (m == 0xD9) break;  // EOI
        continue;
      }
      FHR_CHECK_T(IoError, i + 4 <= d.size(), "truncated JPEG");
      const std::uint32_t len = Be16(&d[i + 2]);
      FHR_CHECK_T(IoError, len >= 2 && i + 2 + len <= d.size(), "corrupt JPEG segment length");
      if (m == 0xDA) {  // SOS: entropy-coded data follows; copy the remainder verbatim
        out.insert(out.end(), d.begin() + static_cast<std::ptrdiff_t>(i), d.end());
        break;
      }
      if (KeepJpegSegment(m, &d[i + 4], len - 2)) {
        out.insert(out.end(), d.begin() + static_cast<std::ptrdiff_t>(i),
                   d.begin() + static_cast<std::ptrdiff_t>(i + 2 + len));
      } else {
        changed = true;
      }
      i += 2 + len;
    }
  } else if (IsPng(d)) {
    out.insert(out.end(), d.begin(), d.begin() + 8);
    std::size_t i = 8;
    while (i + 12 <= d.size()) {
      const std::uint32_t len = Be32(&d[i]);
      FHR_CHECK_T(IoError, i + 12 + std::size_t(len) <= d.size(), "corrupt PNG chunk length");
      const std::string type(reinterpret_cast<const char*>(&d[i + 4]), 4);
      const bool drop = type == "tEXt" || type == "zTXt" || type == "iTXt" || type == "eXIf" || type == "tIME";
      if (drop) {
        changed = true;
      } else {
        out.insert(out.end(), d.begin() + static_cast<std::ptrdiff_t>(i),
                   d.begin() + static_cast<std::ptrdiff_t>(i + 12 + len));
      }
      i += 12 + len;
      if (type == "IEND") break;
    }
  } else {
    if (src != dst) fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
    return StripResult::kUnsupportedFormat;
  }

  if (!changed) {
    if (src != dst) fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
    return StripResult::kUnchanged;
  }
  WriteAllAtomic(dst, out);
  return StripResult::kStripped;
}

}  // namespace fhr
