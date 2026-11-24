#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

namespace fhr {

/// Base class of all errors raised by this project. Every failure surfaces as
/// an exception that is caught by the pipeline runner, recorded in the stage
/// manifest and turned into a non-zero process exit code: no silent failures.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class ConfigError : public Error {
 public:
  using Error::Error;
};
class IoError : public Error {
 public:
  using Error::Error;
};
class ValidationError : public Error {
 public:
  using Error::Error;
};
class GpuError : public Error {
 public:
  using Error::Error;
};
class BackendUnavailableError : public Error {
 public:
  using Error::Error;
};
class StageError : public Error {
 public:
  using Error::Error;
};
class NumericalError : public Error {
 public:
  using Error::Error;
};

namespace detail {
template <typename E>
[[noreturn]] inline void Throw(const char* file, int line, const std::string& msg) {
  std::ostringstream os;
  os << msg << " [" << file << ":" << line << "]";
  throw E(os.str());
}
}  // namespace detail

}  // namespace fhr

/// Throws `ErrorType` with location info if `cond` is false.
#define FHR_CHECK_T(ErrorType, cond, msg)                                       \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::ostringstream fhr_check_os_;                                         \
      fhr_check_os_ << "Check failed: " #cond ": " << msg;                      \
      ::fhr::detail::Throw<ErrorType>(__FILE__, __LINE__, fhr_check_os_.str()); \
    }                                                                           \
  } while (false)

#define FHR_CHECK(cond, msg) FHR_CHECK_T(::fhr::Error, cond, msg)

#define FHR_THROW(ErrorType, msg)                                             \
  do {                                                                        \
    std::ostringstream fhr_throw_os_;                                         \
    fhr_throw_os_ << msg;                                                     \
    ::fhr::detail::Throw<ErrorType>(__FILE__, __LINE__, fhr_throw_os_.str()); \
  } while (false)
