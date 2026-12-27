#pragma once

// fmt 11.2 uses global malloc/free without including their declarations.
// Include them first for libc++ builds with transitive includes disabled.
#include <stdlib.h>
#include <fmt/format.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <string>

#if defined(__APPLE__)
#include <locale.h>
#include <xlocale.h>
#elif defined(_WIN32) || (defined(__linux__) && !defined(__ANDROID__))
#include <locale.h>
#endif

namespace stanli::tooling {

// Format a double using `%.*g` in the C numeric locale so host-process
// LC_NUMERIC settings never emit decimal commas. Used by cold CLI paths and
// NaN formatting where exact platform spelling is needed.
inline int format_c_locale_g(char* buf, size_t cap, int digits, double value) {
#if defined(__APPLE__)
  struct CLocale {
    locale_t loc = newlocale(LC_NUMERIC_MASK, "C", nullptr);
    ~CLocale() {
      if (loc) freelocale(loc);
    }
  };
  static const CLocale c_loc;
  if (c_loc.loc) return snprintf_l(buf, cap, c_loc.loc, "%.*g", digits, value);
#elif defined(_WIN32)
  struct CLocale {
    _locale_t loc = _create_locale(LC_NUMERIC, "C");
    ~CLocale() {
      if (loc) _free_locale(loc);
    }
  };
  static const CLocale c_loc;
  if (c_loc.loc) return _snprintf_l(buf, cap, "%.*g", c_loc.loc, digits, value);
#elif defined(__linux__) && !defined(__ANDROID__)
  struct CLocale {
    locale_t loc = newlocale(LC_NUMERIC_MASK, "C", nullptr);
    ~CLocale() {
      if (loc) freelocale(loc);
    }
  };
  static const CLocale c_loc;
  if (c_loc.loc) {
    const locale_t prev = uselocale(c_loc.loc);
    const int n = std::snprintf(buf, cap, "%.*g", digits, value);
    uselocale(prev);
    return n;
  }
#endif
  return std::snprintf(buf, cap, "%.*g", digits, value);
}

// Match %.17g (or %.<digits>g, for CmdStan's sig_figs) in the CLI's C locale
// without per-field stdio locking or locale-aware conversion. Calling
// fmt::detail::write_float directly avoids instantiating {fmt}'s runtime
// format-string parser, dynamic spec handler, and non-float formatters.
// Bound buffering independently of the row width.
class CsvWriter {
 public:
  explicit CsvWriter(std::FILE* stream, int digits = 17)
      : stream_(stream), digits_(digits) {
    buffer_.reserve(65536 + 64);
  }

  void value(double value) {
    if (!first_) buffer_ += ',';
    first_ = false;
    // printf's NaN sign spelling differs across platforms. Preserve the
    // CLI's existing spelling for failed generated-quantity rows as well.
    if (std::isnan(value)) {
      char number[32];
      // Use std::snprintf (not Windows UCRT _snprintf_l) so quiet NaN
      // matches the platform snprintf spelling checked by test_csv_writer.
      const int size = std::snprintf(number, sizeof(number), "%.17g", value);
      if (size < 0 || static_cast<size_t>(size) >= sizeof(number))
        throw std::runtime_error("CSV number formatting failed");
      buffer_.append(number, static_cast<size_t>(size));
    } else {
      fmt::format_specs specs;
      specs.set_type(fmt::presentation_type::general);
      specs.precision = digits_;
      fmt::detail::write_float<char>(std::back_inserter(buffer_), value, specs,
                                     {});
    }
    if (buffer_.size() >= 65536) flush();
  }

  void end_row() {
    buffer_ += '\n';
    first_ = true;
    if (buffer_.size() >= 65536) flush();
  }

  void flush() {
    if (std::fwrite(buffer_.data(), 1, buffer_.size(), stream_) !=
        buffer_.size())
      throw std::runtime_error("CSV output write failed");
    buffer_.clear();
  }

 private:
  std::FILE* stream_;
  int digits_;
  std::string buffer_;
  bool first_ = true;
};

}  // namespace stanli::tooling
