// What stanli_check and tools/ref_driver.cpp share: the deterministic
// evaluation points and the parts of the stdout protocol that both print.
// tools/check_status.py reads that protocol. It and
// tools/check_protocol.cjs compute the same points, and
// tests/test_check_protocol.py holds the three to bitwise agreement.
//
// Only the standard library is used here: ref_driver.cpp includes this
// file when it compiles against a CmdStan checkout, without stanli.
#ifndef STANLI_TOOLS_CHECK_PROTOCOL_HPP
#define STANLI_TOOLS_CHECK_PROTOCOL_HPP

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string>
#include <vector>

namespace stanli::check_protocol {

// Coordinate i of evaluation point `variant`. Points 0 to 2 are the ones
// with recorded CmdStan references. Some models are invalid at a given
// point (an ODE solution dips below a declared lower bound, say) and both
// engines reject it; the harnesses then try the next point, so that those
// models still get a real comparison. Points 3 and 4 come from a
// splitmix64 hash of i, so no two coordinates share a value.
inline double eval_point(int64_t i, int variant) {
  switch (variant) {
    case 1:
      return 0.02 * static_cast<double>((i % 5) - 2);
    case 2:
      return 0.0;
    case 3:
    case 4: {
      uint64_t z = static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      z ^= z >> 31;
      const double u = static_cast<double>(z >> 11) * 0x1.0p-53;
      // Variant 4 keeps every component in (0.1, 0.9), where an
      // unconstrained real used as a scale or a probability is valid.
      return variant == 3 ? -1.5 + 3.0 * u : 0.1 + 0.8 * u;
    }
    default:
      return 0.1 + 0.05 * static_cast<double>(i % 7) -
             0.15 * static_cast<double>(i % 3);
  }
}

// `s` as one line: trailing newlines and spaces dropped, and each inner
// line break replaced by " | ". `--points` output prints errors this way,
// so that a message cannot start a line that reads as a protocol line.
inline std::string one_line(std::string s) {
  while (!s.empty() &&
         (s.back() == '\n' || s.back() == '\r' || s.back() == ' '))
    s.pop_back();
  std::string out;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\r' && i + 1 < s.size() && s[i + 1] == '\n') continue;
    if (s[i] == '\n' || s[i] == '\r')
      out += " | ";
    else
      out += s[i];
  }
  return out;
}

// `*store`, built by `make()` the first time it is asked for. A build that
// throws is kept in `*error` as the exception itself, and every later call
// rethrows it without calling `make` again. So under `--points` each point
// reports the same exception type and message that a separate `--point`
// run would, not a copy of it as some other class.
template <class T, class Make>
T& build_once(std::unique_ptr<T>* store, std::exception_ptr* error,
              Make&& make) {
  if (!*store) {
    if (*error) std::rethrow_exception(*error);
    try {
      *store = make();
    } catch (...) {
      *error = std::current_exception();
      store->reset();
      throw;
    }
  }
  return **store;
}

// Appends the points of a `--points N,N,...` list to `out`. Returns false
// when an entry is empty, is not a decimal integer, or is negative.
inline bool parse_points(const std::string& list, std::vector<int>* out) {
  size_t pos = 0;
  while (pos <= list.size()) {
    size_t comma = list.find(',', pos);
    if (comma == std::string::npos) comma = list.size();
    const std::string tok = list.substr(pos, comma - pos);
    char* end = nullptr;
    const long v = std::strtol(tok.c_str(), &end, 10);
    if (tok.empty() || *end != '\0' || v < 0) return false;
    out->push_back(static_cast<int>(v));
    pos = comma + 1;
  }
  return true;
}

// Formats a double for JSONL records and human output. MSVC's printf writes
// NaN as -nan(ind), which no reader parses.
inline std::string format_real(double x) {
  if (std::isnan(x)) return "nan";
  if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.17g", x);
  return buf;
}

// Escapes `s` as a JSON string literal (including surrounding quotes).
// Control characters below 0x20 are \u00XX-escaped and invalid UTF-8 bytes
// are replaced with U+FFFD so the emitted JSONL line is always valid UTF-8.
inline std::string json_escape(const std::string& s) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    switch (c) {
      case '"':
        out += "\\\"";
        ++i;
        continue;
      case '\\':
        out += "\\\\";
        ++i;
        continue;
      case '\b':
        out += "\\b";
        ++i;
        continue;
      case '\f':
        out += "\\f";
        ++i;
        continue;
      case '\n':
        out += "\\n";
        ++i;
        continue;
      case '\r':
        out += "\\r";
        ++i;
        continue;
      case '\t':
        out += "\\t";
        ++i;
        continue;
      default:
        break;
    }
    if (c < 0x20) {
      out += "\\u00";
      out.push_back(kHex[(c >> 4) & 0xf]);
      out.push_back(kHex[c & 0xf]);
      ++i;
      continue;
    }
    if (c < 0x80) {
      out.push_back(static_cast<char>(c));
      ++i;
      continue;
    }
    // Validate UTF-8 multibyte sequence; replace ill-formed bytes with U+FFFD.
    size_t len = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) {
      len = 2;
      cp = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
      len = 3;
      cp = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
      len = 4;
      cp = c & 0x07;
    }
    bool ok = len >= 2 && i + len <= s.size();
    for (size_t k = 1; ok && k < len; ++k) {
      const unsigned char cont = static_cast<unsigned char>(s[i + k]);
      if ((cont & 0xC0) != 0x80) ok = false;
      cp = (cp << 6) | (cont & 0x3F);
    }
    if (ok) {
      if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) ||
          (len == 4 && (cp < 0x10000 || cp > 0x10FFFF)) ||
          (cp >= 0xD800 && cp <= 0xDFFF)) {
        ok = false;
      }
    }
    if (ok) {
      out.append(s, i, len);
      i += len;
    } else {
      out += "\xEF\xBF\xBD";
      ++i;
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace stanli::check_protocol

#endif  // STANLI_TOOLS_CHECK_PROTOCOL_HPP
