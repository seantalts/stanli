// Single source of truth for encoding and decoding BridgeStan "__stanli"
// whitening manifest arrays (shared by capi.cpp and bridgestan_abi.cpp).
#ifndef STANLI_BS_MANIFEST_CODEC_HPP
#define STANLI_BS_MANIFEST_CODEC_HPP

#include <stanli/whiten.hpp>

#include "checked_size.hpp"
#include "rapidjson.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace stanli {
namespace bs_manifest {

// RapidJSON's UTF-8 Writer reserves `2 + 6 * length` bytes in a 32-bit
// SizeType, so strings longer than this would wrap before writing.
inline constexpr size_t kMaxJsonStringLen = (UINT32_MAX - 2u) / 6u;
inline constexpr size_t kMaxJsonDepth = 256;

inline constexpr const char* kWhitenKeyQHat = "q_hat";
inline constexpr const char* kWhitenKeyPerm = "perm";
inline constexpr const char* kWhitenKeyColPtr = "col_ptr";
inline constexpr const char* kWhitenKeyRowIdx = "row_idx";
inline constexpr const char* kWhitenKeyValues = "values";
inline constexpr const char* kWhitenKeyC = "c";
inline constexpr const char* kWhitenKeyK = "k";
inline constexpr const char* kWhitenKeyB = "b";
inline constexpr const char* kWhitenKeyW = "w";

inline void check_json_string_len(size_t len, const char* field,
                                  size_t limit = kMaxJsonStringLen) {
  if (len > limit)
    throw std::length_error(std::string("BridgeStan manifest field \"") +
                            field + "\" exceeds JSON string length limit");
}

inline void put_le_u64(unsigned char* at, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i)
    at[i] = static_cast<unsigned char>((v >> (8 * i)) & 0xffu);
}

inline uint64_t get_le_u64(const unsigned char* at) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(at[i]) << (8 * i);
  return v;
}

inline std::string base64_encode(const void* data, size_t bytes,
                                 const char* field) {
  static constexpr char digits[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  constexpr size_t kMaxRawBytes = (kMaxJsonStringLen / 4) * 3;
  check_json_string_len(bytes, field, kMaxRawBytes);
  const size_t encoded_len = ((bytes + 2) / 3) * 4;
  check_json_string_len(encoded_len, field);
  const auto* p = static_cast<const unsigned char*>(data);
  std::string out;
  out.reserve(encoded_len);
  for (size_t i = 0; i < bytes; i += 3) {
    const uint32_t a = p[i];
    const uint32_t b = i + 1 < bytes ? p[i + 1] : 0;
    const uint32_t c = i + 2 < bytes ? p[i + 2] : 0;
    const uint32_t word = (a << 16) | (b << 8) | c;
    out.push_back(digits[(word >> 18) & 63]);
    out.push_back(digits[(word >> 12) & 63]);
    out.push_back(i + 1 < bytes ? digits[(word >> 6) & 63] : '=');
    out.push_back(i + 2 < bytes ? digits[word & 63] : '=');
  }
  return out;
}

inline std::string base64_decode(const std::string& text, const char* field) {
  auto value = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  const std::string bad = std::string("whiten.") + field + " is not base64";
  if (text.size() % 4 != 0) throw std::runtime_error(bad);
  std::string out;
  out.reserve(text.size() / 4 * 3);
  for (size_t i = 0; i < text.size(); i += 4) {
    const bool last = i + 4 == text.size();
    uint32_t word = 0;
    int pad = 0;
    for (size_t j = 0; j < 4; ++j) {
      const char c = text[i + j];
      int v = 0;
      if (c == '=' && last && j >= 2) {
        ++pad;
      } else {
        v = value(static_cast<unsigned char>(c));
        if (v < 0 || pad > 0) throw std::runtime_error(bad);
      }
      word = word << 6 | (uint32_t)v;
    }
    if ((pad == 1 && (word & 0xFFu) != 0) ||
        (pad == 2 && (word & 0xFFFFu) != 0))
      throw std::runtime_error(bad);
    out.push_back(static_cast<char>(word >> 16));
    if (pad < 2) out.push_back(static_cast<char>(word >> 8));
    if (pad < 1) out.push_back(static_cast<char>(word));
  }
  return out;
}

template <class Vec, class Allocator>
inline stanli_rapidjson::Value encode_array(const Vec& vec, const char* key,
                                            Allocator& a) {
  static_assert(sizeof(typename Vec::value_type) == 8,
                "whitening manifest expects 8-byte elements");
  const std::string field = std::string("whiten.") + key;
  check_json_string_len(vec.size(), field.c_str(), SIZE_MAX / 8);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
  std::vector<unsigned char> le_bytes(vec.size() * 8);
  for (size_t i = 0; i < vec.size(); ++i) {
    uint64_t bits = 0;
    std::memcpy(&bits, &vec[i], 8);
    put_le_u64(le_bytes.data() + i * 8, bits);
  }
  const std::string encoded =
      base64_encode(le_bytes.data(), le_bytes.size(), field.c_str());
#else
  const std::string encoded =
      base64_encode(vec.data(), vec.size() * 8, field.c_str());
#endif
  return stanli_rapidjson::Value(
      encoded.data(), static_cast<stanli_rapidjson::SizeType>(encoded.size()),
      a);
}

template <class Allocator>
inline stanli_rapidjson::Value encode_whiten(const WhitenSpec& whiten,
                                             Allocator& a) {
  static_assert(sizeof(double) == 8 && sizeof(int64_t) == 8,
                "whitening manifest expects 8-byte double and int64_t");
  stanli_rapidjson::Value w(stanli_rapidjson::kObjectType);
  auto add = [&](const char* key, const auto& vec) {
    w.AddMember(stanli_rapidjson::StringRef(key), encode_array(vec, key, a), a);
  };
  add(kWhitenKeyQHat, whiten.q_hat);
  add(kWhitenKeyPerm, whiten.perm);
  add(kWhitenKeyColPtr, whiten.col_ptr);
  add(kWhitenKeyRowIdx, whiten.row_idx);
  add(kWhitenKeyValues, whiten.values);
  if (whiten.has_c()) {
    add(kWhitenKeyC, whiten.c);
    if (whiten.k > 0) {
      w.AddMember(stanli_rapidjson::StringRef(kWhitenKeyK),
                  stanli_rapidjson::Value(whiten.k), a);
      add(kWhitenKeyB, whiten.cb);
      add(kWhitenKeyW, whiten.cw);
    }
  }
  return w;
}

template <class T>
inline std::vector<T> decode_array(const stanli_rapidjson::Value& obj,
                                   const char* field, bool required) {
  static_assert(sizeof(T) == 8, "whitening manifest expects 8-byte elements");
  const std::string pfx = std::string("whiten.") + field;
  const auto it = obj.FindMember(field);
  if (it == obj.MemberEnd()) {
    if (required)
      throw std::runtime_error(std::string("whiten has no \"") + field +
                               "\" field");
    return {};
  }
  if (!it->value.IsString()) throw std::runtime_error(pfx + " is not a string");
  std::string bytes = base64_decode(
      std::string(it->value.GetString(), it->value.GetStringLength()), field);
  if (bytes.size() % 8 != 0)
    throw std::runtime_error(pfx + " is not a whole number of 8-byte values");
  std::vector<T> out(bytes.size() / sizeof(T));
  if (!out.empty()) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
    const auto* src = reinterpret_cast<const unsigned char*>(bytes.data());
    for (size_t i = 0; i < out.size(); ++i) {
      const uint64_t bits = get_le_u64(src + i * sizeof(T));
      std::memcpy(&out[i], &bits, sizeof(T));
    }
#else
    std::memcpy(out.data(), bytes.data(), bytes.size());
#endif
  }
  return out;
}

inline std::shared_ptr<const WhitenSpec> decode_whiten(
    const stanli_rapidjson::Value& obj) {
  if (!obj.IsObject()) throw std::runtime_error("whiten is not an object");
  const auto q_hat = decode_array<double>(obj, kWhitenKeyQHat, true);
  const auto perm = decode_array<int64_t>(obj, kWhitenKeyPerm, true);
  const auto col_ptr = decode_array<int64_t>(obj, kWhitenKeyColPtr, true);
  const auto row_idx = decode_array<int64_t>(obj, kWhitenKeyRowIdx, true);
  const auto values = decode_array<double>(obj, kWhitenKeyValues, true);
  int64_t k = 0;
  const auto kit = obj.FindMember(kWhitenKeyK);
  if (kit != obj.MemberEnd()) {
    if (!kit->value.IsInt64() || kit->value.GetInt64() < 0)
      throw std::runtime_error("whiten.k is not a non-negative integer");
    k = kit->value.GetInt64();
  }
  const bool has_c = obj.FindMember(kWhitenKeyC) != obj.MemberEnd();
  const auto c = decode_array<double>(obj, kWhitenKeyC, k > 0);
  const auto b = decode_array<double>(obj, kWhitenKeyB, k > 0);
  const auto w = decode_array<double>(obj, kWhitenKeyW, k > 0);
  const auto n = (int64_t)q_hat.size();
  if ((int64_t)perm.size() != n || (int64_t)col_ptr.size() != n + 1 ||
      row_idx.size() != values.size())
    throw std::runtime_error("whiten arrays disagree on the parameter count");
  if (has_c && (int64_t)c.size() != n)
    throw std::runtime_error("whiten low-rank arrays have the wrong sizes");
  if (k > 0) {
    const int64_t nk = checked_size(
        n, k, "the low-rank width k is too large for n parameters");
    if ((int64_t)c.size() != n || (int64_t)b.size() != nk ||
        (int64_t)w.size() != nk)
      throw std::runtime_error("whiten low-rank arrays have the wrong sizes");
  }
  return make_whiten_spec(
      q_hat.data(), n, perm.data(), col_ptr.data(), row_idx.data(),
      values.data(), (int64_t)values.size(), k, has_c ? c.data() : nullptr,
      k > 0 ? b.data() : nullptr, k > 0 ? w.data() : nullptr);
}

}  // namespace bs_manifest
}  // namespace stanli

#endif  // STANLI_BS_MANIFEST_CODEC_HPP
