// A JSON value for the tools and tests: build one, read one, compare two and
// print one. Reading and printing go through rapidjson
// (runtime/src/rapidjson.hpp), the reader that the runtime uses for data, so
// numbers read correctly rounded and print in the shortest form that reads
// back to the same double. An object keeps its keys sorted, so equal values
// print the same text.
//
// Value v = {{"record", "point"}, {"point", 3}} builds an object, and
// Value::array({1, 2}) an array. Every error is a std::runtime_error, so
// stanli_check's error_kind does not take a bad file for a Stan Math
// rejection (std::invalid_argument and the like). The runtime never uses
// this header; it reads data with rapidjson directly (runtime/src/data.cpp).
#pragma once

#include "../runtime/src/rapidjson.hpp"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace stanli::json {

class Value {
 public:
  enum class Kind { Null, Bool, Int, Uint, Real, String, Array, Object };
  using Array = std::vector<Value>;
  using Object = std::map<std::string, Value>;

  Value() = default;
  Value(std::nullptr_t) {}
  Value(bool b) : kind_(Kind::Bool), bool_(b) {}
  // Integers: an unsigned value is stored as signed when it fits, so the
  // same number compares equal whatever its C++ type was.
  template <typename T,
            std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>,
                             int> = 0>
  Value(T v) {
    if constexpr (std::is_signed_v<T>) {
      kind_ = Kind::Int;
      int_ = static_cast<int64_t>(v);
    } else if (static_cast<uint64_t>(v) <=
               static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      kind_ = Kind::Int;
      int_ = static_cast<int64_t>(v);
    } else {
      kind_ = Kind::Uint;
      uint_ = static_cast<uint64_t>(v);
    }
  }
  Value(double d) : kind_(Kind::Real), real_(d) {}
  Value(const char* s) : kind_(Kind::String), string_(s) {}
  Value(std::string s) : kind_(Kind::String), string_(std::move(s)) {}
  Value(Array a) : kind_(Kind::Array), array_(std::move(a)) {}
  template <typename T, std::enable_if_t<!std::is_same_v<T, Value>, int> = 0>
  Value(const std::vector<T>& items) : kind_(Kind::Array) {
    for (const T& item : items) array_.emplace_back(item);
  }
  Value(std::initializer_list<std::pair<const std::string, Value>> members)
      : kind_(Kind::Object), object_(members) {}

  static Value array(Array items = {}) { return Value(std::move(items)); }
  static Value object() {
    Value v;
    v.kind_ = Kind::Object;
    return v;
  }

  bool is_array() const { return kind_ == Kind::Array; }
  bool is_number() const {
    return kind_ == Kind::Int || kind_ == Kind::Uint || kind_ == Kind::Real;
  }

  // The member `key`; a null value becomes an empty object first.
  Value& operator[](const std::string& key) {
    if (kind_ == Kind::Null) kind_ = Kind::Object;
    need(Kind::Object, "operator[]");
    return object_[key];
  }
  const Value& at(const std::string& key) const {
    need(Kind::Object, "at()");
    const auto it = object_.find(key);
    if (it == object_.end())
      throw std::runtime_error("JSON object has no member '" + key + "'");
    return it->second;
  }
  // The member `key` converted to T, or `fallback` when there is none.
  template <typename T>
  T value(const std::string& key, T fallback) const {
    need(Kind::Object, "value()");
    const auto it = object_.find(key);
    return it == object_.end() ? fallback : it->second.get<T>();
  }

  // Appends to an array; a null value becomes an empty array first.
  void push_back(Value v) {
    if (kind_ == Kind::Null) kind_ = Kind::Array;
    need(Kind::Array, "push_back()");
    array_.push_back(std::move(v));
  }
  // The elements of an array.
  Array::const_iterator begin() const {
    need(Kind::Array, "iteration");
    return array_.begin();
  }
  Array::const_iterator end() const {
    need(Kind::Array, "iteration");
    return array_.end();
  }

  // The value as a C++ type. A number converts to any arithmetic type, as
  // a C++ cast would; any other mismatch throws.
  template <typename T>
  T get() const {
    if constexpr (std::is_same_v<T, std::string>) {
      need(Kind::String, "get<string>()");
      return string_;
    } else if constexpr (std::is_same_v<T, bool>) {
      need(Kind::Bool, "get<bool>()");
      return bool_;
    } else {
      static_assert(std::is_arithmetic_v<T>, "Value::get: unsupported type");
      switch (kind_) {
        case Kind::Int:
          return static_cast<T>(int_);
        case Kind::Uint:
          return static_cast<T>(uint_);
        case Kind::Real:
          return static_cast<T>(real_);
        default:
          throw std::runtime_error(std::string("JSON value is ") + name() +
                                   ", not a number");
      }
    }
  }

  friend bool operator==(const Value& a, const Value& b) {
    if (a.is_number() && b.is_number() && a.kind_ != b.kind_)
      return a.kind_ != Kind::Uint && b.kind_ != Kind::Uint &&
             a.get<double>() == b.get<double>();
    if (a.kind_ != b.kind_) return false;
    switch (a.kind_) {
      case Kind::Null:
        return true;
      case Kind::Bool:
        return a.bool_ == b.bool_;
      case Kind::Int:
        return a.int_ == b.int_;
      case Kind::Uint:
        return a.uint_ == b.uint_;
      case Kind::Real:
        return a.real_ == b.real_;
      case Kind::String:
        return a.string_ == b.string_;
      case Kind::Array:
        return a.array_ == b.array_;
      case Kind::Object:
        return a.object_ == b.object_;
    }
    return false;
  }
  friend bool operator!=(const Value& a, const Value& b) { return !(a == b); }

  // Compact JSON text. A string that is not valid UTF-8 prints with each
  // bad byte replaced by U+FFFD, and a NaN or infinity prints as null, so
  // the text is always valid JSON.
  std::string dump() const {
    stanli_rapidjson::StringBuffer buffer;
    stanli_rapidjson::Writer<stanli_rapidjson::StringBuffer> writer(buffer);
    write(writer);
    return std::string(buffer.GetString(), buffer.GetSize());
  }

  // Strict JSON: no NaN, no comments, and nothing but whitespace after the
  // value.
  static Value parse(std::string_view text);

 private:
  friend struct ValueBuilder;

  static const char* kind_name(Kind k) {
    static const char* const names[] = {"null",       "a boolean", "an integer",
                                        "an integer", "a number",  "a string",
                                        "an array",   "an object"};
    return names[static_cast<int>(k)];
  }
  const char* name() const { return kind_name(kind_); }
  void need(Kind k, const char* what) const {
    if (kind_ != k)
      throw std::runtime_error(std::string("JSON ") + what + " needs " +
                               kind_name(k) + ", not " + name());
  }

  // `s` with each byte that does not start a valid UTF-8 sequence replaced
  // by U+FFFD.
  static std::string valid_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
      const auto byte = [&](size_t k) {
        return k < s.size() ? static_cast<unsigned char>(s[k]) : 0u;
      };
      const unsigned c = byte(i);
      size_t n = 0;
      unsigned lo = 0x80, hi = 0xBF;
      if (c < 0x80)
        n = 1;
      else if (c >= 0xC2 && c <= 0xDF)
        n = 2;
      else if (c >= 0xE0 && c <= 0xEF) {
        n = 3;
        if (c == 0xE0) lo = 0xA0;
        if (c == 0xED) hi = 0x9F;
      } else if (c >= 0xF0 && c <= 0xF4) {
        n = 4;
        if (c == 0xF0) lo = 0x90;
        if (c == 0xF4) hi = 0x8F;
      }
      bool ok = n != 0;
      for (size_t k = 1; ok && k < n; ++k) {
        const unsigned t = byte(i + k);
        ok = k == 1 ? (t >= lo && t <= hi) : (t >= 0x80 && t <= 0xBF);
      }
      if (ok) {
        out.append(s, i, n);
        i += n;
      } else {
        out += "\xEF\xBF\xBD";
        ++i;
      }
    }
    return out;
  }

  template <typename Writer>
  void write(Writer& w) const {
    switch (kind_) {
      case Kind::Null:
        w.Null();
        break;
      case Kind::Bool:
        w.Bool(bool_);
        break;
      case Kind::Int:
        w.Int64(int_);
        break;
      case Kind::Uint:
        w.Uint64(uint_);
        break;
      case Kind::Real:
        if (std::isfinite(real_))
          w.Double(real_);
        else
          w.Null();
        break;
      case Kind::String: {
        const std::string text = valid_utf8(string_);
        w.String(text.data(),
                 static_cast<stanli_rapidjson::SizeType>(text.size()));
        break;
      }
      case Kind::Array:
        w.StartArray();
        for (const Value& v : array_) v.write(w);
        w.EndArray();
        break;
      case Kind::Object:
        w.StartObject();
        for (const auto& [key, v] : object_) {
          const std::string text = valid_utf8(key);
          w.Key(text.data(),
                static_cast<stanli_rapidjson::SizeType>(text.size()));
          v.write(w);
        }
        w.EndObject();
        break;
    }
  }

  Kind kind_ = Kind::Null;
  bool bool_ = false;
  int64_t int_ = 0;
  uint64_t uint_ = 0;
  double real_ = 0;
  std::string string_;
  Array array_;
  Object object_;
};

// rapidjson's SAX events, building a Value.
struct ValueBuilder {
  Value root;
  std::vector<Value> open;
  std::vector<std::string> keys;
  bool add(Value v) {
    if (open.empty()) {
      root = std::move(v);
    } else if (open.back().kind_ == Value::Kind::Array) {
      open.back().array_.push_back(std::move(v));
    } else {
      open.back().object_[keys.back()] = std::move(v);
      keys.pop_back();
    }
    return true;
  }
  bool Null() { return add(Value()); }
  bool Bool(bool b) { return add(Value(b)); }
  bool Int(int i) { return add(Value(i)); }
  bool Uint(unsigned u) { return add(Value(u)); }
  bool Int64(int64_t i) { return add(Value(i)); }
  bool Uint64(uint64_t u) { return add(Value(u)); }
  bool Double(double d) { return add(Value(d)); }
  bool RawNumber(const char*, stanli_rapidjson::SizeType, bool) {
    return false;
  }
  bool String(const char* s, stanli_rapidjson::SizeType n, bool) {
    return add(Value(std::string(s, n)));
  }
  bool StartObject() {
    open.push_back(Value::object());
    return true;
  }
  bool Key(const char* s, stanli_rapidjson::SizeType n, bool) {
    keys.emplace_back(s, n);
    return true;
  }
  bool EndObject(stanli_rapidjson::SizeType) { return close(); }
  bool StartArray() {
    open.push_back(Value::array());
    return true;
  }
  bool EndArray(stanli_rapidjson::SizeType) { return close(); }
  bool close() {
    Value v = std::move(open.back());
    open.pop_back();
    return add(std::move(v));
  }
};

inline Value Value::parse(std::string_view text) {
  ValueBuilder builder;
  stanli_rapidjson::Reader reader;
  stanli_rapidjson::MemoryStream stream(text.data(), text.size());
  const stanli_rapidjson::ParseResult ok =
      reader.Parse<stanli_rapidjson::kParseFullPrecisionFlag>(stream, builder);
  if (!ok)
    throw std::runtime_error("JSON parse error at offset " +
                             std::to_string(ok.Offset()) + ": " +
                             stanli_rapidjson::GetParseError_En(ok.Code()));
  return std::move(builder.root);
}

}  // namespace stanli::json
