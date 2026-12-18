#include <stanli/json_writer.hpp>
#include "../runtime/src/rapidjson.hpp"
#include "../tools/json_value.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
int failures = 0;

struct Reference {
  stanli_rapidjson::StringBuffer buffer;
  stanli_rapidjson::Writer<stanli_rapidjson::StringBuffer> w{buffer};
  void StartObject() { w.StartObject(); }
  void EndObject() { w.EndObject(); }
  void StartArray() { w.StartArray(); }
  void EndArray() { w.EndArray(); }
  void Key(const char* k) { w.Key(k); }
  void String(const char* s, size_t n) {
    w.String(s, static_cast<stanli_rapidjson::SizeType>(n));
  }
  void String(const char* s) { w.String(s); }
  void Null() { w.Null(); }
  void Bool(bool b) { w.Bool(b); }
  void Int64(int64_t v) { w.Int64(v); }
  void Uint64(uint64_t v) { w.Uint64(v); }
  std::string str() const { return buffer.GetString(); }
};

template <class W>
std::string run(void (*scenario)(W&)) {
  W w;
  scenario(w);
  return w.str();
}

template <class W>
void strings_in_array(W& w, const std::vector<std::string>& values) {
  w.StartObject();
  w.Key("values");
  w.StartArray();
  for (const auto& v : values) w.String(v.data(), v.size());
  w.EndArray();
  w.EndObject();
}

std::vector<std::string> sample_strings() {
  std::vector<std::string> v = {
      "",
      "plain",
      "with \"quotes\"",
      "back\\slash",
      "line\nbreak\r\ttab\b\f",
      "slash/ and del\x7f",
      "caf\xc3\xa9 \xe2\x82\xac \xf0\x9f\x98\x80",
      "invalid \xff\xfe \xc3",
      std::string("nul\0inside", 10),
      "\"\\\"\\\\\"",
  };
  for (int c = 0; c < 256; ++c) {
    v.push_back(std::string(1, static_cast<char>(c)));
    v.push_back("a" + std::string(1, static_cast<char>(c)) + "b");
  }
  std::string all;
  for (int c = 0; c < 256; ++c) all.push_back(static_cast<char>(c));
  v.push_back(all);
  v.push_back(std::string(5000, 'x') + "\n" + std::string(5000, '"'));
  return v;
}

template <class W>
void strings(W& w) {
  strings_in_array(w, sample_strings());
}

template <class W>
void numbers(W& w) {
  w.StartObject();
  w.Key("int64");
  w.StartArray();
  for (int64_t v :
       {int64_t(0), int64_t(1), int64_t(-1), int64_t(9), int64_t(10),
        int64_t(-10), int64_t(1234567890123LL), int64_t(-1234567890123LL),
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::min() + 1})
    w.Int64(v);
  w.EndArray();
  w.Key("uint64");
  w.StartArray();
  for (uint64_t v :
       {uint64_t(0), uint64_t(7), uint64_t(10), uint64_t(4294967296ULL),
        std::numeric_limits<uint64_t>::max()})
    w.Uint64(v);
  w.EndArray();
  w.Key("flags");
  w.StartArray();
  w.Bool(true);
  w.Bool(false);
  w.Null();
  w.EndArray();
  w.EndObject();
}

template <class W>
void nesting(W& w) {
  w.StartObject();
  w.Key("schema_version");
  w.Int64(1);
  w.Key("empty_object");
  w.StartObject();
  w.EndObject();
  w.Key("empty_array");
  w.StartArray();
  w.EndArray();
  w.Key("null");
  w.Null();
  w.Key("operations");
  w.StartArray();
  for (int i = 0; i < 3; ++i) {
    w.StartObject();
    w.Key("site");
    w.String("log_prob/op/0");
    w.Key("inputs");
    w.StartArray();
    for (int j = 0; j < i; ++j) w.Int64(j * 100);
    w.EndArray();
    w.Key("region");
    w.StartObject();
    w.Key("flag");
    w.Bool(i % 2 == 0);
    w.Key("children");
    w.StartArray();
    w.StartObject();
    w.EndObject();
    w.StartArray();
    w.EndArray();
    w.EndArray();
    w.EndObject();
    w.EndObject();
  }
  w.EndArray();
  w.Key("k\"ey\n");
  w.String("v");
  w.Key("last");
  w.String("a c string");
  w.EndObject();
}

template <class W>
void cstring_values(W& w) {
  w.StartObject();
  w.Key("empty");
  w.String("");
  w.Key("text");
  w.String("na\"me\\x");
  w.Key("truncated");
  const char buf[] = {'a', 'b', '\0', 'c', '\0'};
  w.String(buf);
  w.EndObject();
}

void compare(const char* name, const std::string& expected,
             const std::string& actual) {
  if (expected != actual) {
    ++failures;
    std::printf("FAIL %s\n  expected: %.200s\n  actual:   %.200s\n", name,
                expected.c_str(), actual.c_str());
  }
}
// tools/json_value.hpp, which stanli_check's status file and the tests use:
// what it prints and what it refuses to read.
void json_value() {
  using stanli::json::Value;
  compare(
      "value: sorted keys, null, nested",
      "{\"a\":[true,null,0.1,-3],\"b\":{\"c\":\"d\"}}",
      Value{{"b", {{"c", "d"}}}, {"a", Value::array({true, nullptr, 0.1, -3})}}
          .dump());
  compare("value: not UTF-8 prints as U+FFFD", "[\"x\xEF\xBF\xBDy\"]",
          Value::array({"x\xFFy"}).dump());
  compare("value: overlong and surrogate bytes print as U+FFFD",
          "[\"\xEF\xBF\xBD\xEF\xBF\xBD|\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD|"
          "\xC3\xA9\"]",
          Value::array({"\xC0\xAF|\xED\xA0\x80|\xC3\xA9"}).dump());
  compare("value: NaN and infinity print as null", "[null,null]",
          Value::array({std::nan(""), HUGE_VAL}).dump());
  compare("value: uint64", "[18446744073709551615]",
          Value::array({std::numeric_limits<uint64_t>::max()}).dump());
  for (double d : {0.1, 1.0 / 3, 5e-324, 1.7976931348623157e308, -2.5e-17}) {
    const Value back = Value::parse(Value::array({d}).dump());
    double got = 0;
    for (const Value& v : back) got = v.get<double>();
    if (got != d) {
      ++failures;
      std::printf("FAIL value: %.17g reads back as %.17g\n", d, got);
    }
  }
  if (Value::parse("{\"k\": [1, 2.5, \"s\"]}") !=
      Value{{"k", Value::array({1, 2.5, "s"})}}) {
    ++failures;
    std::printf("FAIL value: parse does not match the built value\n");
  }
  for (const char* bad : {"{", "[1] x", "[NaN]", "", "{\"a\" 1}"}) {
    try {
      (void)Value::parse(bad);
      ++failures;
      std::printf("FAIL value: parsed invalid JSON '%s'\n", bad);
    } catch (const std::runtime_error&) {
    }
  }
}
}  // namespace

int main() {
  json_value();
  compare("strings", run<Reference>(strings<Reference>),
          run<stanli::JsonWriter>(strings<stanli::JsonWriter>));
  compare("numbers", run<Reference>(numbers<Reference>),
          run<stanli::JsonWriter>(numbers<stanli::JsonWriter>));
  compare("nesting", run<Reference>(nesting<Reference>),
          run<stanli::JsonWriter>(nesting<stanli::JsonWriter>));
  compare("cstring", run<Reference>(cstring_values<Reference>),
          run<stanli::JsonWriter>(cstring_values<stanli::JsonWriter>));
  if (!failures) std::puts("test_json_writer OK");
  return failures ? 1 : 0;
}
