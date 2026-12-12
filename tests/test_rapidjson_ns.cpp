// Verifies that stanli's custom RAPIDJSON_NAMESPACE (stanli_rapidjson) keeps
// throwing RAPIDJSON_ASSERT intact on malformed inputs like "Infe1" while
// compiling and linking cleanly alongside a second TU that uses stock
// ::rapidjson with the default RAPIDJSON_ASSERT.
#include "expect.hpp"

#include "../runtime/src/data_document.hpp"
#include "../runtime/src/rapidjson.hpp"
#include <stanli/data.hpp>

#include <cmath>
#include <cstdio>
#include <string>

namespace stanli_test {
bool stock_rapidjson_roundtrip(const std::string& json, double* out_y,
                               std::string* out_written);
}  // namespace stanli_test

static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

int main() {
  // 1. Stock ::rapidjson in a separate TU compiles, links, and runs cleanly.
  double stock_y = 0.0;
  std::string stock_out;
  check(stanli_test::stock_rapidjson_roundtrip(R"({"y": 3.25})", &stock_y,
                                               &stock_out),
        "stock ::rapidjson roundtrip succeeded");
  check(stock_y == 3.25, "stock ::rapidjson parsed 3.25");
  check(stock_out == R"({"y":3.25})", "stock ::rapidjson serialized JSON");

  double stock_inf = 0.0;
  check(stanli_test::stock_rapidjson_roundtrip(R"({"y": Infinity})", &stock_inf,
                                               nullptr),
        "stock ::rapidjson parsed Infinity");
  check(std::isinf(stock_inf) && stock_inf > 0, "stock ::rapidjson +Inf");

  // 2. stanli_rapidjson works on valid JSON and throws RapidjsonAssertion
  //    directly on "Infe1" with kParseNanAndInfFlag | kParseFullPrecisionFlag.
  {
    stanli_rapidjson::Document d;
    bool threw_assertion = false;
    try {
      constexpr unsigned kFlags = stanli_rapidjson::kParseNanAndInfFlag |
                                  stanli_rapidjson::kParseValidateEncodingFlag |
                                  stanli_rapidjson::kParseFullPrecisionFlag;
      d.Parse<kFlags>(R"({"y": Infe1})");
    } catch (const stanli::RapidjsonAssertion&) {
      threw_assertion = true;
    }
    check(threw_assertion,
          "stanli_rapidjson::Document throws RapidjsonAssertion on Infe1");
  }

  // 3. Both DataMap::from_json and parse_data_document turn malformed "Infe1"
  //    inputs into clean parse errors (no abort, no silent 0).
  for (const char* bad :
       {R"({"y": Infe1})", R"({"y": -Infe0})", R"({"a": -Infe0.0]})"}) {
    std::string dm_err;
    try {
      (void)stanli::DataMap::from_json(bad);
    } catch (const std::exception& e) {
      dm_err = e.what();
    }
    check(dm_err.find("Error in JSON parsing") != std::string::npos,
          std::string("DataMap::from_json rejects ") + bad + ": " + dm_err);

    std::string doc_err;
    try {
      (void)stanli::parse_data_document(bad);
    } catch (const std::exception& e) {
      doc_err = e.what();
    }
    check(doc_err.find("Error in JSON parsing") != std::string::npos,
          std::string("parse_data_document rejects ") + bad + ": " + doc_err);
  }

  // 4. Valid JSON round-trips through parse_data_document + data_from_document.
  {
    stanli_rapidjson::Document doc =
        stanli::parse_data_document(R"({"y": 3.25, "inf": Infinity})");
    stanli::DataMap dm = stanli::data_from_document(doc);
    check(!dm.at("y").is_int && dm.at("y").r[0] == 3.25,
          "data_from_document reads 3.25");
    check(std::isinf(dm.at("inf").r[0]) && dm.at("inf").r[0] > 0,
          "data_from_document reads Infinity");
  }

  if (failures > 0) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("ALL PASSED\n");
  return 0;
}
