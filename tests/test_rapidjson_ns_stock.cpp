// Second translation unit for test_rapidjson_ns: includes stock RapidJSON in
// the default ::rapidjson namespace with the default RAPIDJSON_ASSERT (no
// RAPIDJSON_ASSERT_THROWS, no custom RAPIDJSON_NAMESPACE). Linking this TU
// alongside libstanli and test_rapidjson_ns.cpp verifies that stanli's
// stanli_rapidjson isolation avoids ODR clashes with stock ::rapidjson.
#include <rapidjson/document.h>
#include <rapidjson/reader.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

#include <string>

#ifdef RAPIDJSON_ASSERT_THROWS
#error "stock TU must not see stanli's RAPIDJSON_ASSERT_THROWS"
#endif

namespace stanli_test {

bool stock_rapidjson_roundtrip(const std::string& json, double* out_y,
                               std::string* out_written) {
  rapidjson::Document doc;
  constexpr unsigned kFlags = rapidjson::kParseNanAndInfFlag |
                              rapidjson::kParseValidateEncodingFlag |
                              rapidjson::kParseFullPrecisionFlag;
  doc.Parse<kFlags>(json.c_str(), json.size());
  if (doc.HasParseError() || !doc.IsObject()) return false;
  const auto it = doc.FindMember("y");
  if (it == doc.MemberEnd() || !it->value.IsNumber()) return false;
  if (out_y != nullptr) *out_y = it->value.GetDouble();

  rapidjson::StringBuffer buf;
  rapidjson::Writer<rapidjson::StringBuffer, rapidjson::UTF8<>,
                    rapidjson::UTF8<>, rapidjson::CrtAllocator,
                    rapidjson::kWriteNanAndInfFlag>
      writer(buf);
  doc.Accept(writer);
  if (out_written != nullptr)
    out_written->assign(buf.GetString(), buf.GetSize());
  return true;
}

}  // namespace stanli_test
