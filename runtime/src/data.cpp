#include <stanli/data.hpp>

#include <stanli/compile.hpp>

#include "data_document.hpp"

#include "rapidjson.hpp"

// Stan's json_data_handler.hpp includes rapidjson_parser.hpp even though it
// does not use it, and rapidjson_parser.hpp hardcodes ::rapidjson:: symbols.
// Guard out rapidjson_parser.hpp here so this TU never references ::rapidjson
// and use a local handler adapter in stanli_rapidjson instead.
#include <cstdint>
#define STAN_IO_JSON_RAPIDJSON_PARSER_HPP
#include <stan/io/json/json_data_handler.hpp>

#include <cstdio>
#include <memory>
#include <sstream>

namespace stanli {
namespace {

constexpr unsigned kDataParseFlags =
    stanli_rapidjson::kParseNanAndInfFlag |
    stanli_rapidjson::kParseValidateEncodingFlag |
    stanli_rapidjson::kParseFullPrecisionFlag;

struct JsonFilter {
  enum class ParsingState { Idle, Started };
  explicit JsonFilter(stan::json::json_data_handler& h) : h_(h) {}
  bool check_start() {
    if (state_ == ParsingState::Idle) {
      error_message_ = "expecting start of object ({) or array ([)";
      return false;
    }
    return true;
  }
  bool Null() {
    h_.null();
    return check_start();
  }
  bool Bool(bool b) {
    h_.boolean(b);
    return check_start();
  }
  bool Int(int i) {
    h_.number_int(i);
    return check_start();
  }
  bool Uint(unsigned u) {
    h_.number_unsigned_int(u);
    return check_start();
  }
  bool Int64(int64_t i) {
    h_.number_int64(i);
    return check_start();
  }
  bool Uint64(uint64_t u) {
    h_.number_unsigned_int64(u);
    return check_start();
  }
  bool Double(double d) {
    h_.number_double(d);
    return check_start();
  }
  bool RawNumber(const char*, stanli_rapidjson::SizeType, bool) { return true; }
  bool String(const char* str, stanli_rapidjson::SizeType, bool) {
    h_.string(str);
    return check_start();
  }
  bool StartObject() {
    state_ = ParsingState::Started;
    error_message_.clear();
    h_.start_object();
    return true;
  }
  bool Key(const char* str, stanli_rapidjson::SizeType, bool) {
    h_.key(str);
    return check_start();
  }
  bool EndObject(stanli_rapidjson::SizeType) {
    h_.end_object();
    return true;
  }
  bool StartArray() {
    state_ = ParsingState::Started;
    error_message_.clear();
    h_.start_array();
    return true;
  }
  bool EndArray(stanli_rapidjson::SizeType) {
    h_.end_array();
    return check_start();
  }

  stan::json::json_data_handler& h_;
  ParsingState state_ = ParsingState::Idle;
  std::string error_message_;
};

std::string parse_error_message(size_t offset,
                                stanli_rapidjson::ParseErrorCode code,
                                const std::string& handler_message) {
  std::ostringstream error;
  error << "Error in JSON parsing at offset " << offset << ": "
        << (handler_message.empty() ? stanli_rapidjson::GetParseError_En(code)
                                    : handler_message);
  return error.str();
}

// Use CmdStan's handler and parser flags, but feed RapidJSON directly instead
// of paying an istream call per character. The handler owns the column-major
// arrays; move them into DataMap rather than copying through var_context.
// `feed` drives the handler's events and returns an error message, empty on
// success.
template <typename Feed>
DataMap read_json(Feed feed) {
  stan::json::vars_map_r reals;
  stan::json::vars_map_i integers;
  stan::json::json_data_handler handler(reals, integers);
  JsonFilter filter(handler);
  handler.start_text();
  const std::string error = feed(filter);
  if (!error.empty()) throw stan::json::json_error(error);
  handler.end_text();
  DataMap data;
  for (auto& [name, value] : reals) {
    if (value.second.empty())
      data.set_real(name, value.first.at(0));
    else
      data.set_real_array(name, std::move(value.first),
                          {value.second.begin(), value.second.end()});
  }
  for (auto& [name, value] : integers) {
    if (value.second.empty())
      data.set_int(name, value.first.at(0));
    else
      data.set_int_array(name, std::move(value.first),
                         {value.second.begin(), value.second.end()});
  }
  return data;
}

template <typename Stream>
DataMap read_json_stream(Stream& input) {
  return read_json([&](JsonFilter& filter) {
    stanli_rapidjson::Reader reader;
    try {
      if (reader.Parse<kDataParseFlags>(input, filter)) return std::string();
    } catch (const RapidjsonAssertion& e) {
      return parse_error_message(input.Tell(),
                                 stanli_rapidjson::kParseErrorValueInvalid, "");
    }
    return parse_error_message(reader.GetErrorOffset(),
                               reader.GetParseErrorCode(),
                               filter.error_message_);
  });
}
}  // namespace

DataMap DataMap::from_json(const std::string& text) {
  stanli_rapidjson::MemoryStream input(text.data(), text.size());
  return read_json_stream(input);
}

DataMap DataMap::from_json_file(const std::string& path) {
  // A deleter type rather than decltype(&std::fclose): glibc declares
  // fclose with attributes that GCC warns a template argument drops.
  struct CloseFile {
    void operator()(std::FILE* f) const { std::fclose(f); }
  };
  std::unique_ptr<std::FILE, CloseFile> file(std::fopen(path.c_str(), "rb"));
  if (!file) throw std::runtime_error("data: cannot open " + path);
  char buffer[65536];
  stanli_rapidjson::FileReadStream input(file.get(), buffer, sizeof(buffer));
  return read_json_stream(input);
}

stanli_rapidjson::Document parse_data_document(const std::string& text) {
  stanli_rapidjson::Document doc;
  // What Document::Parse(text, length) does, with the stream kept so that an
  // assertion can report its offset.
  stanli_rapidjson::MemoryStream bytes(text.data(), text.size());
  stanli_rapidjson::EncodedInputStream<stanli_rapidjson::UTF8<>,
                                       stanli_rapidjson::MemoryStream>
      input(bytes);
  try {
    doc.ParseStream<kDataParseFlags, stanli_rapidjson::UTF8<>>(input);
  } catch (const RapidjsonAssertion&) {
    throw stan::json::json_error(parse_error_message(
        input.Tell(), stanli_rapidjson::kParseErrorValueInvalid, ""));
  }
  if (doc.HasParseError())
    throw stan::json::json_error(parse_error_message(
        doc.GetErrorOffset(), doc.GetParseError(), std::string()));
  return doc;
}

DataMap data_from_document(const stanli_rapidjson::Value& object) {
  return read_json([&](JsonFilter& filter) {
    if (object.Accept(filter)) return std::string();
    return filter.error_message_.empty()
               ? std::string("Error in JSON data: the handler refused it")
               : filter.error_message_;
  });
}

void unconstrain_inits_json(const CompiledModel& cm, const char* json,
                            double* out) {
  const DataMap supplied = DataMap::from_json(json == nullptr ? "{}" : json);
  unconstrain_inits(cm,
                    std::map<std::string, DataMap::Entry>(
                        supplied.entries().begin(), supplied.entries().end()),
                    out);
}

}  // namespace stanli
