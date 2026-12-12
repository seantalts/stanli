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
#include <cstring>
#include <memory>
#include <sstream>
#include <vector>

namespace stanli {
namespace {

constexpr unsigned kDataParseFlags =
    stanli_rapidjson::kParseNanAndInfFlag |
    stanli_rapidjson::kParseValidateEncodingFlag |
    stanli_rapidjson::kParseFullPrecisionFlag;

bool is_valid_stan_varname(const char* s, size_t len) {
  if (len == 0) return false;
  auto is_alpha = [](unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
  };
  auto is_ident = [&](unsigned char c) {
    return is_alpha(c) || (c >= '0' && c <= '9') || c == '_';
  };
  if (!is_alpha(static_cast<unsigned char>(s[0]))) return false;
  for (size_t i = 1; i < len; ++i) {
    if (!is_ident(static_cast<unsigned char>(s[i]))) return false;
  }
  return true;
}

// Guards stan::json::json_data_handler against malformed structures that
// corrupt its key_stack or underflow dims.cur_dim in end_array():
//  - Nested empty objects ({}) never push a key, yet json_data_handler's
//    end_object() unconditionally pops key_stack, desynchronizing subsequent
//    end_array() calls and indexing dims[-1].
//  - Heterogeneous arrays (mixing scalars, sub-arrays, and objects) mutate
//    slot_types_map mid-array and leave dims/values inconsistent.
//  - Non-Stan top-level keys (invalid Stan identifiers) are skipped here so
//    nested empty objects inside ignored metadata cannot pop key_stack.
//  - Strings and keys are forwarded with their explicit lengths so embedded
//    NUL bytes (\u0000) are not silently truncated.
struct JsonFilter {
  enum class ElemKind { None, Scalar, Array, Object };
  struct Frame {
    bool is_object;
    ElemKind elem_kind = ElemKind::None;
    ElemKind leaf_kind = ElemKind::None;
    bool has_member = false;
  };

  explicit JsonFilter(stan::json::json_data_handler& h) : h_(h) {}

  bool fail(const char* msg) {
    error_message_ = msg;
    return false;
  }

  bool record_element(ElemKind kind) {
    if (stack_.empty()) {
      return fail("expecting start of object ({) or array ([)");
    }
    Frame& top = stack_.back();
    if (top.is_object) return true;
    if (top.elem_kind != ElemKind::None && top.elem_kind != kind) {
      return fail("mixed element types in array");
    }
    top.elem_kind = kind;
    if (kind == ElemKind::Scalar || kind == ElemKind::Object) {
      if (top.leaf_kind != ElemKind::None && top.leaf_kind != kind) {
        return fail("mixed element types in array");
      }
      top.leaf_kind = kind;
    }
    return true;
  }

  bool skip_scalar() {
    if (skip_depth_ == 0) skip_value_ = false;
    return true;
  }

  bool Null() {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.null();
    return true;
  }
  bool Bool(bool b) {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.boolean(b);
    return true;
  }
  bool Int(int i) {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_int(i);
    return true;
  }
  bool Uint(unsigned u) {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_unsigned_int(u);
    return true;
  }
  bool Int64(int64_t i) {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_int64(i);
    return true;
  }
  bool Uint64(uint64_t u) {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_unsigned_int64(u);
    return true;
  }
  bool Double(double d) {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_double(d);
    return true;
  }
  bool RawNumber(const char*, stanli_rapidjson::SizeType, bool) {
    return true;
  }
  bool String(const char* str, stanli_rapidjson::SizeType len, bool) {
    if (skip_value_) return skip_scalar();
    if (!record_element(ElemKind::Scalar)) return false;
    h_.string(std::string(str, len));
    return true;
  }
  bool StartObject() {
    if (skip_value_) {
      ++skip_depth_;
      return true;
    }
    if (!stack_.empty() && !record_element(ElemKind::Object)) return false;
    error_message_.clear();
    stack_.push_back(Frame{/*is_object=*/true});
    h_.start_object();
    return true;
  }
  bool Key(const char* str, stanli_rapidjson::SizeType len, bool) {
    if (skip_value_) return true;
    if (stack_.empty()) {
      return fail("expecting start of object ({) or array ([)");
    }
    if (stack_.size() == 1 && !is_valid_stan_varname(str, len)) {
      skip_value_ = true;
      skip_depth_ = 0;
      return true;
    }
    if (std::memchr(str, '\0', len) != nullptr) {
      return fail("embedded NUL byte in key");
    }
    stack_.back().has_member = true;
    h_.key(std::string(str, len));
    return true;
  }
  bool EndObject(stanli_rapidjson::SizeType member_count) {
    if (skip_value_) {
      --skip_depth_;
      if (skip_depth_ == 0) skip_value_ = false;
      return true;
    }
    if (stack_.empty()) return fail("unexpected end of object");
    const bool is_nested = stack_.size() > 1;
    const bool empty = member_count == 0 || !stack_.back().has_member;
    if (is_nested && empty) {
      return fail("empty object is not allowed in Stan JSON data");
    }
    stack_.pop_back();
    h_.end_object();
    return true;
  }
  bool StartArray() {
    if (skip_value_) {
      ++skip_depth_;
      return true;
    }
    if (!stack_.empty() && !record_element(ElemKind::Array)) return false;
    error_message_.clear();
    stack_.push_back(Frame{/*is_object=*/false});
    h_.start_array();
    return true;
  }
  bool EndArray(stanli_rapidjson::SizeType) {
    if (skip_value_) {
      --skip_depth_;
      if (skip_depth_ == 0) skip_value_ = false;
      return true;
    }
    if (stack_.empty()) return fail("unexpected end of array");
    const ElemKind child_leaf = stack_.back().leaf_kind;
    stack_.pop_back();
    if (child_leaf != ElemKind::None && !stack_.empty() &&
        !stack_.back().is_object) {
      if (stack_.back().leaf_kind != ElemKind::None &&
          stack_.back().leaf_kind != child_leaf) {
        return fail("mixed element types in array");
      }
      stack_.back().leaf_kind = child_leaf;
    }
    h_.end_array();
    return true;
  }

  stan::json::json_data_handler& h_;
  std::vector<Frame> stack_;
  bool skip_value_ = false;
  size_t skip_depth_ = 0;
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
