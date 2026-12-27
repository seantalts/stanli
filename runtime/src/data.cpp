#include <stanli/data.hpp>

#include <stanli/compile.hpp>
#include <stanli/function_ref.hpp>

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
#include <set>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace stanli {
namespace {

constexpr unsigned kDataParseFlags =
    stanli_rapidjson::kParseNanAndInfFlag |
    stanli_rapidjson::kParseValidateEncodingFlag |
    stanli_rapidjson::kParseFullPrecisionFlag |
    stanli_rapidjson::kParseIterativeFlag;

// Guards stan::json::json_data_handler against malformed structures that
// corrupt its key_stack, underflow dims.cur_dim in end_array(), silently
// mis-shape ragged/heterogeneous arrays, or overflow the stack:
//  - Non-object roots (arrays or bare scalars) are rejected before calling h_.
//  - Nested empty objects ({}) never push a key, yet json_data_handler's
//    end_object() unconditionally pops key_stack, desynchronizing subsequent
//    end_array() calls and indexing dims[-1].
//  - Heterogeneous arrays (mixing scalars, sub-arrays, and objects) and
//    mismatched sibling array depths mutate slot_types_map / slot_dims_map
//    mid-array and leave dims/values inconsistent or silently mis-shaped.
//  - Array-of-tuple elements with mismatched slot keys or slot shapes (scalar
//    vs array, or different array ranks) and duplicate object keys are
//    rejected before forwarding conflicting events to h_.
//  - Nesting depth is bounded (kMaxNestingDepth) to prevent stack overflow in
//    Value::Accept and excessive state growth on pathological inputs.
//  - Strings and keys are forwarded with their explicit lengths, and embedded
//    NUL bytes (\u0000) in keys are rejected.
struct JsonFilter {
  static constexpr size_t kMaxNestingDepth = 256;

  enum class ElemKind { None, Scalar, Array, Object };

  struct SlotShape {
    ElemKind leaf_kind = ElemKind::None;
    int rank = 0;  // 0 for scalar/object, >= 1 for array
  };

  struct Frame {
    bool is_object;
    ElemKind elem_kind = ElemKind::None;
    ElemKind leaf_kind = ElemKind::None;
    int elem_rank = -1;      // rank of elements seen so far (-1 = none)
    int expected_rank = -1;  // required rank of this array (-1 = unconstrained)
    std::string current_key;
    std::set<std::string> seen_keys;
  };

  explicit JsonFilter(stan::json::json_data_handler& h) : h_(h) {}

  bool fail(const std::string& msg) {
    if (!stack_.empty() && stack_[0].is_object &&
        !stack_[0].current_key.empty()) {
      error_message_ = "variable '" + stack_[0].current_key + "': " + msg;
    } else {
      error_message_ = msg;
    }
    return false;
  }

  // Internal collision-free key path using NUL separator (keys never contain
  // NUL because Key() rejects embedded NUL bytes).
  std::string slot_path(size_t count) const {
    std::string path;
    for (size_t i = 0; i < count; ++i) {
      if (stack_[i].is_object && !stack_[i].current_key.empty()) {
        if (!path.empty()) path.push_back('\0');
        path.append(stack_[i].current_key);
      }
    }
    return path;
  }

  std::string current_slot_path() const { return slot_path(stack_.size()); }

  std::string parent_slot_path() const {
    return stack_.empty() ? std::string() : slot_path(stack_.size() - 1);
  }

  // Checks/records a scalar or object value for a nested tuple slot.
  bool check_nested_slot_leaf(ElemKind kind) {
    if (stack_.size() <= 1 || !stack_.back().is_object) return true;
    const std::string path = current_slot_path();
    auto [it, inserted] = slot_shapes_.emplace(path, SlotShape{kind, 0});
    if (!inserted) {
      if (it->second.rank != 0 || (it->second.leaf_kind != ElemKind::None &&
                                   it->second.leaf_kind != kind)) {
        return fail("mismatched value type across tuple elements");
      }
      it->second.leaf_kind = kind;
    }
    return true;
  }

  bool record_element(ElemKind kind) {
    if (stack_.empty()) {
      return fail("expecting JSON object");
    }
    Frame& top = stack_.back();
    if (top.is_object) {
      if (kind == ElemKind::Scalar || kind == ElemKind::Object) {
        return check_nested_slot_leaf(kind);
      }
      return true;
    }
    if (top.elem_kind != ElemKind::None && top.elem_kind != kind) {
      return fail("mixed element types in array");
    }
    if (top.expected_rank >= 1) {
      const bool need_array = top.expected_rank > 1;
      if ((need_array && kind != ElemKind::Array) ||
          (!need_array && kind == ElemKind::Array)) {
        return fail("mismatched array nesting depth");
      }
    }
    top.elem_kind = kind;
    if (kind == ElemKind::Scalar || kind == ElemKind::Object) {
      if (top.leaf_kind != ElemKind::None && top.leaf_kind != kind) {
        return fail("mixed element types in array");
      }
      top.leaf_kind = kind;
      top.elem_rank = 0;
    }
    return true;
  }

  bool Null() {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.null();
    return true;
  }
  bool Bool(bool b) {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.boolean(b);
    return true;
  }
  bool Int(int i) {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_int(i);
    return true;
  }
  bool Uint(unsigned u) {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_unsigned_int(u);
    return true;
  }
  bool Int64(int64_t i) {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_int64(i);
    return true;
  }
  bool Uint64(uint64_t u) {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_unsigned_int64(u);
    return true;
  }
  bool Double(double d) {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.number_double(d);
    return true;
  }
  bool RawNumber(const char*, stanli_rapidjson::SizeType, bool) { return true; }
  bool String(const char* str, stanli_rapidjson::SizeType len, bool) {
    if (!record_element(ElemKind::Scalar)) return false;
    h_.string(std::string(str, len));
    return true;
  }
  bool StartObject() {
    if (stack_.size() >= kMaxNestingDepth) {
      return fail("JSON nesting depth exceeds maximum");
    }
    if (!stack_.empty() && !record_element(ElemKind::Object)) return false;
    stack_.push_back(Frame{/*is_object=*/true});
    h_.start_object();
    return true;
  }
  bool Key(const char* str, stanli_rapidjson::SizeType len, bool) {
    if (stack_.empty() || !stack_.back().is_object) {
      return fail("unexpected key outside object");
    }
    if (std::memchr(str, '\0', len) != nullptr) {
      return fail("embedded NUL byte in key");
    }
    std::string key(str, len);
    Frame& top = stack_.back();
    if (!top.seen_keys.insert(key).second) {
      return fail("duplicate key '" + key + "'");
    }
    if (stack_.size() > 1) {
      const std::string tuple_path = parent_slot_path();
      auto it = tuple_keys_.find(tuple_path);
      if (it != tuple_keys_.end() && it->second.count(key) == 0) {
        return fail("mismatched tuple slot key '" + key + "'");
      }
    }
    top.current_key = key;
    h_.key(key);
    return true;
  }
  bool EndObject(stanli_rapidjson::SizeType member_count) {
    if (stack_.empty() || !stack_.back().is_object) {
      return fail("unexpected end of object");
    }
    const bool is_nested = stack_.size() > 1;
    if (is_nested && member_count == 0) {
      return fail("empty object is not allowed in Stan JSON data");
    }
    if (is_nested) {
      const std::string tuple_path = parent_slot_path();
      auto it = tuple_keys_.find(tuple_path);
      if (it == tuple_keys_.end()) {
        tuple_keys_.emplace(tuple_path, std::move(stack_.back().seen_keys));
      } else if (stack_.back().seen_keys.size() != it->second.size()) {
        return fail("mismatched tuple slots across array elements");
      }
    }
    stack_.pop_back();
    h_.end_object();
    return true;
  }
  bool StartArray() {
    if (stack_.empty()) {
      return fail("expecting JSON object, found array");
    }
    if (stack_.size() >= kMaxNestingDepth) {
      return fail("JSON nesting depth exceeds maximum");
    }
    if (!record_element(ElemKind::Array)) return false;

    Frame child{/*is_object=*/false};
    const Frame& parent = stack_.back();
    if (!parent.is_object) {
      child.leaf_kind = parent.leaf_kind;
      if (parent.elem_rank >= 1) {
        child.expected_rank = parent.elem_rank;
      } else if (parent.expected_rank > 1) {
        child.expected_rank = parent.expected_rank - 1;
      }
    } else if (stack_.size() > 1) {
      const std::string path = current_slot_path();
      auto it = slot_shapes_.find(path);
      if (it != slot_shapes_.end()) {
        if (it->second.rank == 0) {
          return fail("mismatched value type across tuple elements");
        }
        child.expected_rank = it->second.rank;
        child.leaf_kind = it->second.leaf_kind;
      }
    }
    stack_.push_back(std::move(child));
    h_.start_array();
    return true;
  }
  bool EndArray(stanli_rapidjson::SizeType) {
    if (stack_.empty() || stack_.back().is_object) {
      return fail("unexpected end of array");
    }
    const Frame child = std::move(stack_.back());
    stack_.pop_back();
    const int child_rank = (child.elem_rank < 0) ? 1 : (child.elem_rank + 1);
    if (child.expected_rank >= 1 && child_rank != child.expected_rank) {
      return fail("mismatched array nesting depth");
    }
    if (!stack_.empty()) {
      Frame& parent = stack_.back();
      if (!parent.is_object) {
        if (parent.elem_rank >= 1 && parent.elem_rank != child_rank) {
          return fail("mismatched array nesting depth");
        }
        parent.elem_rank = child_rank;
        if (child.leaf_kind != ElemKind::None) {
          if (parent.leaf_kind != ElemKind::None &&
              parent.leaf_kind != child.leaf_kind) {
            return fail("mixed element types in array");
          }
          parent.leaf_kind = child.leaf_kind;
        }
      } else if (stack_.size() > 1) {
        const std::string path = current_slot_path();
        auto it = slot_shapes_.find(path);
        if (it == slot_shapes_.end()) {
          slot_shapes_.emplace(path, SlotShape{child.leaf_kind, child_rank});
        } else {
          if (it->second.rank != child_rank) {
            return fail("mismatched array nesting depth across tuple elements");
          }
          if (child.leaf_kind != ElemKind::None) {
            if (it->second.leaf_kind != ElemKind::None &&
                it->second.leaf_kind != child.leaf_kind) {
              return fail("mismatched value type across tuple elements");
            }
            it->second.leaf_kind = child.leaf_kind;
          }
        }
      }
    }
    h_.end_array();
    return true;
  }

  stan::json::json_data_handler& h_;
  std::vector<Frame> stack_;
  std::unordered_map<std::string, SlotShape> slot_shapes_;
  std::unordered_map<std::string, std::set<std::string>> tuple_keys_;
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

// Single input stream for both memory buffers and FILE* streams so
// stanli_rapidjson::Reader::Parse is instantiated once instead of per stream
// type.
class ByteStream {
 public:
  using Ch = char;

  ByteStream(const char* data, size_t size, bool strip_bom = false)
      : cur_(data), end_(data + size) {
    if (strip_bom && size >= 3 && static_cast<unsigned char>(data[0]) == 0xEF &&
        static_cast<unsigned char>(data[1]) == 0xBB &&
        static_cast<unsigned char>(data[2]) == 0xBF) {
      cur_ += 3;
      offset_ = 3;
    }
  }

  ByteStream(std::FILE* file, char* buf, size_t buf_size)
      : cur_(buf), end_(buf), buf_(buf), buf_size_(buf_size), file_(file) {}

  Ch Peek() {
    if (cur_ == end_ && !refill()) return '\0';
    return *cur_;
  }

  Ch Take() {
    if (cur_ == end_ && !refill()) return '\0';
    ++offset_;
    return *cur_++;
  }

  size_t Tell() const { return offset_; }

  Ch* PutBegin() {
    RAPIDJSON_ASSERT(false);
    return nullptr;
  }
  void Put(Ch) { RAPIDJSON_ASSERT(false); }
  void Flush() { RAPIDJSON_ASSERT(false); }
  size_t PutEnd(Ch*) {
    RAPIDJSON_ASSERT(false);
    return 0;
  }

 private:
  [[gnu::noinline]] bool refill() {
    if (file_ == nullptr || eof_) return false;
    const size_t n = std::fread(buf_, 1, buf_size_, file_);
    if (n == 0) {
      eof_ = true;
      return false;
    }
    cur_ = buf_;
    end_ = buf_ + n;
    return true;
  }

  const char* cur_ = nullptr;
  const char* end_ = nullptr;
  char* buf_ = nullptr;
  size_t buf_size_ = 0;
  std::FILE* file_ = nullptr;
  size_t offset_ = 0;
  bool eof_ = false;
};

// Single handler adapter forwarding RapidJSON parse events to either
// JsonFilter or Document, keeping one Reader::Parse instantiation in data.cpp.
struct JsonDispatch {
  JsonFilter* filter = nullptr;
  stanli_rapidjson::Document* doc = nullptr;

  explicit JsonDispatch(JsonFilter* f) : filter(f) {}
  explicit JsonDispatch(stanli_rapidjson::Document* d) : doc(d) {}

  bool Null() { return filter ? filter->Null() : doc->Null(); }
  bool Bool(bool b) { return filter ? filter->Bool(b) : doc->Bool(b); }
  bool Int(int i) { return filter ? filter->Int(i) : doc->Int(i); }
  bool Uint(unsigned u) { return filter ? filter->Uint(u) : doc->Uint(u); }
  bool Int64(int64_t i) { return filter ? filter->Int64(i) : doc->Int64(i); }
  bool Uint64(uint64_t u) {
    return filter ? filter->Uint64(u) : doc->Uint64(u);
  }
  bool Double(double d) { return filter ? filter->Double(d) : doc->Double(d); }
  bool RawNumber(const char* s, stanli_rapidjson::SizeType len, bool copy) {
    return filter ? filter->RawNumber(s, len, copy)
                  : doc->RawNumber(s, len, copy);
  }
  bool String(const char* s, stanli_rapidjson::SizeType len, bool copy) {
    return filter ? filter->String(s, len, copy) : doc->String(s, len, copy);
  }
  bool StartObject() {
    return filter ? filter->StartObject() : doc->StartObject();
  }
  bool Key(const char* s, stanli_rapidjson::SizeType len, bool copy) {
    return filter ? filter->Key(s, len, copy) : doc->Key(s, len, copy);
  }
  bool EndObject(stanli_rapidjson::SizeType n) {
    return filter ? filter->EndObject(n) : doc->EndObject(n);
  }
  bool StartArray() {
    return filter ? filter->StartArray() : doc->StartArray();
  }
  bool EndArray(stanli_rapidjson::SizeType n) {
    return filter ? filter->EndArray(n) : doc->EndArray(n);
  }
};

// Use CmdStan's handler and parser flags, but feed RapidJSON directly instead
// of paying an istream call per character. The handler owns the column-major
// arrays; move them into DataMap rather than copying through var_context.
// `feed` drives the handler's events and returns an error message, empty on
// success.
DataMap read_json(FunctionRef<std::string(JsonFilter&)> feed) {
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

DataMap read_json_stream(ByteStream& input) {
  return read_json([&](JsonFilter& filter) {
    stanli_rapidjson::Reader reader;
    JsonDispatch dispatch(&filter);
    try {
      if (reader.Parse<kDataParseFlags>(input, dispatch)) return std::string();
    } catch (const RapidjsonAssertion&) {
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
  ByteStream input(text.data(), text.size());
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
  ByteStream input(file.get(), buffer, sizeof(buffer));
  return read_json_stream(input);
}

stanli_rapidjson::Document parse_data_document(const std::string& text) {
  stanli_rapidjson::Document doc;
  ByteStream input(text.data(), text.size(), /*strip_bom=*/true);
  stanli_rapidjson::Reader reader;
  std::string err;
  auto gen = [&](stanli_rapidjson::Document& d) -> bool {
    JsonDispatch dispatch(&d);
    try {
      if (reader.Parse<kDataParseFlags>(input, dispatch)) return true;
    } catch (const RapidjsonAssertion&) {
      err = parse_error_message(input.Tell(),
                                stanli_rapidjson::kParseErrorValueInvalid, "");
      return false;
    }
    err = parse_error_message(reader.GetErrorOffset(),
                              reader.GetParseErrorCode(), std::string());
    return false;
  };
  doc.Populate(gen);
  if (!err.empty()) throw stan::json::json_error(err);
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

void unconstrain_inits_partial_json(const CompiledModel& cm, const char* json,
                                    const double* fallback_q,
                                    size_t fallback_len, double* out,
                                    size_t out_len) {
  const DataMap supplied = DataMap::from_json(json == nullptr ? "{}" : json);
  unconstrain_inits_partial(
      cm,
      std::map<std::string, DataMap::Entry>(supplied.entries().begin(),
                                            supplied.entries().end()),
      fallback_q, fallback_len, out, out_len);
}

}  // namespace stanli
