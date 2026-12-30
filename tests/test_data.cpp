// JSON data loading (CmdStan conventions): scalars, arrays, nested arrays,
// and the same map built from a Stan var_context instead.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>

#include "../runtime/src/data_document.hpp"

#include <stan/io/dump.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

static void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

int main() {
  using stanli::DataMap;

  DataMap d = DataMap::from_json_file("tests/fixtures/eight_schools.json");
  check(d.at("J").is_int && d.at("J").i[0] == 8, "J int 8");
  check(d.at("y").r.size() == 8 && d.at("y").r[0] == 28 && d.at("y").r[2] == -3,
        "y values");
  check(d.at("sigma").dims.size() == 1 && d.at("sigma").dims[0] == 8,
        "sigma dims");

  // Match CmdStan's streaming reader on malformed arrays and value types.
  for (const char* bad :
       {"{\"x\":[[1,2],[3]]}", "{\"x\":[1,[2]]}", "{\"x\":true}",
        "{\"x\":null}", "{\"x\":1} garbage"}) {
    bool rejected = false;
    try {
      DataMap::from_json(bad);
    } catch (const std::exception&) {
      rejected = true;
    }
    check(rejected, "malformed JSON data rejected");
  }

  // Inf followed by an exponent fails an assertion inside rapidjson. CmdStan
  // aborts on it; release builds without the assertion read 0 instead.
  for (const char* bad :
       {"{\"y\": Infe1}", "{\"y\": -Infe0}", "{\"a\": -Infe0.0]}"}) {
    std::string message;
    try {
      DataMap::from_json(bad);
    } catch (const std::exception& e) {
      message = e.what();
    }
    check(message.find("Error in JSON parsing") != std::string::npos,
          std::string(bad) + " rejected as a parse error: " + message);
  }

  // Mixed int/real detection + matrices as nested arrays (row-major).
  DataMap m = DataMap::from_json(R"({
    "n": 3, "x": 2.5, "v": [1, 2, 3],
    "M": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
    "yi": [0, 1, 1]
  })");
  check(m.at("n").is_int, "n is int");
  check(!m.at("x").is_int && m.at("x").r[0] == 2.5, "x real");
  check(m.at("v").is_int && m.at("v").i.size() == 3, "int array stays int");
  // Column-major: M = [[1,2],[3,4],[5,6]] stores as 1,3,5,2,4,6.
  check(m.at("M").dims.size() == 2 && m.at("M").dims[0] == 3 &&
            m.at("M").dims[1] == 2 && m.at("M").r.size() == 6 &&
            m.at("M").r[1] == 3.0 && m.at("M").r[3] == 2.0,
        "matrix column-major with dims");
  check(m.at("yi").is_int && m.at("yi").i[2] == 1, "yi int array");

  // Empty leaves retain their zero-width dimension.  Stan models commonly
  // receive array[N] vector[0] when an optional predictor count is zero.
  DataMap z = DataMap::from_json(R"({
    "Z2": [[], [], []],
    "Z3": [[[], []], [[], []]]
  })");
  check(z.at("Z2").dims == std::vector<int64_t>({3, 0}) &&
            z.at("Z2").r.empty() && z.at("Z2").i.empty(),
        "JSON zero-width matrix shape");
  check(z.at("Z3").dims == std::vector<int64_t>({2, 2, 0}) &&
            z.at("Z3").r.empty() && z.at("Z3").i.empty(),
        "JSON nested zero-width shape");

  // Non-finite reals, in both spellings CmdStan's JSON reader accepts: the
  // bare tokens rapidjson's kParseNanAndInfFlag allows, and the quoted forms
  // json_data_handler::string() maps.
  DataMap nf = DataMap::from_json(R"({
    "a": Infinity, "b": -Infinity, "c": NaN, "d": Inf, "e": -Inf,
    "qa": "Infinity", "qb": "-Infinity", "qc": "NaN", "qd": "Inf",
    "qe": "-Inf"
  })");
  const double inf = std::numeric_limits<double>::infinity();
  for (const std::string& p : {std::string(""), std::string("q")}) {
    check(!nf.at(p + "a").is_int && nf.at(p + "a").r[0] == inf, p + "a +Inf");
    check(nf.at(p + "b").r[0] == -inf, p + "b -Inf");
    check(std::isnan(nf.at(p + "c").r[0]), p + "c NaN");
    check(nf.at(p + "d").r[0] == inf, p + "d Inf");
    check(nf.at(p + "e").r[0] == -inf, p + "e -Inf");
  }

  DataMap nfa = DataMap::from_json(R"({
    "v": [1, Infinity, 3],
    "M": [[1.0, Infinity], [NaN, 4.0]],
    "A": [[[1, -Infinity]]],
    "Info": 7, "NaNny": [1, 2]
  })");
  check(!nfa.at("v").is_int && nfa.at("v").r[1] == inf && nfa.at("v").r[2] == 3,
        "Infinity demotes an otherwise-int array to real");
  check(nfa.at("v").i.empty(), "no int mirror for a non-finite array");
  check(nfa.at("M").dims == std::vector<int64_t>({2, 2}) &&
            nfa.at("M").r[2] == inf && std::isnan(nfa.at("M").r[1]),
        "non-finite matrix stays column-major");
  check(nfa.at("A").dims == std::vector<int64_t>({1, 1, 2}) &&
            nfa.at("A").r[1] == -inf,
        "non-finite N-D array");
  check(nfa.at("Info").is_int && nfa.at("Info").i[0] == 7 &&
            nfa.at("NaNny").is_int,
        "token spellings inside keys are not values");

  bool bad_string = false;
  try {
    (void)DataMap::from_json(R"({"s": "hello"})");
  } catch (const std::exception& e) {
    bad_string = std::string(e.what()).find("s") != std::string::npos;
  }
  check(bad_string, "a non-token string is still rejected");

  bool bad_null = false;
  try {
    (void)DataMap::from_json(R"({"s": null})");
  } catch (const std::exception&) {
    bad_null = true;
  }
  check(bad_null, "null is still rejected");

  // Structural guards against Stan json_data_handler OOB / key_stack
  // corruption, silent mis-shaping, and stack overflow.
  {
    const std::string repro(
        "{\"y\":[ 1, 2,{\"4\": [[1,{\n}]]], \"\"{s\0\0]\":]}", 41);
    const std::string deep_nest = "{\"y\": " + std::string(10000, '[') + "1" +
                                  std::string(10000, ']') + "}";
    const std::vector<std::pair<std::string, std::string>> malformed = {
        {"fuzz reproducer", repro},
        {"empty object in array", R"({"y": [{}]})"},
        {"deep empty object in array", R"({"y": [{"1": [[{}]]}]})"},
        {"empty tuple", R"({"t": {}})"},
        {"empty nested tuple", R"({"t": {"1": {}, "2": 1}})"},
        {"empty nested object under non-Stan key", R"({"_meta": [{}]})"},
        {"mixed scalar and object", R"({"y": [1, {"1": 2}]})"},
        {"mixed object and scalar", R"({"y": [{"1": 2}, 1]})"},
        {"mixed array and object", R"({"y": [[1], {"1": 2}]})"},
        {"mixed object and array", R"({"y": [{"1": 2}, [1]]})"},
        {"mixed sibling subarrays", R"({"y": [[1], [{"1": 2}]]})"},
        {"mixed sibling subarrays rev", R"({"y": [[{"1": 2}], [1]]})"},
        {"embedded NUL in Inf string", R"({"x": "Inf\u0000tail"})"},
        {"embedded NUL in top-level key", R"({"x\u0000y": 9})"},
        {"embedded NUL in tuple key", R"({"t": {"1\u0000x": 1}})"},
        {"sibling depth 3 vs 2", R"({"y": [[[1]], [1]]})"},
        {"sibling depth 2 vs 3", R"({"y": [[1], [[2]]]})"},
        {"sibling depth empty vs 3", R"({"y": [[], [[1]]]})"},
        {"sibling depth 3 empty vs 2 empty", R"({"y": [[[]], []]})"},
        {"sibling depth 2 empty vs 3 empty", R"({"y": [[], [[]]]})"},
        {"tuple array slot scalar vs array",
         R"({"y": [{"1": 1}, {"1": [1]}]})"},
        {"tuple array slot array vs scalar",
         R"({"y": [{"1": [1]}, {"1": 1}]})"},
        {"tuple array slot rank 1 vs rank 2",
         R"({"y": [{"1": [1]}, {"1": [[1]]}]})"},
        {"tuple array slot rank 2 vs rank 1",
         R"({"y": [{"1": [[1]]}, {"1": [1]}]})"},
        {"tuple array mismatched keys", R"({"y": [{"1": 1}, {"2": 1}]})"},
        {"tuple array missing key", R"({"y": [{"1": 1, "2": 2}, {"1": 1}]})"},
        {"duplicate key in tuple", R"({"t": {"1": 1, "1": 2}})"},
        {"duplicate key in tuple array", R"({"y": [{"1": 1, "1": 2}]})"},
        {"non-object root array", R"([1])"},
        {"non-object root empty array", R"([])"},
        {"non-object root array of objects", R"([{"1": 1}])"},
        {"deep nesting 10000", deep_nest},
    };
    for (const auto& [label, payload] : malformed) {
      bool rejected = false;
      try {
        (void)DataMap::from_json(payload);
      } catch (const std::exception&) {
        rejected = true;
      }
      check(rejected, label + " rejected");
    }

    // Error messages include top-level variable name and clear root errors.
    {
      std::string msg;
      try {
        (void)DataMap::from_json(R"({"myvar": [[1], [{"1": 2}]]})");
      } catch (const std::exception& e) {
        msg = e.what();
      }
      check(msg.find("myvar") != std::string::npos,
            "filter error message includes variable name: " + msg);
    }
    {
      std::string msg;
      try {
        (void)DataMap::from_json("[1]");
      } catch (const std::exception& e) {
        msg = e.what();
      }
      check(msg.find("expecting JSON object") != std::string::npos,
            "non-object root reports expecting JSON object: " + msg);
    }

    // Valid empty root, non-finite arrays, tuples, nested tuples, arrays of
    // tuples, and empty arrays.
    DataMap empty = DataMap::from_json("{}");
    check(empty.entries().empty(), "empty root object allowed");

    DataMap nf_mix =
        DataMap::from_json(R"({"y": [1, "Inf"], "M": [[1, 2], [3.5, "NaN"]]})");
    check(!nf_mix.at("y").is_int && nf_mix.at("y").r.size() == 2 &&
              nf_mix.at("y").r[0] == 1.0 && nf_mix.at("y").r[1] == inf,
          "mixed int and Inf string array");
    check(!nf_mix.at("M").is_int &&
              nf_mix.at("M").dims == std::vector<int64_t>({2, 2}) &&
              nf_mix.at("M").r[1] == 3.5 && std::isnan(nf_mix.at("M").r[3]),
          "mixed int/real/NaN matrix");

    DataMap nested_tup =
        DataMap::from_json(R"({"t": {"1": {"1": 1, "2": 2.5}, "2": 3}})");
    check(nested_tup.at("t.1.1").is_int && nested_tup.at("t.1.1").i[0] == 1 &&
              !nested_tup.at("t.1.2").is_int &&
              nested_tup.at("t.1.2").r[0] == 2.5 &&
              nested_tup.at("t.2").is_int && nested_tup.at("t.2").i[0] == 3,
          "nested tuple");

    DataMap tup_arr =
        DataMap::from_json(R"({"t": {"1": [1, 2], "2": [3, 4]}})");
    check(tup_arr.at("t.1").is_int &&
              tup_arr.at("t.1").dims == std::vector<int64_t>{2} &&
              tup_arr.at("t.1").i == std::vector<int>({1, 2}) &&
              tup_arr.at("t.2").i == std::vector<int>({3, 4}),
          "tuple holding arrays");

    DataMap aot = DataMap::from_json(
        R"({"t": [{"1": 1, "2": [1.0, 2.0]}, {"1": 3, "2": [4.0, 5.0]}]})");
    check(aot.at("t.1").is_int && aot.at("t.1").dims == std::vector<int64_t>{2},
          "array of tuples int slot");
    check(!aot.at("t.2").is_int &&
              aot.at("t.2").dims == std::vector<int64_t>({2, 2}),
          "array of tuples array slot");

    DataMap aot2d = DataMap::from_json(R"({"t": [[{"1": 1}], [{"1": 2}]]})");
    check(aot2d.at("t.1").is_int &&
              aot2d.at("t.1").dims == std::vector<int64_t>({2, 1}) &&
              aot2d.at("t.1").i == std::vector<int>({1, 2}),
          "array of arrays of tuples");

    DataMap empties = DataMap::from_json(R"({"t": [], "y": [[], []]})");
    check(empties.at("t").dims == std::vector<int64_t>{0} &&
              empties.at("t").i.empty() &&
              empties.at("y").dims == std::vector<int64_t>({2, 0}) &&
              empties.at("y").i.empty(),
          "empty 1D and 2D arrays");

    // BridgeStan document path: parse_data_document + data_from_document.
    {
      auto valid_doc = stanli::parse_data_document(
          R"({"x": 42, "t": [{"1": 1}, {"1": 2}]})");
      DataMap from_doc = stanli::data_from_document(valid_doc);
      check(from_doc.at("x").is_int && from_doc.at("x").i[0] == 42 &&
                from_doc.at("t.1").dims == std::vector<int64_t>{2},
            "data_from_document valid");

      for (const std::string& bad_doc_json :
           {std::string(R"({"y": [{}]})"),
            std::string(R"({"y": [[1], [{"1": 2}]]})"),
            std::string(R"({"y": [{"1": 1}, {"2": 1}]})"), deep_nest}) {
        bool rejected = false;
        try {
          auto bad_doc = stanli::parse_data_document(bad_doc_json);
          (void)stanli::data_from_document(bad_doc);
        } catch (const std::exception&) {
          rejected = true;
        }
        check(rejected, "data_from_document rejects malformed input");
      }
    }

    // File path: DataMap::from_json_file on malformed and valid temp files.
    {
      const auto tmp_dir = std::filesystem::temp_directory_path();
      const auto tag =
          std::to_string((unsigned long long)std::chrono::steady_clock::now()
                             .time_since_epoch()
                             .count()) +
          "_" +
          std::to_string(
              (unsigned long long)std::hash<const void*>{}(&tmp_dir));
      const auto valid_path =
          tmp_dir / ("stanli_test_data_valid_" + tag + ".json");
      const auto bad_path = tmp_dir / ("stanli_test_data_bad_" + tag + ".json");
      {
        std::ofstream f(valid_path);
        f << R"({"a": [1, 2], "t": {"1": 3}})";
      }
      {
        std::ofstream f(bad_path);
        f << R"({"y": [{}]})";
      }
      DataMap fvalid = DataMap::from_json_file(valid_path.string());
      check(fvalid.at("a").dims == std::vector<int64_t>{2} &&
                fvalid.at("t.1").i[0] == 3,
            "from_json_file valid");
      bool file_rejected = false;
      try {
        (void)DataMap::from_json_file(bad_path.string());
      } catch (const std::exception&) {
        file_rejected = true;
      }
      check(file_rejected, "from_json_file rejects malformed nested {}");
      std::filesystem::remove(valid_path);
      std::filesystem::remove(bad_path);
    }

    // Parameter init path: unconstrain_inits_json on valid and malformed JSON.
    {
      stanli::CompiledModel empty_model;
      for (const char* valid_init :
           {R"({"x": 1})", static_cast<const char*>(nullptr)}) {
        std::string msg;
        try {
          stanli::unconstrain_inits_json(empty_model, valid_init, nullptr);
        } catch (const std::exception& e) {
          msg = e.what();
        }
        check(msg.find("no inverse parameter transforms") != std::string::npos,
              "unconstrain_inits_json accepts valid JSON before transform: " +
                  msg);
      }

      for (const char* bad_init :
           {R"({"y": [{}]})", R"({"y": [1, {"1": 2}]})"}) {
        std::string msg;
        try {
          stanli::unconstrain_inits_json(empty_model, bad_init, nullptr);
        } catch (const std::exception& e) {
          msg = e.what();
        }
        check(msg.find("Error in JSON parsing") != std::string::npos,
              std::string("unconstrain_inits_json rejects ") + bad_init + ": " +
                  msg);
      }
    }
  }

  // A var_context keeps reals and ints under separate name lists, and its
  // flat values are already column-major -- the same layout the JSON reader
  // produces -- so the conversion copies rather than reorders.
  std::istringstream dumped(
      "n <- 4\n"
      "x <- 1.5\n"
      "rv <- c(0.5, -1.25, 3.75)\n"
      "iv <- c(7, -2, 0)\n"
      "R <- structure(c(1.5, 3.5, 5.5, 2.5, 4.5, 6.5), .Dim = c(3, 2))\n"
      "I <- structure(c(1, 4, 2, 5, 3, 6), .Dim = c(2, 3))\n"
      "RA <- structure(c(0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5),"
      " .Dim = c(2, 2, 2))\n"
      "Z <- structure(c(), .Dim = c(2, 0, 3))\n");
  stan::io::dump ctx(dumped);
  DataMap c = DataMap::from_var_context(ctx);
  check(c.at("n").is_int && c.at("n").i == std::vector<int>{4} &&
            c.at("n").r == std::vector<double>{4.0} && c.at("n").dims.empty(),
        "var_context int scalar");
  check(!c.at("x").is_int && c.at("x").r == std::vector<double>{1.5} &&
            c.at("x").dims.empty(),
        "var_context real scalar");
  check(!c.at("rv").is_int && c.at("rv").dims == std::vector<int64_t>{3} &&
            c.at("rv").r == std::vector<double>({0.5, -1.25, 3.75}),
        "var_context real array");
  // Ints are usable as reals, the invariant set_int_array keeps.
  check(c.at("iv").is_int && c.at("iv").dims == std::vector<int64_t>{3} &&
            c.at("iv").i == std::vector<int>({7, -2, 0}) &&
            c.at("iv").r == std::vector<double>({7, -2, 0}),
        "var_context int array");
  check(c.at("R").dims == std::vector<int64_t>({3, 2}) &&
            c.at("R").r == std::vector<double>({1.5, 3.5, 5.5, 2.5, 4.5, 6.5}),
        "var_context matrix stays column-major");
  check(c.at("I").is_int && c.at("I").dims == std::vector<int64_t>({2, 3}) &&
            c.at("I").i == std::vector<int>({1, 4, 2, 5, 3, 6}),
        "var_context int matrix");
  check(!c.at("RA").is_int &&
            c.at("RA").dims == std::vector<int64_t>({2, 2, 2}) &&
            c.at("RA").r.size() == 8 && c.at("RA").r[7] == 7.5,
        "var_context 3-D real array");
  check(
      c.at("Z").dims == std::vector<int64_t>({2, 0, 3}) && c.at("Z").r.empty(),
      "var_context zero-sized array");
  check(!c.has("absent"), "var_context copies only what it holds");

  bool threw = false;
  try {
    (void)m.at("absent");
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("absent") != std::string::npos;
  }
  check(threw, "missing name reported");

  // Embedded raw NUL bytes and trailing bytes after a complete root must be
  // rejected on length-aware string and file APIs.
  auto expect_json_reject = [&](const std::string& bad, const char* label) {
    bool rejected = false;
    try {
      (void)DataMap::from_json(bad);
    } catch (const std::exception&) {
      rejected = true;
    }
    check(rejected, label);
  };
  {
    const char raw_nul_garbage[] = "{\"x\":1}\0THIS IS NOT JSON";
    expect_json_reject(
        std::string(raw_nul_garbage, sizeof(raw_nul_garbage) - 1),
        "from_json rejects embedded NUL with trailing garbage");
    const char raw_nul_end[] = "{\"x\":1}\0";
    expect_json_reject(std::string(raw_nul_end, sizeof(raw_nul_end) - 1),
                       "from_json rejects trailing raw NUL");
    const char ws_raw_nul[] = "{\"x\":1}  \n\0";
    expect_json_reject(std::string(ws_raw_nul, sizeof(ws_raw_nul) - 1),
                       "from_json rejects whitespace followed by raw NUL");
    expect_json_reject("{\"x\":1} 2", "from_json rejects trailing token");

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto tag =
        std::to_string((unsigned long long)std::chrono::steady_clock::now()
                           .time_since_epoch()
                           .count()) +
        "_" +
        std::to_string(
            (unsigned long long)std::hash<const void*>{}(raw_nul_garbage));
    const auto tmp_path = tmp_dir / ("stanli_test_data_nul_" + tag + ".json");
    const std::string tmp_path_str = tmp_path.string();
    std::FILE* f = std::fopen(tmp_path_str.c_str(), "wb");
    check(f != nullptr, "open temp file for raw NUL JSON test");
    if (f) {
      const size_t nbytes = sizeof(raw_nul_garbage) - 1;
      const size_t wrote = std::fwrite(raw_nul_garbage, 1, nbytes, f);
      const int closed = std::fclose(f);
      check(wrote == nbytes && closed == 0,
            "write temp file for raw NUL JSON test");
      bool file_rejected = false;
      try {
        (void)DataMap::from_json_file(tmp_path_str);
      } catch (const std::exception&) {
        file_rejected = true;
      }
      std::error_code ec;
      std::filesystem::remove(tmp_path, ec);
      check(file_rejected,
            "from_json_file rejects embedded NUL with trailing garbage");
    }
  }

  return finish("test_data");
}
