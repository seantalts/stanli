#include "../tools/stanc_process.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

#ifdef _WIN32
const char* const kPortableName = "stanli-compile.exe";
#else
const char* const kPortableName = "stanli-compile";
#endif

void set_path(const std::string& value) {
#ifdef _WIN32
  _putenv_s("PATH", value.c_str());
#else
  setenv("PATH", value.c_str(), 1);
#endif
}

fs::path install_fake(const fs::path& self, const fs::path& target) {
  fs::copy_file(self, target);
  fs::permissions(
      target,
      fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
      fs::perm_options::add);
  return target;
}

std::string error_from(const std::function<void()>& compile) {
  try {
    compile();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "(no error)";
}

void expect(const std::string& got, const std::string& want, const char* what) {
  if (got != want)
    throw std::runtime_error(std::string(what) + ": got \"" + got +
                             "\", want \"" + want + "\"");
}

}  // namespace

int main(int argc, char** argv) {
  // A copied instance of this test is the fake compiler used by the parent:
  // stanli_check --emit-mir's argument shape, or stanli-compile's.
  // A model whose name contains "bad" fails the way stanc3 does: the
  // message on stderr, a blank line after it, and exit status 1.
  const auto fail = [](const std::string& model) {
    std::cerr << "Semantic error in '" << model << "'\n\n";
    return 1;
  };
  if (argc == 5) {
    if (std::string(argv[1]) != "--emit-mir" ||
        std::string(argv[3]) != "--passes")
      return 2;
    if (std::string(argv[2]).find("bad") != std::string::npos)
      return fail(argv[2]);
    std::cout << "MIR from " << argv[2] << " with " << argv[4] << '\n';
    return 0;
  }
  if (argc == 7 && std::string(argv[1]) == "--model-only" &&
      std::string(argv[2]) == "--filename" &&
      std::string(argv[4]) == "--messages-json") {
    if (std::string(argv[3]) != argv[6]) return 2;
    if (std::string(argv[6]).find("bad") != std::string::npos)
      return fail(argv[3]);
    std::cout << "PORTABLE from " << argv[6] << '\n';
    // stderr is for people; the messages file is what the caller reads.
    std::cerr << "text on stderr\n";
    const std::string model_arg = argv[6];
    std::string payload = "{\"warnings\":[\"fake compiler warning\"]}\n";
    if (model_arg.find("warn_edges") != std::string::npos) {
      payload =
          "{\"extra\":[1,true,false,null,{\"nested\":-2.5e+1}],"
          "\"warnings\":[\"line1\\n\\t\\\"quoted\\\" \\/ \\\\ \\b\\f\\r\","
          "\"ascii \\u0041 bmp \\u00e9 pair \\ud83d\\ude00\"],"
          "\"after\":{\"k\":\"v\"}}\n";
    } else if (model_arg.find("warn_empty") != std::string::npos) {
      payload = " { \"meta\" : 0 , \"warnings\" : [ ] } ";
    } else if (model_arg.find("warn_missing") != std::string::npos) {
      payload = "{\"other\":[]}\n";
    } else if (model_arg.find("warn_trailing") != std::string::npos) {
      payload = "{\"warnings\":[]} extra\n";
    } else if (model_arg.find("warn_bad_type") != std::string::npos) {
      payload = "{\"warnings\":[123]}\n";
    } else if (model_arg.find("warn_bad_surrogate") != std::string::npos) {
      payload = "{\"warnings\":[\"\\ud83d\"]}\n";
    } else if (model_arg.find("warn_deep") != std::string::npos) {
      payload = "{\"skip\":" + std::string(70, '[') + std::string(70, ']') +
                ",\"warnings\":[]}\n";
    }
    std::ofstream(fs::u8path(argv[5])) << payload;
    return 0;
  }
  if (argc != 1) return 2;

  const auto nonce =
      std::chrono::high_resolution_clock::now().time_since_epoch().count();
  const fs::path root = fs::temp_directory_path() /
                        ("stanli stanc ' process " + std::to_string(nonce));
  try {
    fs::create_directories(root / "empty");
    fs::create_directories(root / "on path");
    const fs::path self = fs::absolute(argv[0]);
    const fs::path model = root / "model with ' quote.stan";
    std::ofstream(model)
        << "parameters { real y; } model { y ~ normal(0, 1); }\n";

    const fs::path beside = install_fake(self, root / kPortableName);
    const stanli::StancResult portable =
        stanli::tooling::run_portable_compiler(beside.string(), model.string());
    expect(portable.mir.value_or("(none)"),
           "PORTABLE from " + model.string() + "\n",
           "stanli-compile argument shape");
    expect(portable.warnings.size() == 1 ? portable.warnings[0] : "(not one)",
           "fake compiler warning", "warnings from the messages file");

    const auto run_warn = [&](const char* stem) {
      const fs::path p = root / (std::string(stem) + ".stan");
      std::ofstream(p)
          << "parameters { real y; } model { y ~ normal(0, 1); }\n";
      return stanli::tooling::run_portable_compiler(beside.string(),
                                                    p.string());
    };
    const stanli::StancResult edges = run_warn("warn_edges");
    if (edges.warnings.size() != 2)
      throw std::runtime_error("warn_edges: expected 2 warnings");
    expect(edges.warnings[0], "line1\n\t\"quoted\" / \\ \b\f\r",
           "JSON string escapes");
    expect(edges.warnings[1], "ascii A bmp \xC3\xA9 pair \xF0\x9F\x98\x80",
           "JSON unicode escapes and surrogate pair");
    if (!run_warn("warn_empty").warnings.empty())
      throw std::runtime_error("warn_empty: expected 0 warnings");
    for (const char* bad_stem :
         {"warn_missing", "warn_trailing", "warn_bad_type",
          "warn_bad_surrogate", "warn_deep"}) {
      bool threw = false;
      try {
        (void)run_warn(bad_stem);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      if (!threw)
        throw std::runtime_error(std::string(bad_stem) + ": expected error");
    }

    const fs::path bad = root / "bad model.stan";
    std::ofstream(bad) << "model { y ~ normal(0, 1); }\n";
    expect(error_from([&] {
             stanli::tooling::run_portable_compiler(beside.string(),
                                                    bad.string());
           }),
           "Semantic error in '" + bad.string() + "'",
           "stanli-compile error message");

    const fs::path on_path =
        install_fake(self, root / "on path" / kPortableName);
    set_path((root / "on path").string());
    expect(stanli::tooling::find_portable_compiler(root.string()),
           beside.string(), "stanli-compile beside the directory");
    expect(stanli::tooling::find_portable_compiler((root / "empty").string()),
           on_path.string(), "stanli-compile on PATH");
    set_path((root / "empty").string());
    expect(stanli::tooling::find_portable_compiler((root / "empty").string()),
           "", "no stanli-compile anywhere");

    fs::remove_all(root);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    std::error_code ignored;
    fs::remove_all(root, ignored);
    return 1;
  }
}
