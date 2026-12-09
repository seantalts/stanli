// CompileOptions::dump_passes: a numbered dump of each lowering stage, so
// consecutive stages can be diffed. Direct lowering dumps one stage, the
// input MIR. The dumps are a debugging aid, so the property that matters
// most is that turning them on does not change what is compiled.
#include "env_helpers.hpp"
#include "lowering_digest.hpp"
#include "stdout_capture.hpp"
#include <stanli/compile.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int failures = 0;
static void expect(const std::string& what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

static std::string slurp(const std::filesystem::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static std::vector<std::string> listing(const std::filesystem::path& dir) {
  std::vector<std::string> names;
  if (!std::filesystem::exists(dir)) return names;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    names.push_back(e.path().filename().string());
  std::sort(names.begin(), names.end());
  return names;
}

static const char* kExpected[] = {"00-mir.txt"};

stanli::CompiledModel compile_dumping(const std::string& mir,
                                      const stanli::DataMap& data,
                                      const std::string& dir,
                                      const std::string& stages = "") {
  stanli::CompileOptions options;
  options.dump_passes = dir;
  options.dump_stages = stages;
  return stanli::compile_model(mir, data, 1, options);
}

// STANLI_DUMP_PASSES and STANLI_DUMP_STAGES select what the options do.
int environment_switches(const std::string& mir, const stanli::DataMap& data,
                         const std::filesystem::path& root) {
  const std::filesystem::path typed = root / "typed";
  const std::filesystem::path from_env = root / "env";
  compile_dumping(mir, data, typed.string(), "mir,log_prob:lower");
  test_setenv("STANLI_DUMP_PASSES", from_env.string().c_str(), 1);
  test_setenv("STANLI_DUMP_STAGES", "mir,log_prob:lower", 1);
  stanli::compile_model(mir, data);
  test_unsetenv("STANLI_DUMP_PASSES");
  test_unsetenv("STANLI_DUMP_STAGES");
  expect("the switches dump what the options dump",
         listing(from_env) == listing(typed) && !listing(typed).empty());
  std::filesystem::remove_all(root);
  if (failures == 0) std::printf("test_pass_dump --switches OK\n");
  return failures == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  using namespace stanli;

  const DataMap data =
      DataMap::from_json_file("tests/fixtures/arr2d_rowrange.json");
  const std::string mir = slurp("tests/fixtures/arr2d_rowrange.mir");

  const std::filesystem::path root =
      std::filesystem::temp_directory_path() / "stanli_pass_dump_test";
  std::filesystem::remove_all(root);
  if (argc > 1 && std::string(argv[1]) == "--switches")
    return environment_switches(mir, data, root);

  CompiledModel plain = compile_model(mir, data);

  const std::filesystem::path on_dir = root / "on";
  CompiledModel dumped = compile_dumping(mir, data, on_dir.string());

  const std::vector<std::string> got = listing(on_dir);
  const std::vector<std::string> want(std::begin(kExpected),
                                      std::end(kExpected));
  expect("stage file names", got == want);
  if (got != want)
    for (const std::string& n : got) std::printf("  got %s\n", n.c_str());

  for (const std::string& n : got)
    expect("non-empty " + n, !slurp(on_dir / n).empty());

  expect("00-mir.txt is the input mir", slurp(on_dir / "00-mir.txt") == mir);

  compile_model(mir, data);
  expect("no dumps without the option", listing(on_dir) == want);

  const auto listing_with = [&](const char* stages, const char* name) {
    const std::filesystem::path dir = root / name;
    compile_dumping(mir, data, dir.string(), stages);
    return listing(dir);
  };

  // A filter keeps the stages that it names and drops the rest.
  expect("mir is selectable",
         listing_with("mir,log_prob:lower", "mir") == want);
  expect("a stage that is not reached selects nothing",
         listing_with("log_prob:lower", "unreached").empty());
  expect("all selects every stage", listing_with("all", "all") == want);

  std::string captured;
  {
    stanli_test::StdoutCapture capture;
    compile_dumping(mir, data, "-", "mir");
    captured = capture.finish();
  }

  std::vector<std::string> banners;
  std::istringstream lines(captured);
  for (std::string line; std::getline(lines, line);)
    if (line.rfind(";; ", 0) == 0) banners.push_back(line);
  expect("stdout banners are balanced",
         banners == std::vector<std::string>{";; mir", ";; end mir"});
  expect("stdout mode makes no directory", !std::filesystem::exists("-"));

  // describe hashes both programs field by field, and describe_values
  // evaluates them at fixed points.
  const std::string a = lowering_digest::describe(plain) +
                        lowering_digest::describe_values(plain);
  const std::string b = lowering_digest::describe(dumped) +
                        lowering_digest::describe_values(dumped);
  expect("dumping does not change the compiled programs", a == b && !a.empty());

  std::filesystem::remove_all(root);
  if (failures == 0) std::printf("test_pass_dump OK\n");
  return failures == 0 ? 0 : 1;
}
