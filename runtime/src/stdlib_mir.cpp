// The runtime/stdlib program, decoded once from the portable MIR that
// tools/stdlib_emit/gen_stdlib_mir.py committed.
#include <stanli/stdlib_mir.hpp>

#include <stanli/mir_decode.hpp>

#include <algorithm>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>

namespace stanli {

namespace {

// The binary payload of the program's portable MIR.
constexpr unsigned char kMir[] = {
#include "../stdlib/gen/stdlib_mir.inc"
};
// The names of kMir's functions, so that a call of any other function does
// not decode the program.
constexpr std::string_view kNames[] = {
#include "../stdlib/gen/stdlib_names.inc"
};

bool defined(std::string_view name) {
  return std::find(std::begin(kNames), std::end(kNames), name) !=
         std::end(kNames);
}

// The functions point into the program, so a Library is built where it
// stays and cannot be copied or moved.
struct Library {
  mir::Program program;
  std::map<std::string, const mir::FunDef*> funs;
  std::map<std::string, std::vector<const mir::FunDef*>, std::less<>> overloads;
  // The names whose functions have @vjp or call one that does, by name:
  // stdlib_reaches_vjp.
  std::set<std::string, std::less<>> reach_vjp;
  Library();
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
};

Library::Library() {
  program = decode_program_payload(
      std::string_view(reinterpret_cast<const char*>(kMir), sizeof kMir));
  std::set<std::string_view> names;
  for (const mir::FunDef& f : program.fun_defs) {
    funs[mir::function_key(f)] = &f;
    overloads[f.name].push_back(&f);
    names.insert(f.name);
  }
  // A name reaches @vjp when one of its overloads has it, or spells a name
  // that reaches it (collect_names over-approximates the calls).
  std::map<std::string, std::set<std::string>> spelled;
  for (const mir::FunDef& f : program.fun_defs) {
    if (f.vjp_fn()) reach_vjp.insert(f.name);
    for (const mir::Stmt& st : f.body) mir::collect_names(st, &spelled[f.name]);
  }
  for (bool grew = true; grew;) {
    grew = false;
    for (const auto& [name, used] : spelled) {
      if (reach_vjp.count(name)) continue;
      for (const std::string& u : used)
        if (u != name && reach_vjp.count(u) && overloads.count(u)) {
          reach_vjp.insert(name);
          grew = true;
          break;
        }
    }
  }
  // stdlib_names.inc must list exactly the program's functions: a name it
  // left out would hide a stdlib function from every call.
  if (names.size() != std::size(kNames))
    throw std::logic_error(
        "runtime/stdlib: the functions differ from stdlib_names.inc");
  for (std::string_view name : kNames)
    if (!names.count(name))
      throw std::logic_error(std::string(name) +
                             ": in stdlib_names.inc but not in runtime/stdlib");
}

const Library& library() {
  static const Library lib;
  return lib;
}

bool takes(const mir::UnsizedView& formal, const mir::UnsizedView& actual) {
  if (formal.depth != actual.depth) return false;
  return formal.leaf == actual.leaf || (formal.leaf == mir::UnsizedLeaf::Real &&
                                        actual.leaf == mir::UnsizedLeaf::Int);
}

const mir::FunDef* pick(const std::vector<const mir::FunDef*>& candidates,
                        const std::vector<mir::UnsizedView>& args) {
  for (const mir::FunDef* f : candidates) {
    if (f->arg_views.size() != args.size()) continue;
    bool all = true;
    for (size_t k = 0; k < args.size() && all; ++k)
      all = takes(f->arg_views[k], args[k]);
    if (all) return f;
  }
  return nullptr;
}

bool scalar(const mir::UnsizedView& v) {
  return v.depth == 0 &&
         (v.leaf == mir::UnsizedLeaf::Real || v.leaf == mir::UnsizedLeaf::Int);
}

}  // namespace

const std::map<std::string, const mir::FunDef*>& stdlib_functions() {
  return library().funs;
}

const mir::FunDef* stdlib_overload(std::string_view name,
                                   const std::vector<mir::UnsizedView>& args,
                                   bool* elementwise) {
  *elementwise = false;
  if (!defined(name)) return nullptr;
  const auto found = library().overloads.find(name);
  if (found == library().overloads.end()) return nullptr;
  const std::vector<const mir::FunDef*>& candidates = found->second;
  // The same call with every container a real, and with every container a
  // vector: the forms an elementwise function has.
  const mir::UnsizedView* shape = nullptr;
  bool one_type = true;
  std::vector<mir::UnsizedView> reals, vectors;
  for (const mir::UnsizedView& a : args) {
    if (scalar(a)) {
      reals.push_back(a);
      vectors.push_back(a);
      continue;
    }
    one_type = one_type && (shape == nullptr ||
                            (shape->depth == a.depth && shape->leaf == a.leaf));
    shape = &a;
    reals.push_back({0, mir::UnsizedLeaf::Real});
    vectors.push_back({0, mir::UnsizedLeaf::Vector});
  }
  const mir::FunDef* vector_form =
      shape != nullptr && one_type ? pick(candidates, vectors) : nullptr;
  const bool has_elementwise =
      vector_form != nullptr && pick(candidates, reals) != nullptr &&
      vector_form->results.size() == 1 &&
      mir::is_unsized(vector_form->results[0], mir::UnsizedLeaf::Vector);
  if (const mir::FunDef* f = pick(candidates, args)) {
    *elementwise = has_elementwise && f == vector_form;
    return f;
  }
  if (!has_elementwise) return nullptr;
  *elementwise = true;
  return vector_form;
}

bool stdlib_reaches_vjp(std::string_view name) {
  return defined(name) && library().reach_vjp.count(name) > 0;
}

bool stdlib_intrinsic(std::string_view name) {
  return name == "include_summand" || name == "any_empty" ||
         name == "stanli_idx" || name == "fixed6" || name == "ldlt_d";
}

Eigen::VectorXd stdlib_ldlt_d(const Eigen::MatrixXd& a) {
  if (a.size() == 0) return Eigen::VectorXd(0);
  return Eigen::LDLT<Eigen::MatrixXd>(a).vectorD();
}

}  // namespace stanli
