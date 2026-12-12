// The runtime/stdlib/matrix families, decoded once from the portable MIR
// that tools/stdlib_emit/gen_stdlib_matrix.py committed.
#include <stanli/stdlib_matrix.hpp>

#include <stanli/mir_decode.hpp>

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace stanli {

namespace {

// The binary payload of the program's portable MIR.
constexpr unsigned char kMir[] = {
#include "../stdlib/gen/matrix_stdlib.inc"
};
// The densities of kMir, so that a lookup of any other density does not
// decode the program.
constexpr std::string_view kDensities[] = {
#include "../stdlib/gen/matrix_stdlib_names.inc"
};

bool has_prefix(const std::string& s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// A function name split as <base>_check or <base>_term[_<i>...].
struct Role {
  std::string base;
  bool check = false;
  uint32_t gate = 0;  // a term's: bit i-1 for each i
};

Role role_of(const std::string& name) {
  Role r;
  if (name.size() > 6 && name.compare(name.size() - 6, 6, "_check") == 0) {
    r.base = name.substr(0, name.size() - 6);
    r.check = true;
    return r;
  }
  // Strip the trailing _<digits> groups; what remains must end in _term.
  size_t end = name.size();
  for (;;) {
    size_t at = end;
    while (at > 0 && name[at - 1] >= '0' && name[at - 1] <= '9') --at;
    if (at == end || at == 0 || name[at - 1] != '_') break;
    const unsigned long k = std::stoul(name.substr(at, end - at));
    if (k < 1 || k > 32)
      throw std::logic_error(name + ": term argument " + std::to_string(k));
    r.gate |= 1u << (k - 1);
    end = at - 1;
  }
  if (end <= 5 || name.compare(end - 5, 5, "_term") != 0)
    throw std::logic_error(name +
                           ": not <base>_check, <base>_term[_<i>...] "
                           "or a stdlib_ helper");
  r.base = name.substr(0, end - 5);
  return r;
}

// Each family points into its Library (StdlibMatrixFamily::funs), so a
// Library is built where it stays and cannot be copied or moved.
struct Library {
  mir::Program program;
  std::map<std::string, const mir::FunDef*> funs;
  std::map<std::string, StdlibMatrixFamily, std::less<>> families;
  Library();
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
};

Library::Library() {
  Library& lib = *this;
  lib.program = decode_program_payload(
      std::string_view(reinterpret_cast<const char*>(kMir), sizeof kMir));
  for (const mir::FunDef& f : lib.program.fun_defs)
    lib.funs[mir::function_key(f)] = &f;
  std::map<std::string, size_t> arity;
  for (const mir::FunDef& f : lib.program.fun_defs) {
    if (has_prefix(f.name, "stdlib_")) continue;
    const Role role = role_of(f.name);
    const auto [n, fresh] = arity.emplace(role.base, f.arg_names.size());
    if (n->second != f.arg_names.size())
      throw std::logic_error(f.name + " does not take " + role.base +
                             "_lpdf's arguments");
    if (role.gate >> f.arg_names.size())
      throw std::logic_error(f.name + " names an argument it does not have");
    StdlibMatrixFamily& family = lib.families[role.base + "_lpdf"];
    family.funs = &lib.funs;
    if (role.check) {
      if (!f.results.empty())
        throw std::logic_error(f.name + " must return nothing");
      family.check.push_back(&f);
      continue;
    }
    if (f.results.size() != 1 ||
        !mir::is_unsized(f.results[0], mir::UnsizedLeaf::Real))
      throw std::logic_error(f.name + " must return a real");
    StdlibMatrixFamily::Term* term = nullptr;
    for (StdlibMatrixFamily::Term& t : family.terms)
      if (t.gate == role.gate) term = &t;
    if (term == nullptr) {
      family.terms.push_back({role.gate, {}});
      term = &family.terms.back();
    }
    if (!term->overloads.empty() && term->overloads.front()->name != f.name)
      throw std::logic_error(role.base + ": two terms with one gate");
    term->overloads.push_back(&f);
  }
  for (const auto& [density, family] : lib.families)
    if (family.terms.empty())
      throw std::logic_error(density + ": no terms in runtime/stdlib/matrix");
  if (lib.families.size() != std::size(kDensities))
    throw std::logic_error(
        "runtime/stdlib/matrix: the families differ from "
        "matrix_stdlib_names.inc");
  for (std::string_view density : kDensities)
    if (lib.families.find(density) == lib.families.end())
      throw std::logic_error(std::string(density) +
                             ": no functions in runtime/stdlib/matrix");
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

}  // namespace

const StdlibMatrixFamily* stdlib_matrix_family(std::string_view density) {
  if (std::find(std::begin(kDensities), std::end(kDensities), density) ==
      std::end(kDensities))
    return nullptr;
  const auto& families = library().families;
  const auto found = families.find(density);
  return found == families.end() ? nullptr : &found->second;
}

const mir::FunDef* stdlib_matrix_overload(
    const std::vector<const mir::FunDef*>& candidates,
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

}  // namespace stanli
