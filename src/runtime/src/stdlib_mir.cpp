// The runtime/stdlib programs, one for each file, from the portable MIR that
// tools/stdlib_emit/gen_stdlib_mir.py committed, packed. The payloads are
// unpacked once, the first time that a call names a stdlib function, and
// each program is decoded the first time that a call names one of its
// functions.
#include <stanli/stdlib_mir.hpp>

#include <stanli/mir_decode.hpp>
#include <stanli/optable.hpp>

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <utility>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace stanli {

namespace {

// The binary payloads of the programs' portable MIR, one for each file of
// runtime/stdlib/matrix, scalar and special (each with the common/ and
// special/ files that it calls), one after another: kMirSize bytes with the
// hash kMirHash, packed into kMirPacked by gen_stdlib_mir.py pack().
#include "../stdlib/gen/stdlib_mir.inc"
// Each function that the programs define, with the bytes of the program
// that defines it in the unpacked payloads.
struct NameEntry {
  std::string_view name;
  uint32_t offset, size;
};
constexpr NameEntry kNames[] = {
#include "../stdlib/gen/stdlib_names.inc"
};

// gen_stdlib_mir.py sorts the names, so that a lookup can bisect them.
constexpr bool names_sorted() {
  for (size_t k = 1; k < std::size(kNames); ++k)
    if (!(kNames[k - 1].name < kNames[k].name)) return false;
  return true;
}
static_assert(names_sorted(), "stdlib_names.inc must be sorted and unique");

const NameEntry* entry(std::string_view name) {
  const NameEntry* e = std::lower_bound(
      std::begin(kNames), std::end(kNames), name,
      [](const NameEntry& a, std::string_view b) { return a.name < b; });
  return e != std::end(kNames) && e->name == name ? e : nullptr;
}

// The inverse of gen_stdlib_mir.py pack(). It reads a series of (literal
// count, literal bytes, match length - kMirMinMatch, distance - 1), each
// count an unsigned LEB128 number, ending after a literal run. A match
// copies one byte at a time, so it may overlap what it writes.
std::string unpack_payloads() {
  const auto corrupt = [] {
    return std::logic_error("stdlib_mir.inc: the packed programs are corrupt");
  };
  const size_t n = sizeof kMirPacked;
  size_t p = 0;
  const auto number = [&]() -> uint64_t {
    uint64_t v = 0;
    for (int shift = 0; shift < 35; shift += 7) {
      if (p == n) throw corrupt();
      const unsigned char b = kMirPacked[p++];
      v |= uint64_t{b & 0x7Fu} << shift;
      if (b < 0x80) return v;
    }
    throw corrupt();
  };
  std::string out(kMirSize, '\0');
  char* const o = out.data();
  size_t w = 0;
  for (;;) {
    const uint64_t count = number();
    if (count > n - p || count > kMirSize - w) throw corrupt();
    std::memcpy(o + w, kMirPacked + p, count);
    p += count;
    w += count;
    if (p == n) break;
    const uint64_t length = number() + kMirMinMatch;
    const uint64_t distance = number() + 1;
    if (distance > w || length > kMirSize - w) throw corrupt();
    for (uint64_t k = 0; k < length; ++k, ++w) o[w] = o[w - distance];
  }
  // gen_stdlib_mir.py word_hash(): FNV-1a over 64-bit little-endian
  // words, the last one padded with zeros.
  uint64_t hash = 0xCBF29CE484222325u;
  for (size_t i = 0; i < out.size(); i += 8) {
    uint64_t word = 0;
    for (size_t k = 0; k < 8 && i + k < out.size(); ++k)
      word |= uint64_t{static_cast<unsigned char>(o[i + k])} << (8 * k);
    hash = (hash ^ word) * 0x100000001B3u;
  }
  if (w != kMirSize || hash != kMirHash) throw corrupt();
  return out;
}

// The unpacked payloads, made by the first call and never freed.
std::string_view stdlib_payloads() {
  static const std::string* const bytes = new std::string(unpack_payloads());
  return *bytes;
}

// One program, decoded the first time that a call names one of its
// functions: a model decodes only the stdlib functions that it calls.
struct Library {
  mir::Program program;
  std::map<std::string, const mir::FunDef*> funs;
  std::map<std::string, std::vector<const mir::FunDef*>, std::less<>> overloads;
  // The names whose functions have @vjp or call one that does, by name:
  // stdlib_reaches_vjp.
  std::set<std::string, std::less<>> reach_vjp;
  explicit Library(const NameEntry& e);
  Library(const Library&) = delete;
  Library& operator=(const Library&) = delete;
};

Library::Library(const NameEntry& e) {
  const std::string_view mir = stdlib_payloads();
  if (e.offset > mir.size() || e.size > mir.size() - e.offset)
    throw std::logic_error(std::string(e.name) +
                           ": stdlib_names.inc is out of date");
  program = decode_program_payload(mir.substr(e.offset, e.size));
  for (const mir::FunDef& f : program.fun_defs) {
    funs[mir::function_key(f)] = &f;
    overloads[f.name].push_back(&f);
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
  // stdlib_names.inc must point at the program that defines the name.
  if (!overloads.count(e.name))
    throw std::logic_error(std::string(e.name) +
                           ": stdlib_names.inc names a program without it");
}

// The program that defines `name`, or null for a name that the stdlib does
// not define.
const Library* library(std::string_view name) {
  const NameEntry* e = entry(name);
  if (e == nullptr) return nullptr;
  static std::mutex lock;
  static std::map<uint32_t, std::unique_ptr<Library>> decoded;
  const std::lock_guard<std::mutex> guard(lock);
  std::unique_ptr<Library>& lib = decoded[e->offset];
  if (!lib) lib = std::make_unique<Library>(*e);
  return lib.get();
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

const std::map<std::string, const mir::FunDef*>& stdlib_functions(
    std::string_view name) {
  const Library* lib = library(name);
  if (lib == nullptr)
    throw std::logic_error("runtime/stdlib defines no " + std::string(name));
  return lib->funs;
}

const std::vector<const mir::FunDef*>* overloads_of(std::string_view name) {
  const Library* lib = library(name);
  if (lib == nullptr) return nullptr;
  const auto found = lib->overloads.find(name);
  return found == lib->overloads.end() ? nullptr : &found->second;
}

const mir::FunDef* stdlib_overload(std::string_view name,
                                   const std::vector<mir::UnsizedView>& args,
                                   bool* elementwise) {
  *elementwise = false;
  const auto* found = overloads_of(name);
  if (found == nullptr) return nullptr;
  const std::vector<const mir::FunDef*>& candidates = *found;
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
  const Library* lib = library(name);
  return lib != nullptr && lib->reach_vjp.count(name) > 0;
}

bool stdlib_intrinsic(std::string_view name) {
  return name == "any_empty" || name == "stanli_idx" || name == "fixed6" ||
         name == "ldlt_d";
}

namespace {

// The Stan Math functions with a stdlib kernel, by opcode.
// Each density's opcode, Stan name and int arguments, from its row in
// optable.hpp. The splitter checks n_int against the signature.
struct DensityName {
  uint16_t opcode;
  const char* name;
  int n_int;
};
#define STANLI_DENSITY_NAME(code, fn, ...) DensityName{code, #fn, 0},
#define STANLI_LPMF_NAME(code, fn, n_int, ...) DensityName{code, #fn, n_int},
constexpr DensityName kDensityNames[] = {
    STANLI_STDLIB_DENSITY_LIST(STANLI_DENSITY_NAME)
        STANLI_STDLIB_LPMF_LIST(STANLI_LPMF_NAME)
            STANLI_STDLIB_CDF_LIST(STANLI_DENSITY_NAME)
                STANLI_STDLIB_INT_CDF_LIST(STANLI_LPMF_NAME)};
#undef STANLI_LPMF_NAME
#undef STANLI_DENSITY_NAME

const DensityName* density_name(uint16_t opcode) {
  for (const DensityName& n : kDensityNames)
    if (n.opcode == opcode) return &n;
  return nullptr;
}
const DensityName* density_name(std::string_view name) {
  for (const DensityName& n : kDensityNames)
    if (name == n.name) return &n;
  return nullptr;
}

bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() &&
         s.substr(s.size() - suffix.size()) == suffix;
}

bool is_call(const mir::Expr& e, std::string_view name) {
  return e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::StanLib &&
         e.name == name;
}

// Splits a scalar density into its parts (StdlibDensity).
class Splitter {
 public:
  Splitter(const mir::FunDef& f, uint16_t opcode) : f_(f) {
    d_.f = &f;
    d_.opcode = opcode;
  }

  StdlibDensity split() {
    d_.no_propto = ends_with(f_.name, "_cdf") || ends_with(f_.name, "_lcdf") ||
                   ends_with(f_.name, "_lccdf");
    d_.multiplicative = ends_with(f_.name, "_cdf");
    if (f_.results.size() != 1 ||
        !mir::is_unsized(f_.results[0], mir::UnsizedLeaf::Real))
      fail("must return a real");
    for (size_t k = 0; k < f_.arg_names.size(); ++k) {
      const mir::UnsizedView& v = f_.arg_views[k];
      const bool is_int = mir::is_unsized(v, mir::UnsizedLeaf::Int);
      if (!is_int && !mir::is_unsized(v, mir::UnsizedLeaf::Real))
        fail("takes an argument that is not an int or a real");
      if (is_int && d_.n_int != (int)k)
        fail("takes an int argument after a real one");
      if (is_int) ++d_.n_int;
      formal_[f_.arg_names[k]] = (int)k;
    }
    const std::vector<mir::Stmt>& body =
        f_.body.size() == 1 && is_seq(f_.body[0]) ? f_.body[0].body : f_.body;
    int empty_at = -1;
    std::vector<const mir::Expr*> guards;
    size_t i = 0;
    for (; i < body.size(); ++i) {
      const mir::Stmt& s = body[i];
      if (rejects(s) && !returns(s)) {
        if (!guards.empty()) fail("checks an argument after a support guard");
        add_check(s);
        continue;
      }
      const mir::Expr* value = nullptr;
      const mir::Expr* cond = guard(s, &value);
      if (cond == nullptr) break;
      if (is_call(*cond, "any_empty")) {
        if (empty_at >= 0 || !guards.empty())
          fail("returns for an empty argument after another return");
        if (!literal(*value, d_.multiplicative ? 1.0 : 0.0))
          fail(
              "returns a value other than the identity for an empty "
              "argument");
        empty_at = (int)d_.checks.size();
      } else {
        if (d_.multiplicative)
          fail(
              "is a _cdf, whose terms give 0 outside the support, but has "
              "a support guard");
        if (!is_call(*value, "negative_infinity") || !value->args.empty())
          fail(
              "has a guard that returns a value other than "
              "negative_infinity()");
        if (uses(*cond, "any_empty"))
          fail("has a support guard that reads any_empty");
        d_.support_args |= reads(*cond);
        guards.push_back(cond);
      }
    }
    const uint32_t int_mask = (1u << d_.n_int) - 1u;
    const uint32_t all_args = (1u << f_.arg_names.size()) - 1u;
    d_.propto_args = d_.no_propto ? 0u : (all_args & ~int_mask);
    order(empty_at);
    if (!guards.empty()) d_.support = support(guards);
    terms(body, i);
    return std::move(d_);
  }

 private:
  [[noreturn]] void fail(const std::string& why) const {
    throw std::logic_error("runtime/stdlib: " + f_.name + " " + why +
                           " (runtime/include/stanli/stdlib_mir.hpp)");
  }

  static bool any_stmt(const mir::Stmt& s, bool (*pred)(const mir::Stmt&)) {
    if (pred(s)) return true;
    for (const mir::Stmt& c : s.body)
      if (any_stmt(c, pred)) return true;
    return false;
  }
  static bool is_reject(const mir::Stmt& t) {
    return t.kind == mir::Stmt::NRFunApp &&
           (t.fn_name == "FnReject" || t.fn_name == "FnFatalError");
  }
  static bool is_seq(const mir::Stmt& s) {
    return s.kind == mir::Stmt::Block || s.kind == mir::Stmt::SList;
  }
  static bool rejects(const mir::Stmt& s) { return any_stmt(s, is_reject); }
  static bool returns(const mir::Stmt& s) {
    return any_stmt(
        s, [](const mir::Stmt& t) { return t.kind == mir::Stmt::Return; });
  }
  static bool uses(const mir::Expr& e, std::string_view name) {
    if (is_call(e, name)) return true;
    for (const mir::Expr& a : e.args)
      if (uses(a, name)) return true;
    return false;
  }
  static bool uses(const mir::Stmt& s, std::string_view name) {
    bool found = false;
    mir::for_each_expr(
        s, [&](const mir::Expr& e) { found = found || uses(e, name); });
    for (const mir::Stmt& c : s.body) found = found || uses(c, name);
    return found;
  }
  static bool literal(const mir::Expr& e, double x) {
    return (e.kind == mir::Expr::LitInt && (double)e.lit_i == x) ||
           (e.kind == mir::Expr::LitReal && e.lit == x);
  }

  // `if (cond) return value;` with no else: cond, and value in *value.
  static const mir::Expr* guard(const mir::Stmt& s, const mir::Expr** value) {
    if (s.kind != mir::Stmt::IfElse || s.body.size() != 1) return nullptr;
    const mir::Stmt* r = &s.body[0];
    while (is_seq(*r) && r->body.size() == 1) r = &r->body[0];
    if (r->kind != mir::Stmt::Return || !r->has_init) return nullptr;
    *value = &r->rhs;
    return &s.cond;
  }

  template <class Node>
  uint32_t reads(const Node& n) const {
    std::set<std::string> names;
    mir::collect_names(n, &names);
    uint32_t mask = 0;
    for (const std::string& name : names) {
      const auto it = formal_.find(name);
      if (it != formal_.end()) mask |= 1u << it->second;
    }
    return mask;
  }

  void add_check(const mir::Stmt& s) {
    StdlibDensity::Check c;
    c.fn = f_;
    c.fn.name = f_.name + " check " + std::to_string(d_.checks.size() + 1);
    c.fn.results.clear();
    c.fn.annotations.clear();
    c.fn.body = {s};
    c.args = reads(s);
    if (c.args == 0) fail("has a check that reads no argument");
    // The argument that the last message prints first.
    const mir::Stmt* message = nullptr;
    std::vector<const mir::Stmt*> stack{&s};
    while (!stack.empty()) {
      const mir::Stmt* t = stack.back();
      stack.pop_back();
      if (is_reject(*t)) message = t;
      for (auto it = t->body.rbegin(); it != t->body.rend(); ++it)
        stack.push_back(&*it);
    }
    c.named = -1;
    for (const mir::Expr& a : message->fn_args) {
      const auto it =
          a.kind == mir::Expr::Var ? formal_.find(a.name) : formal_.end();
      if (it != formal_.end()) {
        c.named = it->second;
        break;
      }
    }
    if (c.named < 0) {
      if ((c.args & (c.args - 1)) != 0)
        fail("has a check whose message names none of its arguments");
      while (((c.args >> ++c.named) & 1u) == 0) {
      }
    }
    d_.checks.push_back(std::move(c));
  }

  // Stan Math's order: the checks before both returns, after empty, or
  // after both empty and all-data propto (prim/prob/{cauchy,
  // double_exponential,skew_double_exponential}_lpdf.hpp).
  void order(int empty_at) {
    const int n = (int)d_.checks.size();
    const bool after_both = f_.name == "cauchy_lpdf" ||
                            f_.name == "double_exponential_lpdf" ||
                            f_.name == "skew_double_exponential_lpdf";
    if (!d_.no_propto && after_both)
      d_.order = StdlibDensity::Order::AfterBoth;
    else if (n == 0 || empty_at < 0 || empty_at == n)
      d_.order = StdlibDensity::Order::First;
    else if (empty_at == 0)
      d_.order = StdlibDensity::Order::AfterEmpty;
    else
      fail("runs checks between returns in an order that Stan Math does not");
  }

  mir::FunDef support(const std::vector<const mir::Expr*>& guards) const {
    mir::Expr cond = *guards[0];
    for (size_t k = 1; k < guards.size(); ++k) {
      mir::Expr either;
      either.kind = mir::Expr::EOr;
      either.unsized = {0, mir::UnsizedLeaf::Int};
      either.args = {std::move(cond), *guards[k]};
      cond = std::move(either);
    }
    mir::FunDef s = f_;
    s.name = f_.name + " support";
    s.annotations.clear();
    s.results = {{0, mir::UnsizedLeaf::Int}};
    mir::Stmt ret;
    ret.kind = mir::Stmt::Return;
    ret.has_init = true;
    ret.rhs = std::move(cond);
    s.body = {std::move(ret)};
    return s;
  }

  void terms(const std::vector<mir::Stmt>& body, size_t from) {
    if (from == body.size() || body.back().kind != mir::Stmt::Return)
      fail("does not end in a return");
    for (size_t k = from; k < body.size(); ++k)
      if (rejects(body[k]) || uses(body[k], "any_empty"))
        fail("checks or returns early after its terms begin");
    d_.terms = f_;
    d_.terms.name = f_.name + " terms";
    d_.terms.annotations.clear();
    d_.terms.body.assign(body.begin() + (std::ptrdiff_t)from, body.end());
  }

  const mir::FunDef& f_;
  StdlibDensity d_;
  std::map<std::string, int> formal_;
};

struct Densities {
  std::mutex lock;
  std::map<uint16_t, std::unique_ptr<StdlibDensity>> built;
  std::set<uint16_t> absent;
};

Densities& densities() {
  static Densities d;
  return d;
}

const mir::FunDef* scalar_overload(std::string_view name) {
  const auto* found = overloads_of(name);
  if (found == nullptr) return nullptr;
  for (const mir::FunDef* f : *found) {
    bool all = true;
    for (const mir::UnsizedView& v : f->arg_views) all = all && scalar(v);
    if (all) return f;
  }
  return nullptr;
}

}  // namespace

bool stdlib_density_name(std::string_view name) {
  return entry(name) != nullptr && density_name(name) != nullptr;
}

int stdlib_density_n_int(uint16_t opcode) {
  const DensityName* dn = density_name(opcode);
  return dn != nullptr && entry(dn->name) != nullptr ? dn->n_int : -1;
}

const StdlibDensity* stdlib_density(uint16_t opcode) {
  const DensityName* dn = density_name(opcode);
  if (dn == nullptr || entry(dn->name) == nullptr) return nullptr;
  Densities& all = densities();
  const std::lock_guard<std::mutex> guard(all.lock);
  const auto it = all.built.find(opcode);
  if (it != all.built.end()) return it->second.get();
  if (all.absent.count(opcode)) return nullptr;
  const mir::FunDef* f = scalar_overload(dn->name);
  if (f == nullptr) {
    all.absent.insert(opcode);
    return nullptr;
  }
  auto d = std::make_unique<StdlibDensity>(Splitter(*f, opcode).split());
  if (d->n_int != dn->n_int)
    throw std::logic_error(std::string(dn->name) +
                           ": its int arguments differ from optable.hpp");
  d->funs = &library(dn->name)->funs;
  return all.built.emplace(opcode, std::move(d)).first->second.get();
}

const StdlibDensity* stdlib_density(std::string_view name) {
  const DensityName* dn = density_name(name);
  return dn != nullptr ? stdlib_density(dn->opcode) : nullptr;
}

std::vector<const StdlibDensity*> stdlib_densities() {
  std::vector<const StdlibDensity*> out;
  for (const DensityName& n : kDensityNames)
    if (const StdlibDensity* d = stdlib_density(n.opcode)) out.push_back(d);
  std::sort(out.begin(), out.end(),
            [](const StdlibDensity* a, const StdlibDensity* b) {
              return a->opcode < b->opcode;
            });
  return out;
}

namespace {
template <int N>
void ldlt_d_fixed(const double* data, double* out) {
  Eigen::Map<Eigen::Matrix<double, N, 1>>{out} =
      Eigen::LDLT<Eigen::Matrix<double, N, N>>(
          Eigen::Map<const Eigen::Matrix<double, N, N>>(data))
          .vectorD();
}
}  // namespace

void stdlib_ldlt_d(const double* data, int64_t n, double* out) {
  if (n <= 0) return;
  if (n == 1) {
    out[0] = data[0];
  } else if (n == 2) {
    ldlt_d_fixed<2>(data, out);
  } else if (n == 3) {
    ldlt_d_fixed<3>(data, out);
  } else if (n == 4) {
    ldlt_d_fixed<4>(data, out);
  } else if (n <= 16) {
    using Mat16 = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                Eigen::ColMajor, 16, 16>;
    Eigen::Map<Eigen::VectorXd>(out, n) =
        Eigen::LDLT<Mat16>(Eigen::Map<const Eigen::MatrixXd>(data, n, n))
            .vectorD();
  } else {
    Eigen::Map<Eigen::VectorXd>(out, n) =
        Eigen::LDLT<Eigen::MatrixXd>(
            Eigen::Map<const Eigen::MatrixXd>(data, n, n))
            .vectorD();
  }
}

}  // namespace stanli
