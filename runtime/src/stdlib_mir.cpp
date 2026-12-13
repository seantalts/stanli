// The runtime/stdlib programs, one for each file, from the portable MIR that
// tools/stdlib_emit/gen_stdlib_mir.py committed. Each program is decoded
// lazily, the first time that a call names one of its functions.
#include <stanli/stdlib_mir.hpp>

#include <stanli/mir_decode.hpp>
#include <stanli/optable.hpp>

#include <algorithm>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

namespace stanli {

namespace {

// The binary payload of the program's portable MIR.
// The programs, one for each file of runtime/stdlib/matrix, scalar and
// special (each with the common/ and special/ files that it calls), one
// after another.
constexpr unsigned char kMir[] = {
#include "../stdlib/gen/stdlib_mir.inc"
};
// Each function that the programs define, with the bytes of the program
// that defines it.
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
  if (e.offset > sizeof kMir || e.size > sizeof kMir - e.offset)
    throw std::logic_error(std::string(e.name) +
                           ": stdlib_names.inc is out of date");
  program = decode_program_payload(
      std::string_view(reinterpret_cast<const char*>(kMir) + e.offset, e.size));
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

const mir::FunDef* stdlib_overload(std::string_view name,
                                   const std::vector<mir::UnsizedView>& args,
                                   bool* elementwise) {
  *elementwise = false;
  const Library* lib = library(name);
  if (lib == nullptr) return nullptr;
  const auto found = lib->overloads.find(name);
  if (found == lib->overloads.end()) return nullptr;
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
  const Library* lib = library(name);
  return lib != nullptr && lib->reach_vjp.count(name) > 0;
}

bool stdlib_intrinsic(std::string_view name) {
  return name == "include_summand" || name == "any_empty" ||
         name == "stanli_idx" || name == "fixed6" || name == "ldlt_d";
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
            STANLI_STDLIB_CDF_LIST(STANLI_DENSITY_NAME)};
#undef STANLI_LPMF_NAME
#undef STANLI_DENSITY_NAME

const DensityName* density_name(uint16_t opcode) {
  for (const DensityName& n : kDensityNames)
    if (n.opcode == opcode) return &n;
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
        f_.body.size() == 1 && (f_.body[0].kind == mir::Stmt::Block ||
                                f_.body[0].kind == mir::Stmt::SList)
            ? f_.body[0].body
            : f_.body;
    int empty_at = -1, propto_at = -1;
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
        if (empty_at >= 0 || propto_at >= 0 || !guards.empty())
          fail("returns for an empty argument after another return");
        if (!literal(*value, d_.multiplicative ? 1.0 : 0.0))
          fail(
              "returns a value other than the identity for an empty "
              "argument");
        empty_at = (int)d_.checks.size();
      } else if (is_call(*cond, "PNot__") && cond->args.size() == 1 &&
                 is_call(cond->args[0], "include_summand")) {
        if (d_.no_propto) fail("takes no propto, but returns for one");
        if (propto_at >= 0 || !guards.empty()) fail("returns twice for propto");
        if (!literal(*value, 0.0))
          fail("returns a value other than 0 for propto");
        d_.propto_args = formals_of(cond->args[0]);
        propto_at = (int)d_.checks.size();
      } else {
        if (d_.multiplicative)
          fail(
              "is a _cdf, whose terms give 0 outside the support, but has "
              "a support guard");
        if (!is_call(*value, "negative_infinity") || !value->args.empty())
          fail(
              "has a guard that returns a value other than "
              "negative_infinity()");
        if (uses(*cond, "include_summand") || uses(*cond, "any_empty"))
          fail("has a support guard that reads include_summand or any_empty");
        d_.support_args |= reads(*cond);
        guards.push_back(cond);
      }
    }
    order(empty_at, propto_at);
    if (!d_.no_propto && propto_at < 0)
      fail("has no `if (!include_summand(...)) return 0;`");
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
  static bool rejects(const mir::Stmt& s) {
    return any_stmt(s, [](const mir::Stmt& t) {
      return t.kind == mir::Stmt::NRFunApp &&
             (t.fn_name == "FnReject" || t.fn_name == "FnFatalError");
    });
  }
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
    while ((r->kind == mir::Stmt::Block || r->kind == mir::Stmt::SList) &&
           r->body.size() == 1)
      r = &r->body[0];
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

  // include_summand's arguments, which must be the function's own.
  uint32_t formals_of(const mir::Expr& call) const {
    uint32_t mask = 0;
    for (const mir::Expr& a : call.args) {
      const auto it =
          a.kind == mir::Expr::Var ? formal_.find(a.name) : formal_.end();
      if (it == formal_.end())
        fail("calls include_summand with an argument that is not its own");
      mask |= 1u << it->second;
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
      if (t->kind == mir::Stmt::NRFunApp &&
          (t->fn_name == "FnReject" || t->fn_name == "FnFatalError"))
        message = t;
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

  // Stan Math's order: the checks before both returns, between them, or
  // after both.
  void order(int empty_at, int propto_at) {
    const int n = (int)d_.checks.size();
    const bool empty_last = empty_at < 0 || empty_at == n;
    const bool propto_last = propto_at < 0 || propto_at == n;
    if (n == 0 || (empty_last && propto_last))
      d_.order = StdlibDensity::Order::First;
    else if (empty_at == 0 && propto_last)
      d_.order = StdlibDensity::Order::AfterEmpty;
    else if (empty_at == 0 && propto_at == 0)
      d_.order = StdlibDensity::Order::AfterBoth;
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
    const uint32_t int_mask = (1u << d_.n_int) - 1u;
    if (d_.no_propto) {
      for (const mir::Stmt& s : d_.terms.body)
        if (uses(s, "include_summand"))
          fail("takes no propto, but calls include_summand");
      uint32_t all = 0;
      for (const mir::Stmt& s : d_.terms.body) all |= reads(s);
      d_.gates = {all};
      d_.gate_reads = {all & int_mask};
      d_.statements = {1u};
      return;
    }
    const auto gate_of = [&](uint32_t mask) {
      for (size_t g = 0; g < d_.gates.size(); ++g)
        if (d_.gates[g] == mask) return (uint32_t)g;
      d_.gates.push_back(mask);
      d_.gate_reads.push_back(0);
      return (uint32_t)(d_.gates.size() - 1);
    };
    for (size_t k = from; k + 1 < body.size(); ++k) {
      const mir::Stmt& s = body[k];
      if (s.kind != mir::Stmt::IfElse || s.body.size() != 1 ||
          !is_call(s.cond, "include_summand")) {
        if (uses(s, "include_summand") || reads(s) != 0)
          fail(
              "has a statement among its terms that reads an argument "
              "outside an `if (include_summand(...))`");
        continue;
      }
      const uint32_t top = formals_of(s.cond);
      if ((reads(s) & ~int_mask & ~top) != 0)
        fail(
            "has a term that reads a real argument that its "
            "include_summand does not name");
      uint32_t held = 1u << gate_of(top);
      std::vector<const mir::Stmt*> stack{&s.body[0]};
      while (!stack.empty()) {
        const mir::Stmt* t = stack.back();
        stack.pop_back();
        mir::for_each_expr(*t, [&](const mir::Expr& e) {
          std::vector<const mir::Expr*> es{&e};
          while (!es.empty()) {
            const mir::Expr* x = es.back();
            es.pop_back();
            if (is_call(*x, "include_summand")) {
              const uint32_t inner = formals_of(*x);
              if ((inner & ~top) != 0)
                fail(
                    "nests an include_summand that names an argument "
                    "that the enclosing one does not");
              held |= 1u << gate_of(inner);
            }
            for (const mir::Expr& a : x->args) es.push_back(&a);
          }
        });
        for (const mir::Stmt& c : t->body) stack.push_back(&c);
      }
      if (d_.gates.size() > 16) fail("has more than 16 include_summand sets");
      for (size_t g = 0; g < d_.gates.size(); ++g)
        if ((held >> g) & 1u) d_.gate_reads[g] |= reads(s) & int_mask;
      d_.statements.push_back(held);
    }
    if (d_.gates.empty()) fail("has no `if (include_summand(...))` term");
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
  const Library* lib = library(name);
  if (lib == nullptr) return nullptr;
  const auto found = lib->overloads.find(name);
  if (found == lib->overloads.end()) return nullptr;
  for (const mir::FunDef* f : found->second) {
    bool all = true;
    for (const mir::UnsizedView& v : f->arg_views) all = all && scalar(v);
    if (all) return f;
  }
  return nullptr;
}

}  // namespace

bool stdlib_density_name(std::string_view name) {
  if (entry(name) == nullptr) return false;
  for (const DensityName& n : kDensityNames)
    if (name == n.name) return true;
  return false;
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
  for (const DensityName& n : kDensityNames)
    if (name == n.name) return stdlib_density(n.opcode);
  return nullptr;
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

Eigen::VectorXd stdlib_ldlt_d(const Eigen::MatrixXd& a) {
  if (a.size() == 0) return Eigen::VectorXd(0);
  return Eigen::LDLT<Eigen::MatrixXd>(a).vectorD();
}

}  // namespace stanli
