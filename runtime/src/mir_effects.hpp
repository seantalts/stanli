// Shared MIR structural traversal, overload-aware call graph, Tarjan SCC
// discovery, and transitive effect analysis.
// Consumed by lower_host.cpp, stanlir_lower_mir.cpp, and stanlir_lower_udf.cpp.
#ifndef STANLI_MIR_EFFECTS_HPP
#define STANLI_MIR_EFFECTS_HPP

#include <stanli/mir.hpp>
#include <stanli/mir_message.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace stanli {
namespace mir {

// Bitmask of direct and transitive MIR effects. Each consumer selects the
// subset relevant to its own policy (constant folding, loop retention,
// parallel reduce_sum, or recursive UDF lowering).
enum EffectBits : uint32_t {
  kEffectNone = 0u,
  kEffectMessage = 1u << 0,        // print, reject, fatal_error
  kEffectPrint = 1u << 1,          // FnPrint specifically
  kEffectTargetRead = 1u << 2,     // target() / get_lp() / jacobian()
  kEffectTargetWrite = 1u << 3,    // target += ...
  kEffectRng = 1u << 4,            // *_rng call
  kEffectCheck = 1u << 5,          // FnCheck
  kEffectSolver = 1u << 6,         // higher_order_call (ODE/DAE/algebra/etc.)
  kEffectUnknownCall = 1u << 7,    // unresolved UserDefined call
  kEffectUnknownReduce = 1u << 8,  // unresolved reduce_sum functor
  kEffectReduceEffect = 1u << 9,   // reduce_sum with effectful functor
  kEffectLpName = 1u << 10,        // function name ends with _lp / _jacobian
};

inline bool is_rng_call_expr(const Expr& e) {
  if (e.kind != Expr::FunApp) return false;
  if (e.fn_suffix == FnSuffix::Rng) return true;
  return e.name.size() > 4 && e.name.compare(e.name.size() - 4, 4, "_rng") == 0;
}

inline bool fun_name_is_lp_or_jacobian(std::string_view name) {
  auto ends = [&](std::string_view suf) {
    return name.size() >= suf.size() &&
           name.compare(name.size() - suf.size(), suf.size(), suf) == 0;
  };
  return ends("_lp") || ends("_jacobian");
}

// Generic short-circuiting MIR predicate walk using mir::for_each_expr (which
// covers declaration dimensions and transform arguments in addition to core
// statement expression slots).
template <typename StmtHit, typename ExprHit>
bool any_mir_expr(const Expr& e,
                  const std::map<std::string, const FunDef*>* funs,
                  std::set<std::string>* seen, bool follow_stmt_call,
                  const StmtHit& sh, const ExprHit& eh);

template <typename StmtHit, typename ExprHit>
bool any_mir_stmt(const Stmt& s,
                  const std::map<std::string, const FunDef*>* funs,
                  std::set<std::string>* seen, bool follow_stmt_call,
                  const StmtHit& sh, const ExprHit& eh) {
  if (sh(s)) return true;
  bool found = false;
  for_each_expr(s, [&](const Expr& e) {
    found = found || any_mir_expr(e, funs, seen, follow_stmt_call, sh, eh);
  });
  if (follow_stmt_call) {
    if (const auto call = user_defined_statement_call(s))
      found =
          found || any_mir_expr(*call, funs, seen, follow_stmt_call, sh, eh);
  }
  for (const Stmt& child : s.body)
    found = found || any_mir_stmt(child, funs, seen, follow_stmt_call, sh, eh);
  return found;
}

template <typename StmtHit, typename ExprHit>
bool any_mir_expr(const Expr& e,
                  const std::map<std::string, const FunDef*>* funs,
                  std::set<std::string>* seen, bool follow_stmt_call,
                  const StmtHit& sh, const ExprHit& eh) {
  if (eh(e)) return true;
  if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::UserDefined && funs) {
    const std::string key = function_key(e);
    const auto f = funs->find(key);
    if (f != funs->end() && seen->insert(key).second) {
      for (const Stmt& st : f->second->body)
        if (any_mir_stmt(st, funs, seen, follow_stmt_call, sh, eh)) return true;
    }
  }
  for (const Expr& a : e.args)
    if (any_mir_expr(a, funs, seen, follow_stmt_call, sh, eh)) return true;
  return false;
}

// Overload-aware MIR call graph with Tarjan SCCs and single-pass transitive
// effect propagation.
struct MirCallGraph {
  std::vector<const FunDef*> nodes;
  std::map<std::string, size_t> by_key;
  std::vector<bool> is_recursive;
  std::vector<uint32_t> direct_effects;
  std::vector<uint32_t> scc_direct_effects;
  std::vector<uint32_t> call_transitive_effects;
  std::vector<uint32_t> ref_transitive_effects;

  static MirCallGraph build(const std::map<std::string, const FunDef*>& funs) {
    MirCallGraph g;
    if (funs.empty()) return g;
    std::map<std::pair<std::string, size_t>, std::vector<size_t>> by_name_arity;
    std::set<const FunDef*> seen_ptrs;
    for (const auto& kv : funs) {
      const FunDef* fp = kv.second;
      if (!fp || !seen_ptrs.insert(fp).second) continue;
      const size_t idx = g.nodes.size();
      g.nodes.push_back(fp);
      g.by_key[function_key(*fp)] = idx;
      by_name_arity[{fp->name, fp->arg_names.size()}].push_back(idx);
    }
    const size_t N = g.nodes.size();
    std::vector<std::vector<size_t>> call_adj(N);
    std::vector<std::vector<size_t>> ref_adj(N);
    std::vector<std::vector<size_t>> reduce_adj(N);
    g.direct_effects.assign(N, kEffectNone);

    auto resolve_call = [&](size_t u, const Expr& e) {
      const std::string key = function_key(e);
      auto it = g.by_key.find(key);
      if (it != g.by_key.end()) {
        call_adj[u].push_back(it->second);
        ref_adj[u].push_back(it->second);
        return;
      }
      auto nit = by_name_arity.find({e.name, e.args.size()});
      if (nit != by_name_arity.end()) {
        for (size_t v : nit->second) {
          call_adj[u].push_back(v);
          ref_adj[u].push_back(v);
        }
        return;
      }
      g.direct_effects[u] |= kEffectUnknownCall;
    };

    for (size_t u = 0; u < N; ++u) {
      const FunDef* fp = g.nodes[u];
      if (fun_name_is_lp_or_jacobian(fp->name))
        g.direct_effects[u] |= kEffectLpName;

      std::function<void(const Expr&)> walk_expr = [&](const Expr& e) {
        if (stateful_intrinsic_kind(e))
          g.direct_effects[u] |= kEffectTargetRead;
        if (is_rng_call_expr(e)) g.direct_effects[u] |= kEffectRng;
        if (higher_order_call(e)) g.direct_effects[u] |= kEffectSolver;
        if (e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::UserDefined) {
          resolve_call(u, e);
        } else if (e.kind == Expr::Var) {
          if (const FunDef* cb = find_function(funs, e)) {
            auto it = g.by_key.find(function_key(*cb));
            if (it != g.by_key.end()) ref_adj[u].push_back(it->second);
          }
        }
        if (e.kind == Expr::FunApp && is_reduce_sum(e)) {
          if (e.args.empty() || e.args[0].kind != Expr::Var) {
            g.direct_effects[u] |= kEffectUnknownReduce;
          } else if (const FunDef* partial = find_function(funs, e.args[0])) {
            auto it = g.by_key.find(function_key(*partial));
            if (it != g.by_key.end()) {
              ref_adj[u].push_back(it->second);
              reduce_adj[u].push_back(it->second);
            } else {
              g.direct_effects[u] |= kEffectUnknownReduce;
            }
          } else {
            g.direct_effects[u] |= kEffectUnknownReduce;
          }
        }
        for (const Expr& a : e.args) walk_expr(a);
      };

      std::function<void(const Stmt&)> walk_stmt = [&](const Stmt& s) {
        const std::string_view internal = internal_name(s);
        if (s.kind == Stmt::TargetPE) g.direct_effects[u] |= kEffectTargetWrite;
        if (message_action(internal)) g.direct_effects[u] |= kEffectMessage;
        if (s.kind == Stmt::NRFunApp && s.fn_name == "FnPrint")
          g.direct_effects[u] |= kEffectPrint;
        if (internal == "FnCheck") g.direct_effects[u] |= kEffectCheck;
        if (const auto call = user_defined_statement_call(s)) walk_expr(*call);
        for_each_expr(s, walk_expr);
        for (const Stmt& c : s.body) walk_stmt(c);
      };

      for (const Stmt& st : fp->body) walk_stmt(st);
    }

    // Run Tarjan SCC on an adjacency list; returns SCCs in reverse topological
    // order (callees before callers) and fills is_rec if non-null.
    auto run_tarjan = [](size_t n, const std::vector<std::vector<size_t>>& adj,
                         std::vector<bool>* is_rec) {
      std::vector<int> idx(n, -1), low(n, 0), on_st(n, 0);
      std::vector<size_t> st;
      int next_idx = 0;
      std::vector<std::vector<size_t>> sccs;
      if (is_rec) is_rec->assign(n, false);
      std::function<void(size_t)> dfs = [&](size_t u) {
        idx[u] = low[u] = next_idx++;
        st.push_back(u);
        on_st[u] = 1;
        for (size_t v : adj[u]) {
          if (idx[v] == -1) {
            dfs(v);
            low[u] = std::min(low[u], low[v]);
          } else if (on_st[v]) {
            low[u] = std::min(low[u], idx[v]);
          }
        }
        if (low[u] == idx[u]) {
          std::vector<size_t> scc;
          while (true) {
            const size_t w = st.back();
            st.pop_back();
            on_st[w] = 0;
            scc.push_back(w);
            if (w == u) break;
          }
          if (is_rec) {
            bool rec = scc.size() > 1;
            if (!rec) {
              for (size_t v : adj[u])
                if (v == u) {
                  rec = true;
                  break;
                }
            }
            if (rec)
              for (size_t w : scc) (*is_rec)[w] = true;
          }
          sccs.push_back(std::move(scc));
        }
      };
      for (size_t u = 0; u < n; ++u)
        if (idx[u] == -1) dfs(u);
      return sccs;
    };

    // 1. Call-only SCCs (used for recursive UDF discovery & _lp/solver flags).
    const auto call_sccs = run_tarjan(N, call_adj, &g.is_recursive);
    g.scc_direct_effects.assign(N, kEffectNone);
    g.call_transitive_effects.assign(N, kEffectNone);
    for (const auto& scc : call_sccs) {
      uint32_t scc_dir = kEffectNone;
      uint32_t scc_trans = kEffectNone;
      for (size_t w : scc) scc_dir |= g.direct_effects[w];
      scc_trans = scc_dir;
      for (size_t w : scc)
        for (size_t v : call_adj[w]) scc_trans |= g.call_transitive_effects[v];
      for (size_t w : scc) {
        g.scc_direct_effects[w] = scc_dir;
        g.call_transitive_effects[w] = scc_trans;
      }
    }

    // 2. Full call + callback-reference SCCs (transitive effect propagation).
    const auto ref_sccs = run_tarjan(N, ref_adj, nullptr);
    g.ref_transitive_effects.assign(N, kEffectNone);
    constexpr uint32_t kReduceRelevant =
        kEffectMessage | kEffectTargetRead | kEffectTargetWrite | kEffectRng |
        kEffectUnknownReduce | kEffectReduceEffect;
    for (const auto& scc : ref_sccs) {
      uint32_t eff = kEffectNone;
      for (size_t w : scc) eff |= g.direct_effects[w];
      for (size_t w : scc)
        for (size_t v : ref_adj[w]) eff |= g.ref_transitive_effects[v];
      for (size_t w : scc) {
        for (size_t v : reduce_adj[w]) {
          const bool same_scc =
              std::find(scc.begin(), scc.end(), v) != scc.end();
          const uint32_t callee_eff =
              same_scc ? eff : g.ref_transitive_effects[v];
          if ((callee_eff & kReduceRelevant) != 0) eff |= kEffectReduceEffect;
        }
      }
      for (size_t w : scc) g.ref_transitive_effects[w] = eff;
    }

    return g;
  }

  uint32_t fun_effects(const std::string& key) const {
    auto it = by_key.find(key);
    return it == by_key.end() ? kEffectNone
                              : ref_transitive_effects[it->second];
  }

  uint32_t expr_effects(
      const Expr& e, const std::map<std::string, const FunDef*>& funs) const {
    if (e.kind == Expr::LitInt || e.kind == Expr::LitReal) return kEffectNone;
    if (e.kind == Expr::Var && funs.empty()) return kEffectNone;
    uint32_t eff = kEffectNone;
    if (e.kind == Expr::FunApp) {
      if (stateful_intrinsic_kind(e)) eff |= kEffectTargetRead;
      if (is_rng_call_expr(e)) eff |= kEffectRng;
      if (higher_order_call(e)) eff |= kEffectSolver;
      if (e.fn_lib == Expr::Lib::UserDefined) {
        const std::string key = function_key(e);
        auto it = by_key.find(key);
        eff |= (it == by_key.end()) ? kEffectUnknownCall
                                    : ref_transitive_effects[it->second];
      }
      if (is_reduce_sum(e)) {
        if (e.args.empty() || e.args[0].kind != Expr::Var) {
          eff |= kEffectUnknownReduce;
        } else if (const FunDef* partial = find_function(funs, e.args[0])) {
          const uint32_t peff = fun_effects(function_key(*partial));
          eff |= peff;
          constexpr uint32_t kReduceRelevant =
              kEffectMessage | kEffectTargetRead | kEffectTargetWrite |
              kEffectRng | kEffectUnknownReduce | kEffectReduceEffect;
          if ((peff & kReduceRelevant) != 0) eff |= kEffectReduceEffect;
        } else {
          eff |= kEffectUnknownReduce;
        }
      }
    } else if (e.kind == Expr::Var) {
      if (const FunDef* cb = find_function(funs, e))
        eff |= fun_effects(function_key(*cb));
    }
    for (const Expr& a : e.args) eff |= expr_effects(a, funs);
    return eff;
  }
};

// Lightweight on-the-fly transitive effect query without constructing a full
// MirCallGraph (for one-shot probes in stanlir_lower_mir.cpp).
inline bool has_mir_effects(const FunDef* root_fn, const Expr* root_expr,
                            const std::map<std::string, const FunDef*>* funs,
                            uint32_t mask, bool follow_var_refs = true) {
  std::set<std::string> seen;
  std::vector<const FunDef*> todo;
  if (root_fn) {
    seen.insert(function_key(root_fn->name, root_fn->overload));
    todo.push_back(root_fn);
  }
  bool found = false;
  auto visit_expr = [&](auto&& self, const Expr& e) -> void {
    if (found) return;
    if ((mask & kEffectTargetRead) && stateful_intrinsic_kind(e)) {
      found = true;
      return;
    }
    if ((mask & kEffectRng) && is_rng_call_expr(e)) {
      found = true;
      return;
    }
    const bool user_call =
        e.kind == Expr::FunApp && e.fn_lib == Expr::Lib::UserDefined;
    if (user_call || (follow_var_refs && e.kind == Expr::Var)) {
      if (user_call && (mask & kEffectUnknownCall) && !funs) {
        found = true;
        return;
      }
      if (funs) {
        const std::string key = function_key(e);
        const auto g = funs->find(key);
        if (g == funs->end()) {
          if (user_call && (mask & kEffectUnknownCall)) {
            found = true;
            return;
          }
        } else if (seen.insert(key).second) {
          todo.push_back(g->second);
        }
      }
    }
    for (const Expr& a : e.args) self(self, a);
  };
  auto visit_stmt = [&](auto&& self, const Stmt& s) -> void {
    if (found) return;
    const std::string_view internal = internal_name(s);
    if (((mask & kEffectTargetWrite) && s.kind == Stmt::TargetPE) ||
        ((mask & kEffectMessage) && message_action(internal)) ||
        ((mask & kEffectPrint) && s.kind == Stmt::NRFunApp &&
         s.fn_name == "FnPrint") ||
        ((mask & kEffectCheck) && internal == "FnCheck")) {
      found = true;
      return;
    }
    if (const auto call = user_defined_statement_call(s))
      visit_expr(visit_expr, *call);
    for_each_expr(s, [&](const Expr& e) { visit_expr(visit_expr, e); });
    for (const Stmt& child : s.body) self(self, child);
  };
  if (root_expr) visit_expr(visit_expr, *root_expr);
  while (!todo.empty() && !found) {
    const FunDef* g = todo.back();
    todo.pop_back();
    for (const Stmt& st : g->body) visit_stmt(visit_stmt, st);
  }
  return found;
}

}  // namespace mir
}  // namespace stanli

#endif  // STANLI_MIR_EFFECTS_HPP
