// In-place functional updates: a chain of OP_SET_INDEX writes into the
// same vector must collapse onto one buffer (O(N) instead of O(N^2)) with
// values and gradients unchanged.
#include "density_ops.hpp"
#include "env_helpers.hpp"
#include "graph_helpers.hpp"
#include <stanli/graph.hpp>
#include <stanli/inplace.hpp>
#include <stanli/optable.hpp>

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

static int failures = 0;
static void expect(const char* what, bool ok) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what);
  }
}
static void expect_close(const char* what, double got, double want) {
  const double rel = std::abs(got - want) / std::max(std::abs(want), 1e-300);
  if (!(rel < 1e-12)) {
    ++failures;
    std::printf("FAIL %-26s got %.17g want %.17g rel %.2e\n", what, got, want,
                rel);
  }
}

using namespace stanli;
using stanli::testutil::Fills;
using stanli::testutil::reduce_into_result;

static double fill_at(int64_t i) { return 0.2 + 0.1 * (i % 3); }
static std::vector<double> run_grad(Graph g, const Fills& fills) {
  return testutil::run_grad(std::move(g), fills, fill_at);
}

// Two gradient evaluations must agree: an in-place chain that wrongly
// mutated a fill-backed slot would drift on the second pass.
static std::vector<double> run_grad_twice(Graph g, const Fills& fills) {
  Executor ex(std::move(g));
  for (const auto& f : fills) {
    double* p = ex.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < ex.n_params(); ++i) ex.params_data()[i] = fill_at(i);
  std::vector<double> first(1 + ex.n_params()), second(1 + ex.n_params());
  first[0] = ex.gradient(first.data() + 1);
  second[0] = ex.gradient(second.data() + 1);
  for (size_t i = 0; i < first.size(); ++i)
    expect_close(("repeat v" + std::to_string(i)).c_str(), second[i], first[i]);
  return second;
}

// radon_county_intercept's shape: per lane
//   mu_next = SET_INDEX(mu_prev, alpha_g + beta*x_n, n)
//   lp_n    = NORMAL(y_n, INDEX(mu_next, n), sigma)
// The read-back makes mu_next's LAST use the next lane's SET_INDEX, so a
// single-use rule would refuse; a last-use rule accepts.
static Graph build_chain(int L, Fills& fills, std::vector<int>& terms,
                         int* n_vec_slots) {
  Graph g;
  const int beta = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  const int mu0 = g.add_slot(L, false);  // declared vector: fill-backed
  fills.emplace_back(mu0, std::vector<double>((size_t)L, 0.0));
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  int prev = mu0;
  *n_vec_slots = 1;
  for (int n = 0; n < L; ++n) {
    const int prod = g.add_slot(1, false);
    g.add_op(OP_MUL, {beta, cslot(0.1 * n - 0.3)}, prod);
    const int nxt = g.add_slot(L, false);
    ++*n_vec_slots;
    g.add_op(OP_SET_INDEX, {prev, prod}, nxt, {n});
    const int rd = g.add_slot(1, false);
    g.add_op(OP_INDEX, {nxt}, rd, {n});
    const int lp = g.add_slot(1, false);
    const int id = stanli::testutil::add_density(
        g, OP_NORMAL_LPDF, {cslot(0.2 * n), rd, sigma}, lp);
    g.ops[id].variant = 0x06;
    terms.push_back(lp);
    prev = nxt;
  }
  return g;
}

// Two copying slices over a fill-backed vector. The first must keep its copy
// so every evaluation starts from the fill; the second can reuse that fresh
// output. The windows overlap deliberately: reverse must clear the later
// write's cells before the earlier write routes them to its RHS.
static Graph build_slice_chain(bool strided, Fills& fills,
                               std::vector<int>& first_pos,
                               std::vector<int>& second_pos) {
  const int N = 10, K = 4;
  Graph g;
  const int a = g.add_slot(K, true);
  const int b = g.add_slot(K, true);
  const int base = g.add_slot(N, false);
  std::vector<double> base_values(N);
  for (int i = 0; i < N; ++i) base_values[(size_t)i] = -0.4 + 0.1 * i;
  fills.emplace_back(base, base_values);

  const int first = g.add_slot(N, false);
  const int second = g.add_slot(N, false);
  if (strided) {
    g.add_op(OP_SET_SLICE_STRIDED, {base, a}, first, {0, 2});
    g.add_op(OP_SET_SLICE_STRIDED, {first, b}, second, {2, 2});
    first_pos = {0, 2, 4, 6};
    second_pos = {2, 4, 6, 8};
  } else {
    g.add_op(OP_SET_SLICE, {base, a}, first, {1});
    g.add_op(OP_SET_SLICE, {first, b}, second, {3});
    first_pos = {1, 2, 3, 4};
    second_pos = {3, 4, 5, 6};
  }
  const int weights = g.add_slot(N, false);
  std::vector<double> w(N);
  for (int i = 0; i < N; ++i) w[(size_t)i] = 0.5 + 0.25 * i;
  fills.emplace_back(weights, w);
  const int result = g.add_slot(1, false);
  g.add_op(OP_DOT, {second, weights}, result);
  g.result_slot = result;
  return g;
}

static void test_slice_chain(bool strided) {
  const std::string tag = strided ? "strided slice" : "contiguous slice";
  Fills fills;
  std::vector<int> first_pos, second_pos;
  Graph g = build_slice_chain(strided, fills, first_pos, second_pos);
  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);

  expect((tag + " one later rewrite").c_str(),
         make_inplace_updates(g, {}) == 1);
  int copying = 0, inplace = 0;
  for (const Op& op : g.ops) {
    if (strided) {
      copying += op.opcode == OP_SET_SLICE_STRIDED;
      inplace += op.opcode == OP_SET_SLICE_STRIDED_INPLACE;
    } else {
      copying += op.opcode == OP_SET_SLICE;
      inplace += op.opcode == OP_SET_SLICE_INPLACE;
    }
  }
  expect((tag + " keeps fill copy").c_str(), copying == 1);
  expect((tag + " uses one shared buffer").c_str(), inplace == 1);

  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect((tag + " gradient sizes").c_str(), got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);

  // Parameter slots a then b occupy the eight returned gradient cells.
  for (size_t k = 0; k < first_pos.size(); ++k) {
    bool overwritten = false;
    for (int p : second_pos) overwritten = overwritten || p == first_pos[k];
    const double expected = overwritten ? 0.0 : 0.5 + 0.25 * first_pos[k];
    expect_close((tag + " first rhs " + std::to_string(k)).c_str(), got[1 + k],
                 expected);
    expect_close((tag + " second rhs " + std::to_string(k)).c_str(),
                 got[1 + first_pos.size() + k], 0.5 + 0.25 * second_pos[k]);
  }
}

static void test_slice_rewrite_bails() {
  {  // A base read outside the graph is never overwritten.
    Fills fills;
    std::vector<int> first_pos, second_pos;
    Graph g = build_slice_chain(true, fills, first_pos, second_pos);
    const int second_base = g.ops[1].in[0];
    expect("slice root blocks rewrite",
           make_inplace_updates(g, {second_base}) == 0);
  }
  {  // Direct base/RHS aliasing is unsafe in both sweeps.
    Graph g;
    const int rhs = g.add_slot(4, true);
    const int fill = g.add_slot(4, false);
    const int fresh = g.add_slot(4, false);
    g.add_op(OP_SET_SLICE, {fill, rhs}, fresh, {0});
    const int out = g.add_slot(4, false);
    g.add_op(OP_SET_SLICE, {fresh, fresh}, out, {0});
    expect("slice base-rhs alias refused", make_inplace_updates(g, {}) == 0);
  }
  {  // A malformed comb fails closed without overflowing its bound check.
    Graph g;
    const int rhs = g.add_slot(4, true);
    const int fill = g.add_slot(8, false);
    const int fresh = g.add_slot(8, false);
    g.add_op(OP_SET_SLICE, {fill, rhs}, fresh, {0});
    const int out = g.add_slot(8, false);
    g.add_op(OP_SET_SLICE_STRIDED, {fresh, rhs}, out,
             {7, std::numeric_limits<int>::max()});
    expect("slice malformed range refused", make_inplace_updates(g, {}) == 0);
  }
  {  // Pre-existing destructive writers do not make a fill a fresh value.
    Graph g;
    const int rhs = g.add_slot(2, true);
    const int fill = g.add_slot(6, false);
    const int scalar = g.add_slot(1, true);
    g.add_op(OP_SET_INDEX_INPLACE, {fill, scalar}, fill, {0});
    const int out = g.add_slot(6, false);
    g.add_op(OP_SET_SLICE, {fill, rhs}, out, {1});
    expect("prior inplace writer is not a producer",
           make_inplace_updates(g, {}) == 0);
  }
  {  // An output-reading aliased op invalidates an earlier safe producer.
    Graph g;
    const int rhs = g.add_slot(2, true);
    const int fill = g.add_slot(4, false);
    const int fresh = g.add_slot(4, false);
    g.add_op(OP_SET_SLICE, {fill, rhs}, fresh, {0});
    g.add_op(OP_EXPV, {fresh}, fresh);
    const int out = g.add_slot(4, false);
    g.add_op(OP_SET_SLICE, {fresh, rhs}, out, {2});
    expect("aliased exp clears producer safety",
           make_inplace_updates(g, {}) == 0);
  }
  {  // A malformed destructive opcode must not certify a fresh output.
    Graph g;
    const int rhs = g.add_slot(2, true);
    const int fill = g.add_slot(4, false);
    const int fresh = g.add_slot(4, false);
    g.add_op(OP_SET_SLICE, {fill, rhs}, fresh, {0});
    const int malformed = g.add_slot(4, false);
    g.add_op(OP_SET_SLICE_INPLACE, {fresh, rhs}, malformed, {0});
    const int out = g.add_slot(4, false);
    g.add_op(OP_SET_SLICE, {malformed, rhs}, out, {2});
    expect("malformed inplace is not a safe producer",
           make_inplace_updates(g, {}) == 0);
  }
}

// Last-use and earlier-reader proofs are not enough: the op that produced the
// base can need its own output value during reverse. EXPV does. Its first
// update must therefore copy, while that copying store safely produces the
// version a second update may reuse.
static void test_output_reading_producer_keeps_copy() {
  Graph g;
  const int p = g.add_slot(4, true);
  const int first_rhs = g.add_slot(2, true);
  const int second_rhs = g.add_slot(2, true);
  const int exp_p = g.add_slot(4, false);
  g.add_op(OP_EXPV, {p}, exp_p);
  const int old = g.add_slot(1, false);
  g.add_op(OP_INDEX, {exp_p}, old, {0});
  const int first = g.add_slot(4, false);
  g.add_op(OP_SET_SLICE, {exp_p, first_rhs}, first, {0});
  const int second = g.add_slot(4, false);
  g.add_op(OP_SET_SLICE, {first, second_rhs}, second, {2});
  const int sum = g.add_slot(1, false);
  g.add_op(OP_SUM_VEC, {second}, sum);
  const int result = g.add_slot(1, false);
  g.add_op(OP_ADD, {old, sum}, result);
  g.result_slot = result;

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), {});
  expect("exp producer keeps first slice copy",
         make_inplace_updates(g, {}) == 1);
  int copying = 0, inplace = 0;
  for (const Op& op : g.ops) {
    copying += op.opcode == OP_SET_SLICE;
    inplace += op.opcode == OP_SET_SLICE_INPLACE;
  }
  expect("exp producer one copying slice", copying == 1);
  expect("exp producer later slice inplace", inplace == 1);
  const std::vector<double> got = run_grad_twice(std::move(g), {});
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("exp producer v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// Reroll can leave scalar destructive stores after the slice stores it
// creates. If an earlier slice is then aliased back to its base, both sides
// of every already-in-place op must follow that rename. Resolving only in[0]
// leaves out pointing at the tombstoned slot (the five-model corpus failure
// this regression was distilled from).
static void test_slice_rename_rebinds_existing_inplace_output() {
  Graph g;
  const int a = g.add_slot(2, true);
  const int b = g.add_slot(2, true);
  const int scalar = g.add_slot(1, true);
  const int base = g.add_slot(6, false);
  const int first = g.add_slot(6, false);
  g.add_op(OP_SET_SLICE, {base, a}, first, {0});
  const int second = g.add_slot(6, false);
  g.add_op(OP_SET_SLICE, {first, b}, second, {2});
  g.add_op(OP_SET_INDEX_INPLACE, {second, scalar}, second, {5});
  const int weights = g.add_slot(6, false);
  const int result = g.add_slot(1, false);
  g.add_op(OP_DOT, {second, weights}, result);
  g.result_slot = result;
  Fills fills{{base, {0.1, 0.2, 0.3, 0.4, 0.5, 0.6}},
              {weights, {0.5, 0.75, 1.0, 1.25, 1.5, 1.75}}};

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  expect("slice rename rewrites later copy", make_inplace_updates(g, {}) == 1);
  expect("slice rename tombstones old output", g.slots[second].len == 0);
  const Op& terminal = g.ops[2];
  expect("existing inplace output follows input rename",
         terminal.opcode == OP_SET_INDEX_INPLACE && terminal.in[0] == first &&
             terminal.out == first);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("slice rebind v" + std::to_string(i)).c_str(), got[i],
                 want[i]);
}

// Store-to-load forwarding caches the last scalar element write. An
// intervening in-place slice invalidates that cache: the later read must see
// the slice RHS, not the stale scalar value.
static void test_slice_invalidates_store_forwarding(bool strided) {
  const std::string tag =
      strided ? "strided slice invalidates" : "slice invalidates";
  Graph g;
  const int scalar = g.add_slot(1, true);
  const int rhs = g.add_slot(2, true);
  const int template_vec = g.add_slot(4, false);
  const int base = g.add_slot(4, false);
  // This first functional store keeps its fill copy and is an explicitly
  // value-free producer. Store forwarding will cache its element.
  g.add_op(OP_SET_INDEX, {template_vec, scalar}, base, {1});
  const int updated = g.add_slot(4, false);
  if (strided)
    g.add_op(OP_SET_SLICE_STRIDED, {base, rhs}, updated, {1, 2});
  else
    g.add_op(OP_SET_SLICE, {base, rhs}, updated, {1});
  const int read = g.add_slot(1, false);
  g.add_op(OP_INDEX, {updated}, read, {1});
  // Keep the INDEX itself out of the root set so forwarding would really
  // drop it if the intervening slice failed to invalidate the cache.
  const int result = g.add_slot(1, false);
  g.add_op(OP_EXPV, {read}, result);
  g.result_slot = result;

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), {});
  expect((tag + " rewrites").c_str(), make_inplace_updates(g, {}) == 1);
  expect((tag + " keeps later read").c_str(),
         forward_stores_to_loads(g, {}) == 0);
  int reads = 0;
  for (const Op& op : g.ops) reads += op.opcode == OP_INDEX;
  expect((tag + " index survives").c_str(), reads == 1);
  const std::vector<double> got = run_grad_twice(std::move(g), {});
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
}

static void test_chain_collapses() {
  const int L = 8;
  Fills fills;
  std::vector<int> terms;
  int n_vec = 0;
  Graph g = build_chain(L, fills, terms, &n_vec);
  expect("built L+1 vector slots", n_vec == L + 1);

  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  const int n_inplace = make_inplace_updates(g, /*roots=*/{});
  // Every write but the first (whose source is the fill-backed mu0) can
  // become destructive.
  expect("L-1 writes made in place", n_inplace == L - 1);
  int copies = 0, inplaces = 0;
  for (const Op& op : g.ops) {
    copies += op.opcode == OP_SET_INDEX;
    inplaces += op.opcode == OP_SET_INDEX_INPLACE;
  }
  expect("one copying write left", copies == 1);
  expect("rest in place", inplaces == L - 1);

  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("chain v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// A later reader of the pre-write vector forbids the rewrite: the write is
// no longer the last use.
static void test_bail_later_reader() {
  const int L = 6;
  Fills fills;
  std::vector<int> terms;
  int n_vec = 0;
  Graph g = build_chain(L, fills, terms, &n_vec);
  // Find the second SET_INDEX and read its INPUT vector after the chain.
  int second_in = -1, seen = 0;
  for (const Op& op : g.ops)
    if (op.opcode == OP_SET_INDEX && ++seen == 2) second_in = op.in[0];
  expect("found second write", second_in >= 0);
  const int late = g.add_slot(1, false);
  g.add_op(OP_INDEX, {second_in}, late, {0});  // reads a mid-chain value
  const int lp = g.add_slot(1, false);
  // slot 1 is build_chain's sigma parameter (positive at the eval point).
  const int id =
      stanli::testutil::add_density(g, OP_NORMAL_LPDF, {late, late, 1}, lp);
  g.ops[id].variant = 0x06;
  terms.push_back(lp);

  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  const int n_inplace = make_inplace_updates(g, {});
  // The write feeding `second_in`'s reader must stay a copy; the writes
  // after it are still free to be destructive.
  expect("late reader blocks one write", n_inplace == L - 2);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("reader v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// A root (read straight out of the arena, no consuming op) blocks it too.
static void test_bail_root() {
  const int L = 6;
  Fills fills;
  std::vector<int> terms;
  int n_vec = 0;
  Graph g = build_chain(L, fills, terms, &n_vec);
  int second_in = -1, seen = 0;
  for (const Op& op : g.ops)
    if (op.opcode == OP_SET_INDEX && ++seen == 2) second_in = op.in[0];
  const int n_inplace = make_inplace_updates(g, {second_in});
  expect("root blocks one write", n_inplace == L - 2);
}

// The hmm_example shape, and the reason a last-use rule alone is not
// enough: `acc` is filled element by element, read WHOLE, then refilled
// for the next time step. A legacy nested-replay backward replays the
// function on its input values, so those values must still be there
// during the reverse sweep -- a destructive refill would hand it the next
// step's numbers. Caught by the corpus A/B: 8 models, deviations up to
// 1.7e+05 relative.
//
// The reader here is softmax, which is still legacy. log_sum_exp used to
// play this role and no longer does: mixture.cpp made it native, so its
// partials live in scratch and it stopped blocking (see the test below).
static void test_bail_value_reading_consumer() {
  const int K = 2, T = 4;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int acc0 = g.add_slot(K, false);
  fills.emplace_back(acc0, std::vector<double>((size_t)K, 0.0));
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  int acc = acc0;
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < K; ++k) {
      const int v = g.add_slot(1, false);
      // The spread WITHIN a step must vary across steps, or every step's
      // softmax is the same and replaying on the wrong values still gives
      // the right gradient -- the bug would hide.
      g.add_op(OP_MUL, {mu, cslot(0.3 + 0.9 * t * (k + 1))}, v);
      const int nxt = g.add_slot(K, false);
      g.add_op(OP_SET_INDEX, {acc, v}, nxt, {k});
      acc = nxt;
    }
    const int sm = g.add_slot(K, false);
    g.add_op(OP_SOFTMAX, {acc}, sm);  // legacy: replays on the values
    const int s = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {sm}, s);
    terms.push_back(s);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  const int n_inplace = make_inplace_updates(g, {});
  // The exact boundary: each step's FIRST write must copy, which is what
  // preserves the previous step's buffer for that step's log_sum_exp
  // backward; the second write may then destroy that fresh copy, because
  // this step's log_sum_exp has not read it yet. One in-place per step.
  expect("one destructive write per step", n_inplace == T);
  int copies = 0;
  for (const Op& op : g.ops) copies += op.opcode == OP_SET_INDEX;
  expect("one preserved copy per step", copies == T);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("hmm sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("hmm v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// The radon shape end to end: write mu[n], read it straight back, and
// never touch mu again. Both the write and the read should disappear,
// leaving arithmetic the re-roll pass can vectorize.
static void test_store_to_load_forwarding() {
  const int L = 8;
  Fills fills;
  std::vector<int> terms;
  int n_vec = 0;
  Graph g = build_chain(L, fills, terms, &n_vec);

  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  make_inplace_updates(g, {});
  const int removed = forward_stores_to_loads(g, {});
  // L read-backs plus the L writes they made redundant.
  expect("forwarded and swept 2L ops", removed == 2 * L);
  for (const Op& op : g.ops) {
    expect("no writes left",
           op.opcode != OP_SET_INDEX && op.opcode != OP_SET_INDEX_INPLACE);
    expect("no reads left", op.opcode != OP_INDEX);
  }
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("fwd sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("fwd v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// `p[i] = a + b; p[i] = inv_logit(p[i]);`
// What reads the vector between its two writes to one element. The copy
// cases read it as the base of a copying store, and kStoreValue reads it as
// the value that a slice store writes into a longer vector.
enum class Between {
  kNothing,
  kOtherElement,
  kWholeVector,
  kCopyElement,
  kCopySlice,
  kStoreValue
};

static Graph build_double_store(int L, Between between, Fills& fills,
                                std::vector<int>& terms) {
  Graph g;
  const int beta = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  const int p0 = g.add_slot(L, false);
  fills.emplace_back(p0, std::vector<double>((size_t)L, 0.0));
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  int prev = p0;
  for (int n = 0; n < L; ++n) {
    const int prod = g.add_slot(1, false);
    g.add_op(OP_MUL, {beta, cslot(0.1 * n - 0.3)}, prod);
    const int first = g.add_slot(L, false);
    g.add_op(OP_SET_INDEX, {prev, prod}, first, {n});
    const int rd = g.add_slot(1, false);
    g.add_op(OP_INDEX, {first}, rd, {n});
    if (between == Between::kOtherElement) {
      const int other = g.add_slot(1, false);
      g.add_op(OP_INDEX, {first}, other, {(n + 1) % L});
      const int sq = g.add_slot(1, false);
      g.add_op(OP_MUL, {other, other}, sq);
      terms.push_back(sq);
    } else if (between == Between::kWholeVector) {
      const int lse = g.add_slot(1, false);
      g.add_op(OP_LOG_SUM_EXP, {first}, lse);
      terms.push_back(lse);
    } else if (between == Between::kCopyElement ||
               between == Between::kCopySlice) {
      const int copy = g.add_slot(L, false);
      const uint16_t store =
          between == Between::kCopyElement ? OP_SET_INDEX : OP_SET_SLICE;
      g.add_op(store, {first, cslot(0.5)}, copy, {(n + 1) % L});
      const int sum = g.add_slot(1, false);
      g.add_op(OP_SUM_VEC, {copy}, sum);
      terms.push_back(sum);
    } else if (between == Between::kStoreValue) {
      const int zeros = g.add_slot(L + 1, false);
      fills.emplace_back(zeros, std::vector<double>((size_t)L + 1, 0.0));
      const int wide = g.add_slot(L + 1, false);
      g.add_op(OP_SET_SLICE, {zeros, first}, wide, {1});
      const int sum = g.add_slot(1, false);
      g.add_op(OP_SUM_VEC, {wide}, sum);
      terms.push_back(sum);
    }
    const int e = g.add_slot(1, false);
    g.add_op(OP_EXPV, {rd}, e);
    const int second = g.add_slot(L, false);
    g.add_op(OP_SET_INDEX, {first, e}, second, {n});
    prev = second;
  }
  const int lp = g.add_slot(1, false);
  const int ydata = g.add_slot(L, false);
  std::vector<double> yv((size_t)L);
  for (int i = 0; i < L; ++i) yv[(size_t)i] = 0.3 * i - 0.5;
  fills.emplace_back(ydata, yv);
  const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                               {ydata, prev, sigma}, lp);
  g.ops[id].variant = 0x06;
  terms.push_back(lp);
  return g;
}

static void test_first_store_after_add_is_destructive() {
  const int L = 8;
  Graph g;
  Fills fills;
  const int t = g.add_slot(1, true);
  const int sigma = g.add_slot(1, true);
  const int base = g.add_slot(L, false);
  g.add_op(OP_REP_VEC, {t}, base);
  const int shifted = g.add_slot(L, false);
  g.add_op(OP_ADD, {base, sigma}, shifted);
  int prev = shifted;
  for (int n = 0; n < L; ++n) {
    const int cur = g.add_slot(1, false);
    g.add_op(OP_INDEX, {prev}, cur, {n});
    const int c = g.add_slot(1, false);
    fills.emplace_back(c, std::vector<double>{0.1 * n - 0.3});
    const int v = g.add_slot(1, false);
    g.add_op(OP_ADD, {cur, c}, v);
    const int next = g.add_slot(L, false);
    g.add_op(OP_SET_INDEX, {prev, v}, next, {n});
    prev = next;
  }
  const int lp = g.add_slot(1, false);
  const int ydata = g.add_slot(L, false);
  std::vector<double> yv((size_t)L);
  for (int i = 0; i < L; ++i) yv[(size_t)i] = 0.3 * i - 0.5;
  fills.emplace_back(ydata, yv);
  const int id = stanli::testutil::add_density(g, OP_NORMAL_LPDF,
                                               {ydata, prev, sigma}, lp);
  g.ops[id].variant = 0x06;
  std::vector<int> terms{lp};

  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);
  expect("every write after an add is destructive",
         make_inplace_updates(g, {}) == L);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("add chain sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("add chain v" + std::to_string(i)).c_str(), got[i], want[i]);
}

static int count_stores(const Graph& g) {
  int n = 0;
  for (const Op& op : g.ops)
    n += op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE;
  return n;
}

static void test_superseded_store_dropped() {
  const int L = 8;
  struct Case {
    const char* name;
    Between between;
    int stores;
  };
  const Case cases[] = {
      // Lane 0 copies the fill-backed declaration and keeps its first write.
      {"superseded", Between::kNothing, L + 1},
      {"other element read keeps both", Between::kOtherElement, 2 * L},
      {"whole vector read keeps both", Between::kWholeVector, 2 * L},
      {"element copy keeps both", Between::kCopyElement, 3 * L},
      {"slice copy keeps both", Between::kCopySlice, 2 * L},
      {"stored as a value keeps both", Between::kStoreValue, 2 * L},
  };
  for (const Case& c : cases) {
    const std::string tag = c.name;
    Fills fills;
    std::vector<int> terms;
    Graph g = build_double_store(L, c.between, fills, terms);
    Graph ref = g;
    reduce_into_result(ref, terms);
    const std::vector<double> want = run_grad(std::move(ref), fills);

    Graph inplace_only = g;
    make_inplace_updates(inplace_only, {});
    reduce_into_result(inplace_only, terms);
    const std::vector<double> got_inplace =
        run_grad_twice(std::move(inplace_only), fills);
    for (size_t i = 0; i < want.size() && i < got_inplace.size(); ++i)
      expect_close((tag + " in place only v" + std::to_string(i)).c_str(),
                   got_inplace[i], want[i]);

    make_inplace_updates(g, {});
    forward_stores_to_loads(g, {});
    expect((tag + ": stores left").c_str(), count_stores(g) == c.stores);
    reduce_into_result(g, terms);
    const std::vector<double> got = run_grad_twice(std::move(g), fills);
    expect((tag + ": sizes").c_str(), got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect_close((tag + " v" + std::to_string(i)).c_str(), got[i], want[i]);
  }
}

// When the vector IS read as a whole afterwards, its writes are live and
// must survive, even though the per-element read-backs still forward.
static void test_keeps_live_writes() {
  const int L = 6;
  Fills fills;
  std::vector<int> terms;
  int n_vec = 0;
  Graph g = build_chain(L, fills, terms, &n_vec);
  int final_vec = -1;
  for (const Op& op : g.ops)
    if (op.opcode == OP_SET_INDEX) final_vec = op.out;
  const int lse = g.add_slot(1, false);
  g.add_op(OP_LOG_SUM_EXP, {final_vec}, lse);  // whole-vector read
  terms.push_back(lse);

  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  make_inplace_updates(g, {});
  forward_stores_to_loads(g, {});
  int writes = 0;
  for (const Op& op : g.ops)
    writes += op.opcode == OP_SET_INDEX || op.opcode == OP_SET_INDEX_INPLACE;
  expect("live writes kept", writes == L);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("live v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// The same shape with log_sum_exp, which mixture.cpp made native: its
// partials are stashed in scratch, so nothing needs the buffer's values
// at reverse time and every write after the first may be destructive.
static void test_native_lse_allows_destructive() {
  const int K = 2, T = 4;
  Graph g;
  Fills fills;
  const int mu = g.add_slot(1, true);
  const int acc0 = g.add_slot(K, false);
  fills.emplace_back(acc0, std::vector<double>((size_t)K, 0.0));
  auto cslot = [&](double v) {
    const int s = g.add_slot(1, false);
    fills.emplace_back(s, std::vector<double>{v});
    return s;
  };
  std::vector<int> terms;
  int acc = acc0;
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < K; ++k) {
      const int v = g.add_slot(1, false);
      g.add_op(OP_MUL, {mu, cslot(0.3 + 0.9 * t * (k + 1))}, v);
      const int nxt = g.add_slot(K, false);
      g.add_op(OP_SET_INDEX, {acc, v}, nxt, {k});
      acc = nxt;
    }
    const int lse = g.add_slot(1, false);
    g.add_op(OP_LOG_SUM_EXP, {acc}, lse);
    terms.push_back(lse);
  }
  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  const int n_inplace = make_inplace_updates(g, {});
  // Only the first write, whose source is the fill-backed acc0, copies.
  expect("native lse frees every later write", n_inplace == T * K - 1);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("native lse sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect_close(("nlse v" + std::to_string(i)).c_str(), got[i], want[i]);
}

// The other half of the O(N^2) fix: the dead intermediate slots of a
// collapsed chain must stop occupying arena. bind_() sizes the arenas from
// slot lengths, not from which slots ops still reference, so without the
// dead-slot sweep the memory stayed quadratic even after the ops collapsed
// (2.58 GB on radon_county_intercept, unchanged by the pass until the sweep
// landed).
static void test_dead_slots_freed() {
  const int N = 64;
  Fills fills;
  std::vector<int> terms;
  int n_vec_slots = 0;
  Graph g = build_chain(N, fills, terms, &n_vec_slots);
  const int64_t before = [&] {
    int64_t s = 0;
    for (const auto& sl : g.slots) s += sl.len;
    return s;
  }();
  std::vector<int> roots = terms;
  make_inplace_updates(g, roots);
  forward_stores_to_loads(g, roots);
  int64_t after = 0;
  for (const auto& sl : g.slots) after += sl.len;
  // The chain alone held N vectors of length N. Afterwards the total must
  // be linear in N -- a generous constant, but nowhere near N*N/2.
  expect("chain arena was quadratic", before > (int64_t)N * N / 2);
  expect("dead slots freed (arena linear)", after < (int64_t)(8 * N + 64));
}

// STANLI_NO_INPLACE switches both entry points off; inplace.cpp reads the
// variable once per pass. harnesses/ab_corpus.py builds its whole A side out
// of this and the three sibling switches, so a rename here would leave that
// oracle comparing the optimized graph against itself, green, with no ctest
// to catch it.
static void test_env_disable() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const int L = 8;
  Fills fills;
  std::vector<int> terms;
  int n_vec = 0;
  Graph g = build_chain(L, fills, terms, &n_vec);
  const size_t before = g.ops.size();

  test_setenv("STANLI_NO_INPLACE", "1", 1);
  expect("disabled: no writes made in place", make_inplace_updates(g, {}) == 0);
  expect("disabled: no stores forwarded", forward_stores_to_loads(g, {}) == 0);
  expect("disabled: graph untouched", g.ops.size() == before);
  for (const Op& op : g.ops)
    expect("disabled: no destructive write", op.opcode != OP_SET_INDEX_INPLACE);
  test_unsetenv("STANLI_NO_INPLACE");

  // The same graph with the switch off: both passes do their work.
  expect("enabled: writes made in place", make_inplace_updates(g, {}) == L - 1);
  expect("enabled: stores forwarded", forward_stores_to_loads(g, {}) == 2 * L);
}

// normal_mixture_k's shape: per data point the vectorized lanes fill a
// K-element scratch vector whole, then reduce it. `partial` leaves the
// first element to an earlier write, which is what a real window store
// looks like; `elsewhere` gives the stored value a second reader.
static Graph build_full_store_chain(int L, int K, Fills& fills,
                                    std::vector<int>& terms, int* vec_out,
                                    bool partial = false,
                                    bool elsewhere = false) {
  Graph g;
  const int p = g.add_slot(K, true);
  const int c = g.add_slot(K, false);
  fills.push_back({c, std::vector<double>((size_t)K, 0.5)});
  const int vec = g.add_slot(K, false);
  *vec_out = vec;
  g.add_op(OP_ADD, {p, c}, vec);  // the scratch starts out defined
  for (int l = 0; l < L; ++l) {
    const int val = g.add_slot(partial ? K - 1 : K, false);
    if (partial) {
      const int w = g.add_slot(K - 1, false);
      g.add_op(OP_SLICE, {p}, w, {1});
      g.add_op(OP_EXPV, {w}, val);
    } else {
      g.add_op(OP_EXPV, {p}, val);
    }
    Op st;
    st.opcode = OP_SET_SLICE_INPLACE;
    st.n_in = 2;
    st.in[0] = vec;
    st.in[1] = val;
    st.out = vec;
    g.idata_pool.push_back({partial ? 1 : 0});
    st.idata = g.idata_pool.back().data();
    st.n_idata = 1;
    g.ops.push_back(st);
    const int lse = g.add_slot(1, false);
    g.add_op(OP_LOG_SUM_EXP, {vec}, lse);
    terms.push_back(lse);
    if (elsewhere) {
      const int s = g.add_slot(1, false);
      g.add_op(OP_LOG_SUM_EXP, {val}, s);
      terms.push_back(s);
    }
  }
  return g;
}

static int count_opcode(const Graph& g, uint16_t oc) {
  int n = 0;
  for (const Op& op : g.ops) n += op.opcode == oc;
  return n;
}

// The whole destination is overwritten every iteration, so every store is
// a rename: the reduction reads the fused value itself.
static void test_full_extent_stores_elided() {
  const int L = 6, K = 5;
  Fills fills;
  std::vector<int> terms;
  int vec = 0;
  Graph g = build_full_store_chain(L, K, fills, terms, &vec);

  Graph ref = g;
  reduce_into_result(ref, terms);
  const std::vector<double> want = run_grad(std::move(ref), fills);

  expect("elided every full store", elide_full_extent_stores(g, {}) == L);
  expect("no slice stores left", count_opcode(g, OP_SET_SLICE_INPLACE) == 0);
  reduce_into_result(g, terms);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  expect("elide sizes", got.size() == want.size());
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect(("elide bitwise v" + std::to_string(i)).c_str(), got[i] == want[i]);
}

// A window store leaves elements the value does not supply: it stays.
static void test_window_store_kept() {
  const int L = 4, K = 5;
  Fills fills;
  std::vector<int> terms;
  int vec = 0;
  Graph g = build_full_store_chain(L, K, fills, terms, &vec, true);
  expect("window store not elided", elide_full_extent_stores(g, {}) == 0);
  expect("window stores intact", count_opcode(g, OP_SET_SLICE_INPLACE) == L);
}

// A second reader of the stored value would receive the destination's
// adjoints in a different order, so the store stays.
static void test_shared_value_kept() {
  const int L = 4, K = 5;
  Fills fills;
  std::vector<int> terms;
  int vec = 0;
  Graph g = build_full_store_chain(L, K, fills, terms, &vec, false, true);
  expect("shared value not elided", elide_full_extent_stores(g, {}) == 0);
}

// The destination is read from outside the graph: it must still be written.
static void test_root_destination_kept() {
  const int L = 3, K = 5;
  Fills fills;
  std::vector<int> terms;
  int vec = 0;
  Graph g = build_full_store_chain(L, K, fills, terms, &vec);
  expect("root destination not elided",
         elide_full_extent_stores(g, {vec}) == 0);
}

static void test_elide_env_disable() {
  SKIP_WITHOUT_DEBUG_SWITCHES();
  const int L = 3, K = 5;
  Fills fills;
  std::vector<int> terms;
  int vec = 0;
  Graph g = build_full_store_chain(L, K, fills, terms, &vec);
  test_setenv("STANLI_NO_INPLACE", "1", 1);
  expect("disabled: no stores elided", elide_full_extent_stores(g, {}) == 0);
  test_unsetenv("STANLI_NO_INPLACE");
}

// The copying form covers its whole fresh output too: its readers want the
// value it was handed, so the copy goes.
static void test_copying_full_store_elided() {
  const int K = 4;
  Fills fills;
  Graph g;
  const int p = g.add_slot(K, true);
  const int base = g.add_slot(K, false);
  fills.push_back({base, std::vector<double>((size_t)K, 0.25)});
  const int val = g.add_slot(K, false);
  g.add_op(OP_EXPV, {p}, val);
  const int copy = g.add_slot(K, false);
  g.add_op(OP_SET_SLICE, {base, val}, copy, {0});
  const int out = g.add_slot(1, false);
  g.add_op(OP_LOG_SUM_EXP, {copy}, out);
  g.result_slot = out;

  Graph ref = g;
  const std::vector<double> want = run_grad(std::move(ref), fills);
  expect("copying full store elided", elide_full_extent_stores(g, {}) == 1);
  expect("copy gone", count_opcode(g, OP_SET_SLICE) == 0);
  const std::vector<double> got = run_grad_twice(std::move(g), fills);
  for (size_t i = 0; i < want.size() && i < got.size(); ++i)
    expect(("copying elide bitwise v" + std::to_string(i)).c_str(),
           got[i] == want[i]);
}

// Full-range copies may bypass their buffer only when the source has no
// other reader: its reverse accumulation then still starts from zero.
static void test_identity_slices() {
  for (int mode = 0; mode < 7; ++mode) {
    if (mode == 6 && !debug_switches_available()) continue;
    Graph g;
    const int p = g.add_slot(4, true);
    const int source = g.add_slot(4, false);
    g.add_op(OP_EXPV, {p}, source);
    const int copied = g.add_slot(mode == 1 ? 3 : 4, false);
    g.add_op(OP_SLICE, {source}, copied, {mode == 1 ? 1 : 0});
    const int first = g.add_slot(1, false);
    g.add_op(OP_LOG_SUM_EXP, {copied}, first);
    const int second = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {mode == 2 ? source : copied}, second);
    if (mode == 4) g.add_op(OP_EXPV, {p}, source);
    if (mode == 5) g.add_op(OP_EXPV, {p}, copied);
    reduce_into_result(g, {first, second});
    const auto want = run_grad(g, {});
    const std::vector<int> roots =
        mode == 3 ? std::vector<int>{copied} : std::vector<int>{};
    if (mode == 6) test_setenv("STANLI_NO_INPLACE", "1", 1);
    expect("identity slice eligibility",
           elide_full_extent_stores(g, roots) == (mode == 0 ? 1 : 0));
    if (mode == 6) test_unsetenv("STANLI_NO_INPLACE");
    expect("identity slice graph", count_opcode(g, OP_SLICE) == (mode != 0));
    const auto got = run_grad_twice(std::move(g), {});
    expect("identity slice result size", got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect("identity slice bitwise result", got[i] == want[i]);
  }
}

// Dead element stores: an in-place element write overwritten at the same index
// with no intervening read is dropped along with any pure linear dead producer;
// an intervening read of that element prevents elision, and nonlinear dead
// producers are preserved for NaN/Inf adjoint parity.
static void test_elide_dead_element_stores() {
  for (const bool intervening_read : {false, true}) {
    Graph g;
    Fills fills;
    const int p = g.add_slot(2, true);
    const int x0 = g.add_slot(1, false);
    const int x1 = g.add_slot(1, false);
    g.add_op(OP_INDEX, {p}, x0, {0});
    g.add_op(OP_INDEX, {p}, x1, {1});
    const int dead_val = g.add_slot(1, false);
    g.add_op(OP_SUB, {x0, x1}, dead_val);  // dead unless intervening_read
    const int live_val = g.add_slot(1, false);
    g.add_op(OP_SQUARE, {x1}, live_val);
    const int v = g.add_slot(3, false);
    fills.emplace_back(v, std::vector<double>{0.0, 0.0, 0.0});
    g.add_op(OP_SET_INDEX_INPLACE, {v, dead_val}, v, {0});
    int extra_term = -1;
    if (intervening_read) {
      extra_term = g.add_slot(1, false);
      g.add_op(OP_INDEX, {v}, extra_term, {0});
    }
    g.add_op(OP_SET_INDEX_INPLACE, {v, live_val}, v, {0});  // overwrites v[0]
    g.add_op(OP_SET_INDEX_INPLACE, {v, x1}, v, {1});
    const int sum = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {v}, sum);
    if (intervening_read)
      reduce_into_result(g, {sum, extra_term});
    else
      g.result_slot = sum;

    Graph ref = g;
    const std::vector<double> want = run_grad(std::move(ref), fills);
    const int removed = elide_dead_element_stores(g, {}, DeadStoreMode::Full);
    if (intervening_read) {
      expect("intervening read prevents dead element store elision",
             removed == 0);
      expect("intervening read keeps OP_SUB", count_opcode(g, OP_SUB) == 1);
    } else {
      expect("overwritten element store and linear producer elided",
             removed >= 2);
      expect("dead linear producer dropped", count_opcode(g, OP_SUB) == 0);
    }
    const std::vector<double> got = run_grad_twice(std::move(g), fills);
    expect("dead element elision result size", got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect("dead element elision bitwise parity", got[i] == want[i]);
  }
  // Nonlinear dead producer (OP_LOGV) must be preserved so out-of-domain
  // NaN adjoints (0 * NaN = NaN) stay identical to Stan Math.
  {
    Graph g;
    Fills fills;
    const int p = g.add_slot(1, true);
    const int dead_log = g.add_slot(1, false);
    g.add_op(OP_LOGV, {p}, dead_log);
    const int v = g.add_slot(2, false);
    fills.emplace_back(v, std::vector<double>{0.0, 0.0});
    g.add_op(OP_SET_INDEX_INPLACE, {v, dead_log}, v, {0});
    g.add_op(OP_SET_INDEX_INPLACE, {v, p}, v, {0});
    const int sum = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {v}, sum);
    g.result_slot = sum;
    const int removed = elide_dead_element_stores(g, {}, DeadStoreMode::Full);
    expect("overwritten store dropped while nonlinear OP_LOGV stays",
           removed == 1 && count_opcode(g, OP_LOGV) == 1);
  }
  // A defining OP_REP_VEC whose every element is overwritten by surviving
  // OP_SET_INDEX_INPLACE ops must NOT be dropped, so the in-place stores keep
  // a defining local-storage writer (e.g. inside reduce_sum callbacks).
  {
    Graph g;
    Fills fills;
    const int p = g.add_slot(2, true);
    const int x0 = g.add_slot(1, false);
    const int x1 = g.add_slot(1, false);
    g.add_op(OP_INDEX, {p}, x0, {0});
    g.add_op(OP_INDEX, {p}, x1, {1});
    const int zero = g.add_slot(1, false);
    fills.emplace_back(zero, std::vector<double>{0.0});
    const int v = g.add_slot(2, false);
    g.add_op(OP_REP_VEC, {zero}, v);
    g.add_op(OP_SET_INDEX_INPLACE, {v, x0}, v, {0});
    g.add_op(OP_SET_INDEX_INPLACE, {v, x1}, v, {1});
    const int sum = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {v}, sum);
    g.result_slot = sum;
    const int removed = elide_dead_element_stores(g, {}, DeadStoreMode::Full);
    expect("fully-overwritten OP_REP_VEC kept for surviving in-place stores",
           removed == 0 && count_opcode(g, OP_REP_VEC) == 1);
  }
  if (debug_switches_available()) {
    Graph g;
    const int p = g.add_slot(1, true);
    const int v = g.add_slot(2, false);
    g.add_op(OP_SET_INDEX_INPLACE, {v, p}, v, {0});
    g.add_op(OP_SET_INDEX_INPLACE, {v, p}, v, {0});
    const int sum = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {v}, sum);
    g.result_slot = sum;
    test_setenv("STANLI_NO_INPLACE", "1", 1);
    expect("STANLI_NO_INPLACE disables dead element store elision",
           elide_dead_element_stores(g, {}, DeadStoreMode::Full) == 0);
    test_unsetenv("STANLI_NO_INPLACE");
  }
}

// OverwriteOnly drops a store only when a later kept store overwrites the
// same elements with no read between them. Full also drops stores that
// nothing reads before the end of the graph.
static void test_overwrite_only_dead_element_stores() {
  // Store v[0], read v[0], store v[0]: the read keeps the first store.
  {
    Graph g;
    const int p0 = g.add_slot(1, true);
    const int p1 = g.add_slot(1, true);
    const int v = g.add_slot(2, false);
    g.add_op(OP_REP_VEC, {p1}, v);
    g.add_op(OP_SET_INDEX_INPLACE, {v, p0}, v, {0});
    const int x = g.add_slot(1, false);
    g.add_op(OP_INDEX, {v}, x, {0});
    g.add_op(OP_SET_INDEX_INPLACE, {v, p1}, v, {0});
    const int sum = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {v}, sum);
    reduce_into_result(g, {sum, x});
    const int removed =
        elide_dead_element_stores(g, {}, DeadStoreMode::OverwriteOnly);
    expect("overwrite-only: read between stores keeps both", removed == 0);
  }
  // Store v[0], store v[1], store v[0]: the first v[0] store is overwritten.
  {
    Graph g;
    const int p0 = g.add_slot(1, true);
    const int p1 = g.add_slot(1, true);
    const int p2 = g.add_slot(1, true);
    const int v = g.add_slot(2, false);
    g.add_op(OP_REP_VEC, {p1}, v);
    g.add_op(OP_SET_INDEX_INPLACE, {v, p0}, v, {0});
    g.add_op(OP_SET_INDEX_INPLACE, {v, p1}, v, {1});
    g.add_op(OP_SET_INDEX_INPLACE, {v, p2}, v, {0});
    const int sum = g.add_slot(1, false);
    g.add_op(OP_SUM_VEC, {v}, sum);
    g.result_slot = sum;
    const int removed =
        elide_dead_element_stores(g, {}, DeadStoreMode::OverwriteOnly);
    expect("overwrite-only: overwritten store dropped",
           removed == 1 && count_opcode(g, OP_SET_INDEX_INPLACE) == 2);
  }
  // A 100-lane loop fills v lane by lane and only some lanes are read
  // afterwards. Dropping the unread lanes would break the lane run.
  for (const DeadStoreMode mode :
       {DeadStoreMode::OverwriteOnly, DeadStoreMode::Full}) {
    const int n = 100;
    Graph g;
    Fills fills;
    const int a = g.add_slot(1, true);
    const int x = g.add_slot(n, false);
    std::vector<double> xs(n);
    for (int i = 0; i < n; ++i) xs[(size_t)i] = 0.01 * i;
    fills.emplace_back(x, xs);
    const int zero = g.add_slot(1, false);
    fills.emplace_back(zero, std::vector<double>{0.0});
    const int v = g.add_slot(n, false);
    g.add_op(OP_REP_VEC, {zero}, v);
    for (int i = 0; i < n; ++i) {
      const int xi = g.add_slot(1, false);
      g.add_op(OP_INDEX, {x}, xi, {i});
      const int s = g.add_slot(1, false);
      g.add_op(OP_ADD, {a, xi}, s);
      const int e = g.add_slot(1, false);
      g.add_op(OP_EXPV, {s}, e);
      g.add_op(OP_SET_INDEX_INPLACE, {v, e}, v, {i});
    }
    std::vector<int> terms;
    int unread = 0;
    for (int i = 0; i < n; ++i) {
      if (i % 4 == 3) {
        ++unread;
        continue;
      }
      const int t = g.add_slot(1, false);
      g.add_op(OP_INDEX, {v}, t, {i});
      terms.push_back(t);
    }
    reduce_into_result(g, terms);

    Graph ref = g;
    const std::vector<double> want = run_grad(std::move(ref), fills);
    const int removed = elide_dead_element_stores(g, {}, mode);
    if (mode == DeadStoreMode::OverwriteOnly) {
      expect("overwrite-only: unread lanes kept", removed == 0);
    } else {
      expect("full: unread lane stores dropped",
             count_opcode(g, OP_SET_INDEX_INPLACE) == n - unread);
    }
    const std::vector<double> got = run_grad_twice(std::move(g), fills);
    expect("unread lanes result size", got.size() == want.size());
    for (size_t i = 0; i < want.size() && i < got.size(); ++i)
      expect("unread lanes bitwise parity", got[i] == want[i]);
  }
}

int main() {
  test_identity_slices();
  test_elide_dead_element_stores();
  test_overwrite_only_dead_element_stores();
  test_chain_collapses();
  test_slice_chain(false);
  test_slice_chain(true);
  test_slice_rewrite_bails();
  test_output_reading_producer_keeps_copy();
  test_slice_rename_rebinds_existing_inplace_output();
  test_slice_invalidates_store_forwarding(false);
  test_slice_invalidates_store_forwarding(true);
  test_env_disable();
  test_native_lse_allows_destructive();
  test_store_to_load_forwarding();
  test_superseded_store_dropped();
  test_first_store_after_add_is_destructive();
  test_keeps_live_writes();
  test_bail_value_reading_consumer();
  test_bail_later_reader();
  test_bail_root();
  test_dead_slots_freed();
  test_full_extent_stores_elided();
  test_copying_full_store_elided();
  test_window_store_kept();
  test_shared_value_kept();
  test_root_destination_kept();
  test_elide_env_disable();
  if (failures) {
    std::printf("%d failures\n", failures);
    return 1;
  }
  std::printf("test_inplace OK\n");
  return 0;
}
