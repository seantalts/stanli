// The C++ JIT's lowering of ops on vectors of any length (see
// jit_veclift_emit.hpp): gathers, scatters, copies, casts, the tape's bit
// and trip stacks, and the adjoint modes over vectors. Each op runs as
// counted loops over vals or adj memory that do the interpreter's
// operations in its order, so the bits match. Where elements are
// independent (a copy, or c[n] += s[n] between arrays that do not
// overlap), the loop moves W elements per step; each lane does the scalar
// operation. An index out of range branches to the op's slow path, which
// runs the op through the interpreter to raise the same error.
#include "jit_veclift.hpp"
// A build without the JIT (jit_veclift.hpp: STANLI_CPPJIT_FRONTEND) compiles
// this file to nothing.
#ifdef STANLI_CPPJIT_FRONTEND
#include "jit_veclift_emit.hpp"
#include "stanlir_vm_vec.hpp"
#include "jit_veclift_pullbacks.hpp"

#include <stanli/adjoint_rules.hpp>
#include <stanli/kernel_types.hpp>

#include <climits>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace stanli {
namespace ir {
namespace cppjit {

using mj::Cond;
using mj::Type;
using mj::Value;
using Sig = mj::Sig;

// The bulk moves of stanlir_interp.cpp.
extern "C" void jit_bulk_copy(double* dst, const double* src,
                              int64_t n) noexcept;
extern "C" void jit_bulk_add_adj(double* __restrict dst,
                                 const double* __restrict src,
                                 int64_t n) noexcept;

// One element of h_adj_bin_of<Pow>: pow_rule into ca and cb (null when
// inactive), from 0.0 when overwriting. The C++ JIT calls it for the
// elements whose rule leaves the inline formula (a zero base, or a
// subnormal result or seed product).
void h_pow_pb1(double* ca, double* cb, double a, double b, double y, double t,
               int32_t law, int32_t ow) noexcept {
  if (ow) {
    double ra = 0.0, rb = 0.0;
    pow_rule((uint8_t)law, t, a, b, y, ra, rb);
    if (ca) *ca = ra;
    if (cb) *cb = rb;
    return;
  }
  double sink_a = 0.0, sink_b = 0.0;
  pow_rule((uint8_t)law, t, a, b, y, ca ? *ca : sink_a, cb ? *cb : sink_b);
}

namespace {
const Sig kSigFrameSlot{Type::I32, {Type::I64, Type::I64}, 0b11};
// Moves of at least this many elements between different arrays call the
// bulk moves, whose compiled loops beat a generated one.
constexpr int64_t kBulkMin = 16;
constexpr double kInf = std::numeric_limits<double>::infinity();
bool overlap(int64_t a0, int64_t alen, int64_t b0, int64_t blen) {
  return a0 < b0 + blen && b0 < a0 + alen;
}

// A compensated LogMix TernaryRule, as ColdCtx::exec_adj_accum runs it: per
// element, the three partials of log_mix_rule added to -0.0, each folded into
// its active cell (and its compensation cell, if any). log_mix_rule cannot
// throw.
void h_log_mix_fold(IrFrame* f, const AdjRuleSlot* r) noexcept {
  const double* const v = f->vals;
  const int64_t cell[3] = {r->ca, r->cb, r->cc},
                comp[3] = {r->ea, r->eb, r->ec};
  vmvec::log_mix_fold_loop(v + r->va, v + r->vb, v + r->vc, v + r->vseed,
                           f->adj, cell, comp, r->len, r->sa, r->sb, r->sc);
}
}  // namespace

struct VecGen {
  Emitter& e;
  mj::Builder& b() { return e.b(); }
  Value ci(int64_t x) { return e.ci(x); }

  Value vaddr(int64_t slot) { return b().add(e.V_, ci(slot * 8)); }
  Value aaddr(int64_t cell) { return b().add(e.A_, ci(cell * 8)); }
  // base + i * 8 (i an i64 element index).
  Value at(Value base, Value i) { return b().add(base, b().shl(i, ci(3))); }

  // Memory tags (see kAliasFrame): an access anywhere in v's slots, in its
  // first n slots, or in the first n elements of v's adjoint cell.
  mj::MemTag vt(ValueId v) { return e.vrun(e.voff(v), e.L(v)); }
  mj::MemTag vt(ValueId v, int64_t n) { return e.vrun(e.voff(v), n); }
  mj::MemTag ct(ValueId v, int64_t n) { return e.arun(e.coff(v), n); }

  // Memory holds every element of v (vals) from here on (a scalar that
  // only the environment holds is stored).
  void in_mem(ValueId v) { e.flush_range(e.voff(v), e.voff(v) + e.L(v)); }
  void wrote(ValueId y) { e.forget_value(y); }
  void wrote_adj() { e.last_adj_ = Emitter::LastAdj{}; }

  // body(k) for k = 0 .. n-1 (n - 1 .. 0 when reverse), with `carry`
  // values passed from trip to trip; returns them after the last trip.
  std::vector<Value> loop(
      Value n, std::vector<Value> carry,
      FunctionRef<void(Value k, std::vector<Value>& c)> body,
      bool reverse = false) {
    std::vector<Type> types{Type::I64};
    for (Value c : carry) types.push_back(b().type(c));
    const mj::Block head = e.block(types), bb = e.block(),
                    done = e.block(types);
    std::vector<Value> args{reverse ? b().sub(n, ci(1)) : ci(0)};
    args.insert(args.end(), carry.begin(), carry.end());
    b().br(head, args);
    b().set_block(head);
    const Value k = b().param(head, 0);
    std::vector<Value> cur;
    for (size_t q = 0; q < carry.size(); ++q)
      cur.push_back(b().param(head, (int)q + 1));
    std::vector<Value> out_args{k};
    out_args.insert(out_args.end(), cur.begin(), cur.end());
    const Value go =
        reverse ? b().cmp(Cond::Ge, k, ci(0)) : b().cmp(Cond::Lt, k, n);
    b().br_cond(go, bb, {}, done, out_args);
    b().set_block(bb);
    std::vector<Value> c = cur;
    body(k, c);
    std::vector<Value> back{reverse ? b().sub(k, ci(1)) : b().add(k, ci(1))};
    back.insert(back.end(), c.begin(), c.end());
    b().br(head, back);
    b().set_block(done);
    std::vector<Value> res;
    for (size_t q = 0; q < carry.size(); ++q)
      res.push_back(b().param(done, (int)q + 1));
    return res;
  }
  void loop(int64_t n, FunctionRef<void(Value k)> body, bool reverse = false) {
    if (n <= 0) return;
    loop(ci(n), {}, [&](Value k, std::vector<Value>&) { body(k); }, reverse);
  }

  // dst[k] = src[k] (copy) or dst[k] += src[k] for k < n, where dst and
  // src do not overlap (or are the same for a copy, which then does
  // nothing): W elements a step, then the rest one at a time. When dst and
  // src lie in different arrays (`distinct`), a long move calls the bulk
  // move instead; each element gets the same bits. dt and st: the tags of
  // the ranges that dst[0, n) and src[0, n) lie in.
  int w_shift() const { return e.W_ == 8 ? 3 : (e.W_ == 4 ? 2 : 1); }

  void add_or_copy(Value dst, mj::MemTag dt, Value src, mj::MemTag st,
                   int64_t n, bool copy, bool distinct = false) {
    if (distinct && n >= kBulkMin) {
      b().call(
          copy ? (const void*)&jit_bulk_copy : (const void*)&jit_bulk_add_adj,
          mj::sig_of(&jit_bulk_add_adj), {dst, src, ci(n)});
      return;
    }
    const int W = e.W_;
    const int64_t nv = n / W;
    if (nv >= 2) {
      loop(nv, [&](Value k) {
        const Value off = b().shl(k, ci(3 + w_shift()));
        const Value s = b().load(Type::F64V, b().add(src, off), 0, st);
        const Value d = b().add(dst, off);
        b().store(copy ? s : b().add(b().load(Type::F64V, d, 0, dt), s), d, 0,
                  dt);
      });
    } else if (nv == 1) {
      const Value s = b().load(Type::F64V, src, 0, st);
      b().store(copy ? s : b().add(b().load(Type::F64V, dst, 0, dt), s), dst, 0,
                dt);
    }
    for (int64_t k = nv * W; k < n; ++k) {
      const int32_t d = (int32_t)(k * 8);
      const Value s = b().load(Type::F64, src, d, st);
      b().store(copy ? s : b().add(b().load(Type::F64, dst, d, dt), s), dst, d,
                dt);
    }
  }
  // An element of v at k as type t (F64, or F64V for W elements from k).
  // A scalar v is the same at every k: r, which the caller got before the
  // loop (a value got inside it would not dominate the code after it).
  Value elem(ValueId v, Value r, Value k, Type t) {
    if (e.L(v) == 1) return t == Type::F64 ? r : b().splat(r);
    return b().load(t, at(vaddr(e.voff(v)), k), 0, vt(v));
  }
  Value scalar_of(ValueId v) { return e.L(v) == 1 ? e.get(v) : Value{}; }
  // body(k, t) over k < n: W elements a step as F64V, then the rest one
  // at a time as F64.
  void lanes(int64_t n, FunctionRef<void(Value k, Type t)> body) {
    const int W = e.W_;
    const int64_t nv = n / W;
    if (nv >= 1)
      loop(nv, [&](Value kv) { body(b().shl(kv, ci(w_shift())), Type::F64V); });
    for (int64_t k = nv * W; k < n; ++k) body(ci(k), Type::F64);
  }
  // cell[k * st] (+)= x(k) for k < n, in the order of the interpreter's
  // loop: with st = 0 every k adds into one cell, one after another, and
  // an overwrite leaves the last x there. neg: -x for an overwrite, cell -
  // x otherwise. ctag: the tag of cell[0, st ? n : 1).
  void acc_cells(Value cell, mj::MemTag ctag, int st, int64_t n, bool ow,
                 bool neg, FunctionRef<Value(Value k, Type t)> x) {
    if (st == 1) {
      lanes(n, [&](Value k, Type t) {
        const Value a = at(cell, k), v = x(k, t);
        Value r;
        if (ow)
          r = neg ? b().neg(v) : v;
        else
          r = neg ? b().sub(b().load(t, a, 0, ctag), v)
                  : b().add(b().load(t, a, 0, ctag), v);
        b().store(r, a, 0, ctag);
      });
      return;
    }
    if (ow) {
      const Value v = x(ci(n - 1), Type::F64);
      b().store(neg ? b().neg(v) : v, cell, 0, ctag);
      return;
    }
    const std::vector<Value> c =
        loop(ci(n), {b().load(Type::F64, cell, 0, ctag)},
             [&](Value k, std::vector<Value>& cur) {
               const Value v = x(k, Type::F64);
               cur[0] = neg ? b().sub(cur[0], v) : b().add(cur[0], v);
             });
    b().store(c[0], cell, 0, ctag);
  }

  // dst[k] = x (fill) or dst[k] += x for k < n (dt: the tag of dst[0, n)).
  void bcast(Value dst, mj::MemTag dt, Value x, int64_t n, bool fill) {
    const int W = e.W_;
    const int64_t nv = n / W;
    if (nv >= 1) {
      const Value xv = b().splat(x);
      loop(nv, [&](Value k) {
        const Value d = b().add(dst, b().shl(k, ci(3 + w_shift())));
        b().store(fill ? xv : b().add(b().load(Type::F64V, d, 0, dt), xv), d, 0,
                  dt);
      });
    }
    for (int64_t k = nv * W; k < n; ++k) {
      const int32_t d = (int32_t)(k * 8);
      b().store(fill ? x : b().add(b().load(Type::F64, dst, d, dt), x), dst, d,
                dt);
    }
  }

  // --- ops ------------------------------------------------------------------

  bool gather(const Op& op) {
    if (op.n_in != 2 || op.n_out != 1) return false;
    const ValueId x = e.in(op, 0), idx = e.in(op, 1), y = e.out(op);
    const int64_t size = e.L(x), len = e.L(y);
    if (size >= (1ll << 31) || len < 0) return false;
    const bool run = (op.law & kGatherRun) != 0;
    if (run) {
      if (e.L(idx) != 1) return false;
    } else {
      if (len == 0) return true;
      if (e.L(idx) < len) return false;
    }
    in_mem(x);
    in_mem(idx);
    if (run) {
      const Value s = e.checked_run_start(idx, size, len);
      if (len == 0) return true;
      if (len == 1) {
        e.put(y, 0, b().load_idx(Type::F64, vaddr(e.voff(x)), s, 3, vt(x)));
        return true;
      }
      e.flush_range(e.voff(y), e.voff(y) + len);
      const bool ov = overlap(e.voff(y), len, e.voff(x), size);
      if (ov) {
        e.call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
                    {vaddr(e.voff(y)), at(vaddr(e.voff(x)), s), ci(len)});
      } else {
        add_or_copy(vaddr(e.voff(y)), vt(y, len), at(vaddr(e.voff(x)), s),
                    vt(x), len, true);
      }
      wrote(y);
      return true;
    }
    if (len == 1) {
      const Value raw =
          e.L(idx) == 1 ? e.get(idx)
                        : b().load(Type::F64, e.V_, (int32_t)(e.voff(idx) * 8),
                                   e.key_tag(e.voff(idx)));
      const Value i = e.checked_index_val(raw, size);
      e.put(y, 0, b().load_idx(Type::F64, vaddr(e.voff(x)), i, 3, vt(x)));
      return true;
    }
    const bool ov = overlap(e.voff(y), len, e.voff(x), size) ||
                    overlap(e.voff(y), len, e.voff(idx), len);
    const mj::MemTag xt = ov ? mj::MemTag{} : vt(x);
    const mj::MemTag it = ov ? mj::MemTag{} : vt(idx, len);
    const mj::MemTag yt = ov ? mj::MemTag{} : vt(y, len);
    const Value xb = vaddr(e.voff(x)), ib = vaddr(e.voff(idx)),
                yb = vaddr(e.voff(y));
    e.flush_range(e.voff(y), e.voff(y) + len);
    e.forget_value(y);
    loop(len, [&](Value k) {
      const Value i =
          e.checked_index_val(b().load_idx(Type::F64, ib, k, 3, it), size);
      b().store_idx(b().load_idx(Type::F64, xb, i, 3, xt), yb, k, 3, yt);
    });
    wrote(y);
    return true;
  }

  // Insert of a run (with or without kInsertSaveOld, overlapping or not) or
  // with a vector index (h_insert_vec), matching ColdCtx::exec_insert.
  bool insert(const Op& op) {
    if (op.n_in < 3 || op.n_out != 1) return false;
    const ValueId x = e.in(op, 0), v = e.in(op, op.n_in - 1), y = e.out(op);
    const int64_t size = e.L(x), lv = e.L(v);
    if (size >= (1ll << 31) || e.L(y) != size) return false;
    if (op.law & kInsertRun) {
      const ValueId idx = e.in(op, 1);
      if (op.n_in != 3 || e.L(idx) != 1 || lv < 0) return false;
      const Value s = e.checked_run_start(idx, size, lv);
      in_mem(x);
      in_mem(v);
      e.flush_range(e.voff(y), e.voff(y) + size);
      if ((op.law & kInsertSaveOld) && lv > 0) {
        const Value t = e.tape_room(lv);
        const Value dst = b().add(e.getk(kKeyTapeBase), b().shl(t, ci(3)));
        e.call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
                    {dst, at(vaddr(e.voff(x)), s), ci(lv)});
        e.putk(kKeyTapeTop, b().add(t, ci(lv)));
      }
      if (e.voff(y) != e.voff(x) && size > 0) {
        if (overlap(e.voff(y), size, e.voff(x), size))
          e.call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
                      {vaddr(e.voff(y)), vaddr(e.voff(x)), ci(size)});
        else
          add_or_copy(vaddr(e.voff(y)), vt(y), vaddr(e.voff(x)), vt(x), size,
                      true);
      }
      if (lv == 1) {
        const Value rv = overlap(e.voff(y), size, e.voff(v), 1)
                             ? b().load(Type::F64, vaddr(e.voff(v)), 0)
                             : e.get(v);
        b().store_idx(
            rv, vaddr(e.voff(y)), s, 3,
            overlap(e.voff(y), size, e.voff(v), 1) ? mj::MemTag{} : vt(y));
      } else if (lv > 1) {
        if (overlap(e.voff(y), size, e.voff(v), lv))
          e.call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
                      {at(vaddr(e.voff(y)), s), vaddr(e.voff(v)), ci(lv)});
        else
          add_or_copy(at(vaddr(e.voff(y)), s), vt(y), vaddr(e.voff(v)), vt(v),
                      lv, true);
      }
      wrote(y);
      return true;
    }
    const int n_idx = op.n_in - 2;
    if (n_idx == 1 && e.m_.type(e.in(op, 1)).rank >= 1) {
      const ValueId idx = e.in(op, 1);
      auto slot = std::make_unique<InsertVecSlot>();
      slot->y_off = e.voff(y);
      slot->x_off = e.voff(x);
      slot->size = size;
      slot->idx_off = e.voff(idx);
      slot->n_idx = e.L(idx);
      slot->v_off = e.voff(v);
      slot->lv = lv;
      slot->save_old = (op.law & kInsertSaveOld) ? 1 : 0;
      const Value rc =
          e.call_helper((const void*)&h_insert_vec, mj::sig_of(&h_insert_vec),
                        {e.F_, e.ptr(slot.get())});
      e.code_.insert_vecs.push_back(std::move(slot));
      e.check_rc(rc);
      if (op.law & kInsertSaveOld) e.tape_credit_.f64 = 0;
      wrote(y);
      return true;
    }
    return false;
  }

  bool scatter_add(const Op& op) {
    if (op.n_in != 3 || op.n_out != 1) return false;
    const ValueId base = e.in(op, 0), idx = e.in(op, 1), v = e.in(op, 2),
                  y = e.out(op);
    const int64_t size = e.L(y), n_idx = e.L(idx), lv = e.L(v);
    if (size >= (1ll << 31) || e.L(base) != size) return false;
    in_mem(base);
    in_mem(idx);
    in_mem(v);
    e.flush_range(e.voff(y), e.voff(y) + size);
    if (e.voff(y) != e.voff(base) && size > 0) {
      if (overlap(e.voff(y), size, e.voff(base), size))
        e.call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
                    {vaddr(e.voff(y)), vaddr(e.voff(base)), ci(size)});
      else
        add_or_copy(vaddr(e.voff(y)), vt(y), vaddr(e.voff(base)), vt(base),
                    size, true);
    }
    wrote(y);
    if (n_idx <= 0) return true;
    const bool ov = overlap(e.voff(y), size, e.voff(idx), n_idx) ||
                    overlap(e.voff(y), size, e.voff(v), lv);
    const mj::MemTag yt = ov ? mj::MemTag{} : vt(y);
    const mj::MemTag it = ov ? mj::MemTag{} : vt(idx);
    const mj::MemTag vtg = ov ? mj::MemTag{} : vt(v);
    const Value yb = vaddr(e.voff(y)), ib = vaddr(e.voff(idx)),
                vb = vaddr(e.voff(v));
    loop(
        n_idx,
        [&](Value k) {
          const Value i =
              e.checked_index_val(b().load_idx(Type::F64, ib, k, 3, it), size);
          const Value x = lv == 1 ? b().load(Type::F64, vb, 0, vtg)
                                  : b().load_idx(Type::F64, vb, k, 3, vtg);
          const Value p = at(yb, i);
          b().store(b().add(b().load(Type::F64, p, 0, yt), x), p, 0, yt);
        },
        (op.law & kDescending) != 0);
    return true;
  }

  bool concat(const Op& op) {
    if (op.n_out != 1) return false;
    const ValueId y = e.out(op);
    if (e.L(y) == 0) return true;
    int64_t total = 0;
    bool any_ov = false;
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId x = e.in(op, k);
      any_ov |= overlap(e.voff(y), e.L(y), e.voff(x), e.L(x));
      total += e.L(x);
    }
    if (total > e.L(y)) return false;
    if (any_ov) {
      for (int k = 0; k < op.n_in; ++k) in_mem(e.in(op, k));
      e.flush_range(e.voff(y), e.voff(y) + e.L(y));
      e.forget_value(y);
      int64_t at_ = 0;
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId x = e.in(op, k);
        if (e.L(x) > 0)
          e.call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
                      {vaddr(e.voff(y) + at_), vaddr(e.voff(x)), ci(e.L(x))});
        at_ += e.L(x);
      }
      return true;
    }
    int64_t at_ = 0;
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId x = e.in(op, k);
      for (int64_t q = 0; q < e.L(x) && e.L(x) <= 4; ++q)
        e.put(y, at_ + q, e.get(x, q));
      if (e.L(x) > 4) {
        in_mem(x);
        e.flush_range(e.voff(y) + at_, e.voff(y) + at_ + e.L(x));
        e.forget_range(e.voff(y) + at_, e.voff(y) + at_ + e.L(x));
        add_or_copy(vaddr(e.voff(y) + at_), e.vrun(e.voff(y) + at_, e.L(x)),
                    vaddr(e.voff(x)), vt(x), e.L(x), true);
      }
      at_ += e.L(x);
    }
    return true;
  }

  bool copy_like(const Op& op) {  // Reshape and Broadcast
    const ValueId x = e.in(op, 0), y = e.out(op);
    const int64_t n = e.L(y);
    if (n == 0) return true;
    if (op.kind == OpKind::Broadcast) {
      const Value s = e.get(x);
      if (n <= 4) {
        for (int64_t k = 0; k < n; ++k) e.put(y, k, s);
        return true;
      }
      e.forget_value(y);
      bcast(vaddr(e.voff(y)), vt(y, n), s, n, true);
      return true;
    }
    if (e.L(x) != n) {
      e.emit_throw_logic("StanLIR: copy size mismatch");
      return true;
    }
    if (e.voff(x) == e.voff(y)) return true;
    if (overlap(e.voff(y), n, e.voff(x), n)) {
      in_mem(x);
      e.forget_value(y);
      e.call_pure((const void*)&h_copy, mj::sig_of(&h_copy),
                  {vaddr(e.voff(y)), vaddr(e.voff(x)), ci(n)});
      return true;
    }
    if (n <= 4) {
      for (int64_t k = 0; k < n; ++k) e.put(y, k, e.get(x, k));
      return true;
    }
    in_mem(x);
    e.forget_value(y);
    add_or_copy(vaddr(e.voff(y)), vt(y, n), vaddr(e.voff(x)), vt(x, n), n,
                true);
    return true;
  }

  // A vector constant: the interpreter's ConstV copies it from the pool.
  bool constant(const Op& op) {
    if (op.n_out != 1) return false;
    const ValueId y = e.out(op);
    const int64_t n = e.L(y);
    if (n == 0) return true;
    if (n < 2 || (uint64_t)op.aux + (uint64_t)n > e.m_.pool.size())
      return false;
    if (n <= 4) {
      for (int64_t k = 0; k < n; ++k)
        e.put(y, k, e.cf(e.m_.pool[op.aux + (size_t)k]));
      return true;
    }
    e.forget_value(y);
    // The pool is not in a class (kAliasFrame).
    add_or_copy(vaddr(e.voff(y)), vt(y, n), e.ptr(e.m_.pool.data() + op.aux),
                mj::MemTag{}, n, true, true);
    return true;
  }

  // ToI32 checks the range and truncates; ToI1 gives x != 0; ToF64 copies.
  bool cast(const Op& op) {
    const ValueId x = e.in(op, 0), y = e.out(op);
    const int64_t len = e.L(y);
    if (len == 0) return true;
    if (e.L(x) < len || len < 1) return false;
    const CastOp c = (CastOp)op.sub;
    if (c != CastOp::ToF64 && c != CastOp::ToI32 && c != CastOp::ToI1)
      return false;
    const auto check_i32 = [&](Value v) {
      const Value ok = b().band(b().cmp(Cond::Ge, v, e.cf((double)INT_MIN)),
                                b().cmp(Cond::Le, v, e.cf((double)INT_MAX)));
      const mj::Block cold = e.branch_cold(b().cmp(Cond::Eq, ok, e.ci32(0)));
      const mj::Block cont = b().current();
      b().set_block(cold);
      e.store_cold_lp();
      b().call((const void*)&h_throw_cast_i32, mj::sig_of(&h_throw_cast_i32),
               {e.F_});
      e.fail_now();
      b().set_block(cont);
    };
    if (c == CastOp::ToI32 && len == 1) {
      Value iv;
      if (e.get_exact_int(x, 0, &iv)) {
        e.put(y, 0, e.get(x), iv, true);
        return true;
      }
      const Value v = e.get(x);
      check_i32(v);
      e.put(y, 0, b().trunc(v), b().f64_to_i32(v), true);
      return true;
    }
    if (len == 1) return false;  // the scalar lowering takes the others
    const bool ov =
        e.voff(x) != e.voff(y) && overlap(e.voff(y), len, e.voff(x), len);
    const mj::MemTag xt = ov ? mj::MemTag{} : vt(x, len);
    const mj::MemTag yt = ov ? mj::MemTag{} : vt(y, len);
    in_mem(x);
    e.flush_range(e.voff(y), e.voff(y) + len);
    e.forget_value(y);
    const Value xb = vaddr(e.voff(x)), yb = vaddr(e.voff(y));
    loop(len, [&](Value k) {
      const Value v = b().load_idx(Type::F64, xb, k, 3, xt);
      Value r = v;
      if (c == CastOp::ToI32) {
        check_i32(v);
        r = b().trunc(v);
      } else if (c == CastOp::ToI1) {
        r = b().i32_to_f64(b().cmp(Cond::Ne, v, e.cf(0.0)));
      }
      b().store_idx(r, yb, k, 3, yt);
    });
    wrote(y);
    return true;
  }

  bool adj_read(const Op& op) {
    const ValueId v = e.in(op, 0), y = e.out(op);
    if (!e.has_cell(v)) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    if (op.n_in == 1) {
      if (e.L(y) == 0) return true;
      if (e.L(v) < e.L(y)) return false;
      e.forget_value(y);
      add_or_copy(vaddr(e.voff(y)), vt(y), aaddr(e.coff(v)), ct(v, e.L(y)),
                  e.L(y), true, true);
      return true;
    }
    if (op.n_in < 2 || e.L(y) != 1) return false;
    const int64_t size = e.L(v);
    if (size >= (1ll << 31)) return false;
    const Value i = e.emit_flat_index(op, 1, op.n_in - 1, e.m_.type(v));
    e.put(y, 0, b().load_idx(Type::F64, aaddr(e.coff(v)), i, 3, ct(v, size)));
    return true;
  }

  // Long Whole, Assign, Slice and Lp: the interpreter's AdjWholeV,
  // AdjWholeSum, AdjWholeBcast and AdjLpV loops.
  bool adj_whole(const Op& op) {
    const AdjMode mode = (AdjMode)op.sub;
    const ValueId d = e.in(op, 0);
    if (!e.has_cell(d)) return false;
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    const int64_t ld = e.L(d);
    const Value cb = aaddr(e.coff(d));
    if (mode == AdjMode::Lp) {
      bcast(cb, ct(d, ld),
            b().load(Type::F64, e.F_, fo::lp_adj, Emitter::kFramePtrTag), ld,
            ow);
      wrote_adj();
      return true;
    }
    const ValueId s = e.in(op, 1);
    const ValueId alias_src = e.adj_read_alias(s);
    const int64_t ls = e.L(s);
    if (mode == AdjMode::Slice || mode == AdjMode::Assign || ld == ls) {
      const bool slice = mode == AdjMode::Slice;
      const int64_t off = slice ? (int64_t)op.aux : 0;
      if (slice ? ls < off + ld : ls < ld) return false;
      const bool ow_eff = ow || mode == AdjMode::Assign;
      if (alias_src.valid()) {
        const int64_t aoff = e.coff(alias_src) + off;
        add_or_copy(cb, ct(d, ld), aaddr(aoff),
                    off ? e.arun(aoff, ld) : ct(alias_src, ld), ld, ow_eff,
                    true);
      } else {
        in_mem(s);
        const int64_t voff = e.voff(s) + off;
        add_or_copy(cb, ct(d, ld), vaddr(voff),
                    off ? e.vrun(voff, ld) : vt(s, ld), ld, ow_eff, true);
      }
    } else if (ld == 1) {  // AdjWholeSum
      in_mem(s);
      const Value sb = vaddr(e.voff(s));
      const Value a0 = ow ? e.cf(0.0) : b().load(Type::F64, cb, 0, ct(d, 1));
      const Value r = loop(ci(ls), {a0}, [&](Value k, std::vector<Value>& c) {
        c[0] = b().add(c[0], b().load_idx(Type::F64, sb, k, 3, vt(s)));
      })[0];
      b().store(r, cb, 0, ct(d, 1));
    } else if (ls == 1) {  // AdjWholeBcast
      bcast(cb, ct(d, ld), e.get(s), ld, ow);
    } else {
      return false;
    }
    wrote_adj();
    return true;
  }

  // The interpreter's Scatter (ColdCtx::exec_adj_accum): uncompensated (one
  // add per element) or compensated (fold_add per term).
  bool adj_scatter(const Op& op, bool comp) {
    if (op.n_in != 3) return false;
    const ValueId d = e.in(op, 0), s = e.in(op, 1), idx = e.in(op, 2);
    if (!e.has_cell(d)) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    const int64_t size = e.L(d), ls = e.L(s), n_idx = e.L(idx);
    if (size >= (1ll << 31)) return false;
    const bool run = (op.law & kGatherRun) != 0;
    if (run && n_idx != 1) return false;
    if (!run && ls != 1 && ls < n_idx) return false;
    const int64_t eoff = comp ? e.comp_off(d) : -1;
    const Value eb = eoff >= 0 ? b().add(e.A_, ci(eoff)) : Value{};
    const mj::MemTag etag = eoff >= 0 ? e.arun(eoff / 8, size) : mj::MemTag{};
    const mj::MemTag dtag = ct(d, size);
    in_mem(s);
    in_mem(idx);
    const Value cb = aaddr(e.coff(d));
    const auto acc_at = [&](Value i, Value x) {
      if (comp) {
        fold_at(cb, dtag, eb, etag, i, x);
      } else {
        const Value p = at(cb, i);
        b().store(b().add(b().load(Type::F64, p, 0, dtag), x), p, 0, dtag);
      }
    };
    if (run) {
      const Value st = e.checked_run_start(idx, size, ls);
      if (ls == 1) {
        acc_at(st, e.get(s));
      } else if (ls > 1) {
        const Value sb = vaddr(e.voff(s));
        if (!comp)
          add_or_copy(at(cb, st), dtag, sb, vt(s), ls, false, true);
        else
          loop(ls, [&](Value k) {
            acc_at(b().add(st, k), b().load_idx(Type::F64, sb, k, 3, vt(s)));
          });
      }
      wrote_adj();
      return true;
    }
    if (n_idx <= 0) return true;
    const Value sb = vaddr(e.voff(s));
    const Value s0 = ls == 1 ? e.get(s) : Value{};
    if (!comp && n_idx == 1) {
      const Value i = e.checked_index_val(e.get(idx), size);
      acc_at(i, ls == 1 ? s0 : e.get(s));
      wrote_adj();
      return true;
    }
    const Value ib = vaddr(e.voff(idx));
    loop(
        n_idx,
        [&](Value k) {
          const Value i = e.checked_index_val(
              b().load_idx(Type::F64, ib, k, 3, vt(idx)), size);
          const Value x =
              ls == 1 ? s0 : b().load_idx(Type::F64, sb, k, 3, vt(s));
          acc_at(i, x);
        },
        (op.law & kDescending) != 0);
    wrote_adj();
    return true;
  }

  // The interpreter's GatherFrom (ColdCtx::exec_adj_accum): uncompensated or
  // compensated.
  bool adj_gather_from(const Op& op, bool comp) {
    if (op.n_in != 3) return false;
    const ValueId dst = e.in(op, 0), src = e.in(op, 1), idx = e.in(op, 2);
    if (!e.has_cell(dst)) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    const int64_t size = e.L(src), ld = e.L(dst), n_idx = e.L(idx);
    if (size >= (1ll << 31)) return false;
    if (n_idx <= 0) return true;
    in_mem(src);
    in_mem(idx);
    const Value cb = aaddr(e.coff(dst)), sb = vaddr(e.voff(src)),
                ib = vaddr(e.voff(idx));
    const int64_t eoff = comp ? e.comp_off(dst) : -1;
    const Value eb = eoff >= 0 ? b().add(e.A_, ci(eoff)) : Value{};
    const mj::MemTag dtag = ct(dst, ld);
    const mj::MemTag etag = eoff >= 0 ? e.arun(eoff / 8, ld) : mj::MemTag{};
    loop(n_idx, [&](Value n) {
      const Value i =
          e.checked_index_val(b().load_idx(Type::F64, ib, n, 3, vt(idx)), size);
      const Value x = b().load_idx(Type::F64, sb, i, 3, vt(src));
      const Value di = ld == 1 ? ci(0) : n;
      if (comp) {
        fold_at(cb, dtag, eb, etag, di, x);
      } else {
        const Value p = at(cb, di);
        b().store(b().add(b().load(Type::F64, p, 0, dtag), x), p, 0, dtag);
      }
    });
    wrote_adj();
    return true;
  }

  bool adj_select_route(const Op& op, bool comp) {
    const ValueId d = e.in(op, 0), c = e.in(op, 1), seed = e.in(op, 2);
    const int64_t lc = e.L(c), ld = e.L(d), len = e.L(seed);
    if (len == 0) return true;
    if ((lc != 1 && lc < len) || (ld != 1 && ld < len) || len < 1) return false;
    const bool want = op.aux != 0;
    in_mem(c);
    in_mem(seed);
    const Value ccb = vaddr(e.voff(c)), sb = vaddr(e.voff(seed));
    const Value c0 = lc == 1 ? e.get(c) : Value{};
    const auto take = [&](Value cv) {
      return b().cmp(want ? Cond::Ne : Cond::Eq, cv, e.cf(0.0));
    };
    const auto load_c = [&](Value k) {
      return lc == 1 ? c0 : b().load_idx(Type::F64, ccb, k, 3, vt(c, len));
    };
    const auto load_s = [&](Value k) {
      return b().load_idx(Type::F64, sb, k, 3, vt(seed, len));
    };
    if (!e.has_cell(d)) {
      // Missing cell is an error only if some lane routes to it.
      loop(len, [&](Value k) {
        const mj::Block cold = e.branch_cold(take(load_c(k)));
        const mj::Block cont = b().current();
        b().set_block(cold);
        e.store_cold_lp();
        b().call((const void*)&h_throw_logic, mj::sig_of(&h_throw_logic),
                 {e.F_, e.ptr("StanLIR: adjoint of a value without a cell")});
        e.fail_now();
        b().set_block(cont);
      });
      return true;
    }
    const Value cb = aaddr(e.coff(d));
    const int64_t eoff = comp ? e.comp_off(d) : -1;
    const Value eb = eoff >= 0 ? b().add(e.A_, ci(eoff)) : Value{};
    const int64_t dn = ld == 1 ? 1 : len;
    const mj::MemTag dt = ct(d, dn);
    const mj::MemTag et = eoff >= 0 ? e.arun(eoff / 8, dn) : mj::MemTag{};
    if (comp) {
      if (ld == 1) {
        std::vector<Value> init{b().load(Type::F64, cb, 0, dt)};
        if (eb.valid()) init.push_back(b().load(Type::F64, eb, 0, et));
        const std::vector<Value> r =
            loop(ci(len), init, [&](Value k, std::vector<Value>& cc) {
              const Value tk = take(load_c(k)), x = load_s(k);
              if (eb.valid()) {
                Value nc = cc[0], ne = cc[1];
                e.fold_add(nc, ne, x);
                cc[0] = b().select(tk, nc, cc[0]);
                cc[1] = b().select(tk, ne, cc[1]);
              } else {
                cc[0] = b().select(tk, b().add(cc[0], x), cc[0]);
              }
            });
        b().store(r[0], cb, 0, dt);
        if (eb.valid()) b().store(r[1], eb, 0, et);
        wrote_adj();
        return true;
      }
      loop(len, [&](Value k) {
        const mj::Block do_f = e.block(), skip_f = e.block();
        b().br_cond(take(load_c(k)), do_f, {}, skip_f, {});
        b().set_block(do_f);
        fold_at(cb, dt, eb, et, k, load_s(k));
        b().br(skip_f);
        b().set_block(skip_f);
      });
      wrote_adj();
      return true;
    }
    if (len == 1) {
      const Value cv = lc == 1 ? c0 : b().load(Type::F64, ccb, 0, vt(c, 1));
      const Value old = b().load(Type::F64, cb, 0, dt);
      b().store(b().select(take(cv), b().add(old, e.get(seed)), old), cb, 0,
                dt);
      wrote_adj();
      return true;
    }
    if (ld == 1) {
      const Value a0 = b().load(Type::F64, cb, 0, dt);
      const std::vector<Value> r =
          loop(ci(len), {a0}, [&](Value k, std::vector<Value>& cc) {
            cc[0] =
                b().select(take(load_c(k)), b().add(cc[0], load_s(k)), cc[0]);
          });
      b().store(r[0], cb, 0, dt);
      wrote_adj();
      return true;
    }
    loop(len, [&](Value k) {
      const Value p = at(cb, k);
      const Value old = b().load(Type::F64, p, 0, dt);
      b().store(b().select(take(load_c(k)), b().add(old, load_s(k)), old), p, 0,
                dt);
    });
    wrote_adj();
    return true;
  }

  void call_rule(std::unique_ptr<AdjRuleSlot> r, const void* fn, bool checked) {
    const Value rc = e.call_helper(
        fn,
        checked ? kSigFrameSlot : Sig{Type::Void, {Type::I64, Type::I64}, 0b11},
        {e.F_, e.ptr(r.get())});
    e.code_.adj_rules.push_back(std::move(r));
    if (checked) e.check_rc(rc);
  }
  void fill_fold_cell(ValueId d, int64_t& c, int64_t& ce) {
    c = e.coff(d);
    const int64_t eb = e.comp_off(d);  // bytes, or -1
    ce = eb < 0 ? -1 : eb / 8;
  }
  void fill_log_mix_rule(AdjRuleSlot& r, const Op& op, int first_in) {
    const auto st = [&](int k) { return (uint8_t)(e.L(e.in(op, k)) != 1); };
    r.va = e.voff(e.in(op, first_in));
    r.vb = e.voff(e.in(op, first_in + 1));
    r.vc = e.voff(e.in(op, first_in + 2));
    r.sa = st(first_in);
    r.sb = st(first_in + 1);
    r.sc = st(first_in + 2);
  }
  bool check_elem_operands(ValueId y, int64_t n,
                           std::initializer_list<ValueId> ops,
                           bool* partial_ov = nullptr) {
    for (ValueId v : ops) {
      if (e.L(v) != 1 && e.L(v) != n) return false;
      if (overlap(e.voff(y), n, e.voff(v), e.L(v)) &&
          !(e.voff(v) == e.voff(y) && e.L(v) == n)) {
        if (!partial_ov) return false;
        *partial_ov = true;
      }
    }
    return true;
  }
  Value load_maybe_strided(Value base, bool strided, Value k) {
    return strided ? b().load_idx(Type::F64, base, k, 3)
                   : b().load(Type::F64, base, 0);
  }
  static std::unique_ptr<AdjRuleSlot> blank_rule() {
    auto r = std::make_unique<AdjRuleSlot>();
    *r = AdjRuleSlot{};
    r->ca = r->cb = r->cc = r->ea = r->eb = r->ec = -1;
    r->vc = 0;
    return r;
  }

  // The interpreter's AdjUnaryV (vm_adj_unary_v), for len != 1.
  bool adj_unary_rule(const Op& op) {
    const ValueId d = e.in(op, 0), x = e.in(op, 1), y = e.in(op, 2),
                  s = e.in(op, 3);
    if (!e.has_cell(d) || e.L(s) == 1) return false;
    const UnaryOp u = (UnaryOp)(op.aux & 0xFFFFu);
    const int64_t n = e.L(s);
    const bool inline_pb = has_inline_unary_pullback(u) && u != UnaryOp::Erfc;
    if (u == UnaryOp::InvLogit && e.L(x) == n && e.L(y) == n) {
      const bool ow = (op.flags & kAdjOverwrite) != 0;
      in_mem(x);
      in_mem(y);
      in_mem(s);
      const Value cb = aaddr(e.coff(d));
      loop(n, [&](Value k) {
        const Value a = at(cb, k);
        const Value base = ow ? e.cf(0.0) : b().load(Type::F64, a, 0, ct(d, n));
        const Value sk = elem(s, Value{}, k, Type::F64);
        const Value r = e.unary_pullback_into(
            u, sk, [&] { return base; },
            [&] { return elem(x, Value{}, k, Type::F64); },
            [&] { return elem(y, Value{}, k, Type::F64); });
        b().store(r, a, 0, ct(d, n));
      });
      wrote_adj();
      return true;
    }
    if (inline_pb && e.L(x) == n && e.L(y) == n) {
      // Inline the ops supported by emit_unary_pullback_into without a scalar
      // exp callback; an overwritten cell starts from 0.0.
      const bool ow = (op.flags & kAdjOverwrite) != 0;
      in_mem(x);
      in_mem(y);
      in_mem(s);
      const Value cb = aaddr(e.coff(d));
      lanes(n, [&](Value k, Type t) {
        const Value sk = elem(s, Value{}, k, t);
        const Value a = at(cb, k);
        const Value base =
            ow ? (t == Type::F64 ? e.cf(0.0) : b().splat(e.cf(0.0)))
               : b().load(t, a, 0, ct(d, n));
        const Value r = emit_unary_pullback_into(
            b(), t,
            [&](double c) {
              return t == Type::F64 ? e.cf(c) : b().splat(e.cf(c));
            },
            u, sk, [&] { return base; }, [&] { return elem(x, Value{}, k, t); },
            [&] { return elem(y, Value{}, k, t); }, nullptr);
        b().store(r, a, 0, ct(d, n));
      });
      wrote_adj();
      return true;
    }
    auto r = blank_rule();
    r->ca = e.coff(d);
    r->va = e.voff(x);
    r->vy = e.voff(y);
    r->vseed = e.voff(s);
    r->len = e.L(s);
    r->op_aux = op.aux;
    r->ow = (op.flags & kAdjOverwrite) ? 1 : 0;
    call_rule(std::move(r), adj_unary_v_fn(op.aux), true);
    return true;
  }

  // The interpreter's AdjBinGen (vm_adj_bin_gen): every BinaryRule but a
  // scalar Add, Sub or Mul.
  bool adj_binary_rule(const Op& op) {
    const ValueId da = e.in(op, 0), db = e.in(op, 1), va = e.in(op, 2),
                  vb = e.in(op, 3), y = e.in(op, 4), s = e.in(op, 5);
    const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
    if ((act_a && !e.has_cell(da)) || (act_b && !e.has_cell(db))) return false;
    const BinaryOp bo = (BinaryOp)(op.aux & 0xFFFFu);
    const bool simple =
        bo == BinaryOp::Add || bo == BinaryOp::Sub || bo == BinaryOp::Mul;
    if (e.L(s) == 1 && simple) return false;
    const int64_t n = e.L(s);
    const int sa = e.L(va) == 1 ? 0 : 1, sb = e.L(vb) == 1 ? 0 : 1;
    // Cells that do not overlap: then the a side and the b side may run as
    // two loops rather than interleaved.
    const bool apart = !(act_a && act_b) ||
                       !overlap(e.coff(da), sa ? n : 1, e.coff(db), sb ? n : 1);
    if (simple && apart && (sa == 0 || e.L(va) == n) &&
        (sb == 0 || e.L(vb) == n)) {
      const bool ow = (op.flags & kAdjOverwrite) != 0;
      const bool need_a = bo != BinaryOp::Mul || act_b;
      const bool need_b = bo != BinaryOp::Mul || act_a;
      in_mem(s);
      if (need_a) in_mem(va);
      if (need_b) in_mem(vb);
      const Value ra = need_a ? scalar_of(va) : Value{};
      const Value rb = need_b ? scalar_of(vb) : Value{};
      const auto term = [&](ValueId other, Value r) {
        return [&, other, r](Value k, Type t) {
          const Value sk = elem(s, Value{}, k, t);
          if (bo != BinaryOp::Mul) return sk;
          return b().mul(sk, elem(other, r, k, t));
        };
      };
      if (act_a)
        acc_cells(aaddr(e.coff(da)), ct(da, sa ? n : 1), sa, n, ow, false,
                  term(vb, rb));
      if (act_b)
        acc_cells(aaddr(e.coff(db)), ct(db, sb ? n : 1), sb, n, ow,
                  bo == BinaryOp::Sub, term(va, ra));
      wrote_adj();
      return true;
    }
    if (bo == BinaryOp::Div && adj_div(op, n, sa, sb)) return true;
    if (bo == BinaryOp::Pow && adj_pow(op, n, sa, sb)) return true;
    if ((bo == BinaryOp::Fmax || bo == BinaryOp::Fmin) &&
        adj_extremum(op, bo == BinaryOp::Fmax, n, sa, sb))
      return true;
    auto r = blank_rule();
    if (act_a) r->ca = e.coff(da);
    if (act_b) r->cb = e.coff(db);
    r->va = e.voff(va);
    r->vb = e.voff(vb);
    r->vy = e.voff(y);
    r->vseed = e.voff(s);
    r->len = e.L(s);
    r->op_aux = (uint32_t)bo;
    r->law = op.law;
    r->sa = e.L(va) == 1 ? 0 : 1;
    r->sb = e.L(vb) == 1 ? 0 : 1;
    r->ow = (op.flags & kAdjOverwrite) ? 1 : 0;
    call_rule(std::move(r), adj_bin_v_fn((uint32_t)bo), true);
    return true;
  }

  // h_adj_bin_of<Div> inline via emit_div_partials: SIMD lanes when every
  // active cell steps with the elements, else scalar loop in left-to-right
  // order to match vmvec::adj_bin_v<Div>.
  bool adj_div(const Op& op, int64_t n, int sa, int sb) {
    const ValueId da = e.in(op, 0), db = e.in(op, 1), va = e.in(op, 2),
                  vb = e.in(op, 3), y = e.in(op, 4), s = e.in(op, 5);
    const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    const bool safe = op.law == kDivSafeGrouping;
    if ((sa && e.L(va) != n) || (sb && e.L(vb) != n) || (safe && e.L(y) != n) ||
        (!act_a && !act_b))
      return false;
    if (act_a && act_b &&
        overlap(e.coff(da), sa ? n : 1, e.coff(db), sb ? n : 1))
      return false;
    if (ow && ((act_a && !sa) || (act_b && !sb))) return false;
    in_mem(va);
    in_mem(vb);
    if (safe) in_mem(y);
    in_mem(s);
    const Value ra = scalar_of(va), rb = scalar_of(vb);
    const Value ya = safe ? vaddr(e.voff(y)) : Value{}, sv = vaddr(e.voff(s));
    const Value ca = act_a ? aaddr(e.coff(da)) : Value{},
                cb = act_b ? aaddr(e.coff(db)) : Value{};
    const mj::MemTag ta = act_a ? ct(da, sa ? n : 1) : mj::MemTag{},
                     tb = act_b ? ct(db, sb ? n : 1) : mj::MemTag{};
    const auto emit_step = [&](Value k, Type ty) {
      const auto cnst = [&](double c) {
        return ty == Type::F64V ? b().splat(e.cf(c)) : e.cf(c);
      };
      const Value zero = cnst(0.0);
      const Value t = b().load(ty, at(sv, k), 0, vt(s));
      const Value z = elem(vb, rb, k, ty);
      Value pa, pb;
      emit_div_partials(
          b(), ty, cnst, t, [&] { return elem(va, ra, k, ty); }, z,
          [&] { return b().load(ty, at(ya, k), 0, vt(y)); }, op.law,
          act_a ? &pa : nullptr, act_b ? &pb : nullptr);
      const auto store_at = [&](Value base, int st, mj::MemTag tag, Value dx) {
        const Value q = st ? at(base, k) : base;
        const Value v =
            ow ? b().add(zero, dx) : b().add(b().load(ty, q, 0, tag), dx);
        b().store(v, q, 0, tag);
      };
      if (act_a) store_at(ca, sa, ta, pa);
      if (act_b) store_at(cb, sb, tb, pb);
    };
    if ((!act_a || sa) && (!act_b || sb))
      lanes(n, emit_step);
    else
      loop(n, [&](Value k) { emit_step(k, Type::F64); });
    wrote_adj();
    return true;
  }

  // h_adj_bin_of<Pow> inline (pow_rule per element, in descending order when a
  // scalar side is active so scalar adjoints match a loop's reverse order):
  // with m = t y, a += m b / a and b += m log(a), each into its active cell, or
  // into 0.0 when overwriting. An element with a zero base, or whose rule
  // takes pow_rule's subnormal branch, calls h_pow_pb1 in a cold block.
  // The cells of a and b must not overlap, and an overwritten cell must
  // step with the elements.
  bool adj_pow(const Op& op, int64_t n, int sa, int sb) {
    const ValueId da = e.in(op, 0), db = e.in(op, 1), va = e.in(op, 2),
                  vb = e.in(op, 3), y = e.in(op, 4), s = e.in(op, 5);
    const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    if ((sa && e.L(va) != n) || (sb && e.L(vb) != n) || e.L(y) != n ||
        (!act_a && !act_b))
      return false;
    if (act_a && act_b &&
        overlap(e.coff(da), sa ? n : 1, e.coff(db), sb ? n : 1))
      return false;
    if (ow && ((act_a && !sa) || (act_b && !sb))) return false;
    in_mem(va);
    in_mem(vb);
    in_mem(y);
    in_mem(s);
    const Value ra = scalar_of(va), rb = scalar_of(vb);
    const Value ya = vaddr(e.voff(y)), sv = vaddr(e.voff(s));
    const Value ca = act_a ? aaddr(e.coff(da)) : Value{},
                cb = act_b ? aaddr(e.coff(db)) : Value{};
    const mj::MemTag ta = act_a ? ct(da, sa ? n : 1) : mj::MemTag{},
                     tb = act_b ? ct(db, sb ? n : 1) : mj::MemTag{};
    const PureUnary log_fn = &std_log_pure;
    const Value zero = e.cf(0.0);
    const bool desc = (act_a && !sa) || (act_b && !sb);
    loop(
        n,
        [&](Value k) {
          const Value a = elem(va, ra, k, Type::F64),
                      bx = elem(vb, rb, k, Type::F64);
          const Value yk = b().load_idx(Type::F64, ya, k, 3, vt(y));
          const Value t = b().load_idx(Type::F64, sv, k, 3, vt(s));
          const auto into = [&](Value base, int st, mj::MemTag tag, Value x) {
            const Value p = st ? at(base, k) : base;
            b().store(b().add(ow ? zero : b().load(Type::F64, p, 0, tag), x), p,
                      0, tag);
          };
          const auto cell = [&](Value base, int st) {
            return !base.valid() ? ci(0) : st ? at(base, k) : base;
          };
          emit_pow_pullback(
              b(), [&] { return e.block(); }, [&] { return e.block({}, true); },
              [&](double c) { return e.cf(c); }, a, bx, yk, t, act_a, act_b,
              [&](Value x) { into(ca, sa, ta, x); },
              [&](Value x) { into(cb, sb, tb, x); },
              [&](Value arg) {
                return e.call_nomem((const void*)log_fn, mj::sig_of(log_fn),
                                    {arg});
              },
              [&] {
                b().call((const void*)&h_pow_pb1, mj::sig_of(&h_pow_pb1),
                         {cell(ca, sa), cell(cb, sb), a, bx, yk, t,
                          e.ci32((int32_t)op.law), e.ci32(ow ? 1 : 0)});
              });
        },
        desc);
    wrote_adj();
    return true;
  }

  bool adj_extremum(const Op& op, bool is_max, int64_t n, int sa, int sb) {
    const ValueId da = e.in(op, 0), db = e.in(op, 1), va = e.in(op, 2),
                  vb = e.in(op, 3), s = e.in(op, 5);
    const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    if ((sa && e.L(va) != n) || (sb && e.L(vb) != n) || (!act_a && !act_b))
      return false;
    if (act_a && act_b &&
        overlap(e.coff(da), sa ? n : 1, e.coff(db), sb ? n : 1))
      return false;
    if (ow && ((act_a && !sa) || (act_b && !sb))) return false;
    in_mem(va);
    in_mem(vb);
    in_mem(s);
    const Value ra = scalar_of(va), rb = scalar_of(vb);
    const Value sv = vaddr(e.voff(s));
    const Value ca = act_a ? aaddr(e.coff(da)) : Value{},
                cb = act_b ? aaddr(e.coff(db)) : Value{};
    const mj::MemTag ta = act_a ? ct(da, sa ? n : 1) : mj::MemTag{},
                     tb = act_b ? ct(db, sb ? n : 1) : mj::MemTag{};
    const auto emit_step = [&](Value k, Type ty) {
      const Value pa = act_a ? (sa ? at(ca, k) : ca) : Value{};
      const Value pb = act_b ? (sb ? at(cb, k) : cb) : Value{};
      const Value zero = ty == Type::F64V ? b().splat(e.cf(0.0)) : e.cf(0.0);
      emit_extremum_pullback(
          b(), ty,
          [&](double c) {
            return ty == Type::F64V ? b().splat(e.cf(c)) : e.cf(c);
          },
          is_max, op.law, elem(va, ra, k, ty), elem(vb, rb, k, ty),
          b().load(ty, at(sv, k), 0, vt(s)), act_a, act_b,
          [&] { return ow ? zero : b().load(ty, pa, 0, ta); },
          [&] { return ow ? zero : b().load(ty, pb, 0, tb); },
          [&](Value v) { b().store(v, pa, 0, ta); },
          [&](Value v) { b().store(v, pb, 0, tb); });
    };
    if (sa && sb)
      lanes(n, emit_step);
    else
      loop(n, [&](Value k) { emit_step(k, Type::F64); });
    wrote_adj();
    return true;
  }

  // The interpreter's AdjFmaRule (vm_adj_fma_rule): a TernaryRule that is
  // not LogMix.
  bool adj_fma_rule(const Op& op) {
    if ((TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix) return false;
    const ValueId da = e.in(op, 0), db = e.in(op, 1), dc = e.in(op, 2);
    const ValueId va = e.in(op, 3), vb = e.in(op, 4), vc = e.in(op, 5),
                  s = e.in(op, 7);
    const bool act[3] = {((op.aux >> 16) & 1u) != 0, ((op.aux >> 17) & 1u) != 0,
                         ((op.aux >> 18) & 1u) != 0};
    if ((act[0] && !e.has_cell(da)) || (act[1] && !e.has_cell(db)) ||
        (act[2] && !e.has_cell(dc)))
      return false;
    {
      // vm_adj_fma_rule inline, one loop per active side, when the sides'
      // cells do not overlap (so the order across sides does not matter).
      const int64_t n = e.L(s);
      const int st[3] = {e.L(va) == 1 ? 0 : 1, e.L(vb) == 1 ? 0 : 1,
                         e.L(vc) == 1 ? 0 : 1};
      const ValueId cell[3] = {da, db, dc};
      bool ok = e.L(s) > 1 && (st[0] == 0 || e.L(va) == n) &&
                (st[1] == 0 || e.L(vb) == n) && (st[2] == 0 || e.L(vc) == n);
      for (int i = 0; ok && i < 3; ++i)
        for (int j = i + 1; ok && j < 3; ++j)
          if (act[i] && act[j] &&
              overlap(e.coff(cell[i]), st[i] ? n : 1, e.coff(cell[j]),
                      st[j] ? n : 1))
            ok = false;
      if (ok) {
        const bool ow = (op.flags & kAdjOverwrite) != 0;
        const bool neg_p = (op.aux & kRuleNegProduct) != 0;
        const bool neg_c = (op.aux & kRuleNegAddend) != 0;
        in_mem(s);
        if (act[1]) in_mem(va);
        if (act[0]) in_mem(vb);
        const Value ra = act[1] ? scalar_of(va) : Value{};
        const Value rb = act[0] ? scalar_of(vb) : Value{};
        const auto prod = [&](ValueId other, Value r) {
          return [&, other, r](Value k, Type t) {
            return b().mul(elem(s, Value{}, k, t), elem(other, r, k, t));
          };
        };
        const auto cell_tag = [&](int i) { return ct(cell[i], st[i] ? n : 1); };
        if (act[0])
          acc_cells(aaddr(e.coff(da)), cell_tag(0), st[0], n, ow, neg_p,
                    prod(vb, rb));
        if (act[1])
          acc_cells(aaddr(e.coff(db)), cell_tag(1), st[1], n, ow, neg_p,
                    prod(va, ra));
        if (act[2])
          acc_cells(aaddr(e.coff(dc)), cell_tag(2), st[2], n, ow, neg_c,
                    [&](Value k, Type t) { return elem(s, Value{}, k, t); });
        wrote_adj();
        return true;
      }
    }
    auto r = blank_rule();
    if (act[0]) r->ca = e.coff(da);
    if (act[1]) r->cb = e.coff(db);
    if (act[2]) r->cc = e.coff(dc);
    r->va = e.voff(va);
    r->vb = e.voff(vb);
    r->vseed = e.voff(s);
    r->len = e.L(s);
    r->sa = e.L(va) == 1 ? 0 : 1;
    r->sb = e.L(vb) == 1 ? 0 : 1;
    r->sc = e.L(vc) == 1 ? 0 : 1;
    r->ow = (op.flags & kAdjOverwrite) ? 1 : 0;
    r->neg_p = (op.aux & kRuleNegProduct) ? 1 : 0;
    r->neg_c = (op.aux & kRuleNegAddend) ? 1 : 0;
    call_rule(std::move(r), (const void*)&h_adj_fma_v, false);
    return true;
  }

  // A compensated TernaryRule that is not LogMix: uses h_adj_fma_fold when
  // active cells are distinct and non-overlapping, else h_adj_fma_fold_alias.
  bool adj_fma_fold(const Op& op) {
    if ((AdjMode)op.sub != AdjMode::TernaryRule ||
        (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix)
      return false;
    const ValueId da = e.in(op, 0), db = e.in(op, 1), dc = e.in(op, 2);
    const ValueId va = e.in(op, 3), vb = e.in(op, 4), vc = e.in(op, 5),
                  s = e.in(op, 7);
    const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u,
               act_c = (op.aux >> 18) & 1u;
    if ((act_a && !e.has_cell(da)) || (act_b && !e.has_cell(db)) ||
        (act_c && !e.has_cell(dc))) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    if (e.L(s) == 0) return true;
    auto r = blank_rule();
    if (act_a) fill_fold_cell(da, r->ca, r->ea);
    if (act_b) fill_fold_cell(db, r->cb, r->eb);
    if (act_c) fill_fold_cell(dc, r->cc, r->ec);
    const int64_t len = e.L(s);
    const int sa = e.L(va) == 1 ? 0 : 1, sb = e.L(vb) == 1 ? 0 : 1,
              sc = e.L(vc) == 1 ? 0 : 1;
    const bool distinct =
        !(act_a && act_b &&
          overlap(r->ca, sa ? len : 1, r->cb, sb ? len : 1)) &&
        !(act_a && act_c &&
          overlap(r->ca, sa ? len : 1, r->cc, sc ? len : 1)) &&
        !(act_b && act_c && overlap(r->cb, sb ? len : 1, r->cc, sc ? len : 1));
    r->va = e.voff(va);
    r->vb = e.voff(vb);
    r->vseed = e.voff(s);
    r->len = len;
    r->sa = (uint8_t)sa;
    r->sb = (uint8_t)sb;
    r->sc = (uint8_t)sc;
    r->neg_p = (op.aux & kRuleNegProduct) ? 1 : 0;
    r->neg_c = (op.aux & kRuleNegAddend) ? 1 : 0;
    call_rule(std::move(r),
              distinct ? (const void*)&h_adj_fma_fold
                       : (const void*)&h_adj_fma_fold_alias,
              false);
    return true;
  }

  // Compensated BinaryRule (any op, any length): h_adj_bin_fold.
  bool adj_bin_fold(const Op& op) {
    const ValueId da = e.in(op, 0), db = e.in(op, 1), va = e.in(op, 2),
                  vb = e.in(op, 3), vy = e.in(op, 4), s = e.in(op, 5);
    const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u;
    if ((act_a && !e.has_cell(da)) || (act_b && !e.has_cell(db))) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    if (e.L(s) == 0) return true;
    auto r = blank_rule();
    if (act_a) fill_fold_cell(da, r->ca, r->ea);
    if (act_b) fill_fold_cell(db, r->cb, r->eb);
    r->va = e.voff(va);
    r->vb = e.voff(vb);
    r->vy = e.voff(vy);
    r->vseed = e.voff(s);
    r->len = e.L(s);
    r->op_aux = op.aux & 0xFFFFu;
    r->law = op.law;
    r->sa = e.L(va) == 1 ? 0 : 1;
    r->sb = e.L(vb) == 1 ? 0 : 1;
    call_rule(std::move(r), (const void*)&h_adj_bin_fold, true);
    return true;
  }

  // fold_add(cell[i], x, comp[i]) when the cell has a compensation cell,
  // else cell[i] += x (cb, eb: the cell and compensation bases; ctag,
  // etag: the tags of the ranges that cb[i] and eb[i] lie in).
  void fold_at(Value cb, mj::MemTag ctag, Value eb, mj::MemTag etag, Value i,
               Value x) {
    const Value p = at(cb, i);
    if (!eb.valid()) {
      b().store(b().add(b().load(Type::F64, p, 0, ctag), x), p, 0, ctag);
      return;
    }
    const Value q = at(eb, i);
    Value c = b().load(Type::F64, p, 0, ctag),
          ee = b().load(Type::F64, q, 0, etag);
    e.fold_add(c, ee, x);
    b().store(c, p, 0, ctag);
    b().store(ee, q, 0, etag);
  }

  // A compensated UnaryRule: t = -0.0 + pullback, folded into its cell.
  bool adj_fold_unary(const Op& op) {
    const ValueId d = e.in(op, 0), x = e.in(op, 1), y = e.in(op, 2),
                  s = e.in(op, 3);
    if (!e.has_cell(d)) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    if (op.flags & kAdjOverwrite) return false;
    const int64_t ld = e.L(d), ls = e.L(s);
    if (ls == 0) return true;
    if (ls < 1 || (ld != 1 && ld != ls) || e.L(x) != ls || e.L(y) != ls)
      return false;
    auto r = blank_rule();
    fill_fold_cell(d, r->ca, r->ea);
    r->va = e.voff(x);
    r->vy = e.voff(y);
    r->vseed = e.voff(s);
    r->len = ls;
    r->sa = ld == 1 ? 0 : 1;
    r->op_aux = op.aux;
    call_rule(std::move(r), (const void*)&h_adj_unary_fold, true);
    return true;
  }

  // Compensated AdjAccum modes: Assign, Lp, Whole, Slice, Index (1-D or
  // multi-index), Scatter, GatherFrom, InsertPull, SelectRoute, UnaryRule,
  // BinaryRule.
  bool adj_fold(const Op& op) {
    const AdjMode mode = (AdjMode)op.sub;
    if (mode == AdjMode::InsertPull) return adj_insert_pull(op, true);
    if (mode == AdjMode::UnaryRule) return adj_fold_unary(op);
    if (mode == AdjMode::BinaryRule) return adj_bin_fold(op);
    if (mode == AdjMode::Scatter) return adj_scatter(op, true);
    if (mode == AdjMode::GatherFrom) return adj_gather_from(op, true);
    if (mode == AdjMode::SelectRoute) return adj_select_route(op, true);
    const ValueId d = e.in(op, 0);
    if (!e.has_cell(d)) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    const int64_t eoff = e.comp_off(d);  // bytes, or -1
    const int64_t ld = e.L(d);
    const auto ebase = [&]() {
      return eoff >= 0 ? b().add(e.A_, ci(eoff)) : Value{};
    };
    if (mode == AdjMode::Assign) {
      const ValueId s = e.in(op, 1);
      if (ld <= 0) return true;
      in_mem(s);
      add_or_copy(aaddr(e.coff(d)), ct(d, ld), vaddr(e.voff(s)), vt(s, ld), ld,
                  true, true);
      wrote_adj();
      return true;
    }
    if (mode == AdjMode::Lp) {
      if (ld <= 0) return true;
      const Value lpa =
          b().load(Type::F64, e.F_, fo::lp_adj, Emitter::kFramePtrTag);
      const Value cb = aaddr(e.coff(d)), eb = ebase();
      const mj::MemTag et = eoff >= 0 ? e.arun(eoff / 8, ld) : mj::MemTag{};
      loop(ld, [&](Value k) { fold_at(cb, ct(d, ld), eb, et, k, lpa); });
      wrote_adj();
      return true;
    }
    if (mode != AdjMode::Whole && mode != AdjMode::Slice &&
        mode != AdjMode::Index)
      return false;
    const ValueId s = e.in(op, 1);
    const int64_t ls = e.L(s);
    if (mode == AdjMode::Index) {
      if (op.n_in < 3 || ls != 1) return false;
      if (ld >= (1ll << 31)) return false;
      const Value i = e.emit_flat_index(op, 2, op.n_in - 2, e.m_.type(d));
      fold_at(aaddr(e.coff(d)), ct(d, ld), ebase(),
              eoff >= 0 ? e.arun(eoff / 8, ld) : mj::MemTag{}, i, e.get(s));
      wrote_adj();
      return true;
    }
    // Whole (ld == ls, ld == 1 or ls == 1) and Slice: one fold per term.
    int64_t n = 0, s_off = e.voff(s);
    bool c_steps = true, s_steps = true;
    if (mode == AdjMode::Slice) {
      if (ls < (int64_t)op.aux + ld) return false;
      n = ld;
      s_off += op.aux;
    } else if (ld == ls) {
      n = ld;
    } else if (ld == 1) {
      n = ls;
      c_steps = false;
    } else if (ls == 1) {
      n = ld;
      s_steps = false;
    } else {
      e.emit_throw_logic("StanLIR: adjoint size mismatch");
      return true;
    }
    if (n < 1) return true;
    const Value s0 = s_steps ? Value{} : e.get(s);
    in_mem(s);
    const Value cb = aaddr(e.coff(d)), eb = ebase(), sb = vaddr(s_off);
    if (!c_steps) {
      // One cell: carry c (and e) through the loop.
      const Value p = cb;
      const mj::MemTag pt = ct(d, 1),
                       et = eoff >= 0 ? e.arun(eoff / 8, 1) : mj::MemTag{};
      std::vector<Value> init{b().load(Type::F64, p, 0, pt)};
      if (eb.valid()) init.push_back(b().load(Type::F64, eb, 0, et));
      const std::vector<Value> r =
          loop(ci(n), init, [&](Value k, std::vector<Value>& cc) {
            const Value x = b().load_idx(Type::F64, sb, k, 3, e.vrun(s_off, n));
            if (eb.valid()) {
              e.fold_add(cc[0], cc[1], x);
            } else {
              cc[0] = b().add(cc[0], x);
            }
          });
      b().store(r[0], p, 0, pt);
      if (eb.valid()) b().store(r[1], eb, 0, et);
      wrote_adj();
      return true;
    }
    const mj::MemTag et = eoff >= 0 ? e.arun(eoff / 8, n) : mj::MemTag{};
    loop(n, [&](Value k) {
      const Value x =
          s_steps ? b().load_idx(Type::F64, sb, k, 3, e.vrun(s_off, n)) : s0;
      fold_at(cb, ct(d, n), eb, et, k, x);
    });
    wrote_adj();
    return true;
  }

  // AdjZero with an index: a run (kInsertRun), a vector of indices, or
  // 1-D / multi-index, as the interpreter zeroes them.
  bool adj_zero_at(const Op& op) {
    if (op.n_in < 2 || (op.law & (kAdjZeroPrefix | kAdjZeroRange)))
      return false;
    const ValueId v = e.in(op, 0);
    if (!e.has_cell(v)) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    const int64_t size = e.L(v);
    if (size >= (1ll << 31)) return false;
    const bool run = (op.law & kInsertRun) != 0;
    const bool vec = !run && op.n_in == 2 && e.m_.type(e.in(op, 1)).rank >= 1;
    if (run && (op.n_in != 2 || e.L(e.in(op, 1)) != 1)) return false;
    const Value cb = aaddr(e.coff(v));
    if (run) {
      const Value st = e.checked_run_start(e.in(op, 1), size, (int64_t)op.aux);
      bcast(at(cb, st), ct(v, size), e.cf(0.0), (int64_t)op.aux, true);
    } else if (vec) {
      const ValueId idx = e.in(op, 1);
      in_mem(idx);
      const Value ib = vaddr(e.voff(idx));
      loop(e.L(idx), [&](Value k) {
        const Value i = e.checked_index_val(
            b().load_idx(Type::F64, ib, k, 3, vt(idx)), size);
        b().store_idx(e.cf(0.0), cb, i, 3, ct(v, size));
      });
    } else {
      const Value i = e.emit_flat_index(op, 1, op.n_in - 1, e.m_.type(v));
      b().store_idx(e.cf(0.0), cb, i, 3, ct(v, size));
    }
    wrote_adj();
    return true;
  }

  // InsertPull (uncompensated or compensated): cv += cx[at]; cx[at] = 0, over
  // a run, a vector of indices (last to first), or 1-D / multi-index.
  bool adj_insert_pull(const Op& op, bool comp) {
    const ValueId dst = e.in(op, 0), xp = e.in(op, 1);
    if (!e.has_cell(dst) || !e.has_cell(xp)) {
      e.emit_throw_logic("StanLIR: adjoint of a value without a cell");
      return true;
    }
    if (op.n_in < 3) return false;
    const int64_t lv = e.L(dst), size = e.L(xp);
    if (size >= (1ll << 31)) return false;
    const bool run = (op.law & kInsertRun) != 0;
    const bool vec = !run && op.n_in == 3 && e.m_.type(e.in(op, 2)).rank >= 1;
    if (vec && lv != 1 && lv < e.L(e.in(op, 2))) return false;
    if (run && (op.n_in != 3 || e.L(e.in(op, 2)) != 1)) return false;
    if (!run && !vec && lv != 1) return false;
    const bool ov = overlap(e.coff(dst), lv, e.coff(xp), size);
    const mj::MemTag dtag = ov ? mj::MemTag{} : ct(dst, lv);
    const mj::MemTag xtag = ov ? mj::MemTag{} : ct(xp, size);
    const int64_t eoff = comp ? e.comp_off(dst) : -1;
    const Value eb = eoff >= 0 ? b().add(e.A_, ci(eoff)) : Value{};
    const mj::MemTag etag =
        (eoff >= 0 && !ov) ? e.arun(eoff / 8, lv) : mj::MemTag{};
    const Value cv = aaddr(e.coff(dst)), cx = aaddr(e.coff(xp));
    const auto pull_one = [&](Value di, Value xi) {
      const Value q = at(cx, xi);
      const Value val = b().load(Type::F64, q, 0, xtag);
      if (comp) {
        fold_at(cv, dtag, eb, etag, di, val);
      } else {
        const Value p = at(cv, di);
        b().store(b().add(b().load(Type::F64, p, 0, dtag), val), p, 0, dtag);
      }
      b().store(e.cf(0.0), q, 0, xtag);
    };
    if (run) {
      const Value st = e.checked_run_start(e.in(op, 2), size, lv);
      loop(lv, [&](Value k) { pull_one(k, b().add(st, k)); });
    } else if (vec) {
      const ValueId idx = e.in(op, 2);
      in_mem(idx);
      const Value ib = vaddr(e.voff(idx));
      loop(
          e.L(idx),
          [&](Value k) {
            const Value i = e.checked_index_val(
                b().load_idx(Type::F64, ib, k, 3, vt(idx)), size);
            pull_one(lv == 1 ? ci(0) : k, i);
          },
          true);
    } else {
      const Value i = e.emit_flat_index(op, 2, op.n_in - 2, e.m_.type(xp));
      pull_one(ci(0), i);
    }
    wrote_adj();
    return true;
  }

  // A compensated LogMix TernaryRule (h_log_mix_fold).
  bool adj_log_mix_fold(const Op& op) {
    if ((AdjMode)op.sub != AdjMode::TernaryRule ||
        (TernaryOp)(op.aux & 0xFFFFu) != TernaryOp::LogMix || op.n_in != 8)
      return false;
    auto r = blank_rule();
    int64_t* const cell[3] = {&r->ca, &r->cb, &r->cc};
    int64_t* const comp[3] = {&r->ea, &r->eb, &r->ec};
    for (int k = 0; k < 3; ++k) {
      if (!((op.aux >> (16 + k)) & 1u)) continue;
      const ValueId d = e.in(op, k);
      if (!e.has_cell(d)) return false;
      fill_fold_cell(d, *cell[k], *comp[k]);
    }
    fill_log_mix_rule(*r, op, 3);
    r->vseed = e.voff(e.in(op, 7));
    r->len = e.L(e.in(op, 7));
    call_rule(std::move(r), (const void*)&h_log_mix_fold, false);
    return true;
  }

  // LogMix values and pullbacks through the interpreter's special functions.
  bool log_mix(const Op& op) {
    if (op.n_in != 3 || op.n_out != 1) return false;
    const ValueId y = e.out(op);
    auto r = blank_rule();
    fill_log_mix_rule(*r, op, 0);
    r->vy = e.voff(y);
    r->len = e.L(y);
    call_rule(std::move(r), (const void*)&h_log_mix_v, true);
    wrote(y);
    return true;
  }
  bool adj_log_mix(const Op& op) {
    const ValueId da = e.in(op, 0), db = e.in(op, 1), dc = e.in(op, 2);
    const bool act_a = (op.aux >> 16) & 1u, act_b = (op.aux >> 17) & 1u,
               act_c = (op.aux >> 18) & 1u;
    if ((act_a && !e.has_cell(da)) || (act_b && !e.has_cell(db)) ||
        (act_c && !e.has_cell(dc)))
      return false;
    auto r = blank_rule();
    if (act_a) r->ca = e.coff(da);
    if (act_b) r->cb = e.coff(db);
    if (act_c) r->cc = e.coff(dc);
    fill_log_mix_rule(*r, op, 3);
    r->vy = e.voff(e.in(op, 6));
    r->vseed = e.voff(e.in(op, 7));
    r->len = e.L(e.in(op, 7));
    r->ow = (op.flags & kAdjOverwrite) ? 1 : 0;
    call_rule(std::move(r), (const void*)&h_log_mix_pb, true);
    return true;
  }

  // DotRun: dot_value over a run of a and one of b, which start where the
  // interpreter's run_start puts them.
  bool dot_run(const Op& op) {
    if (op.n_in != 4 || op.n_out != 1) return false;
    const ValueId a = e.in(op, 0), ia = e.in(op, 1), bv = e.in(op, 2),
                  ib = e.in(op, 3), y = e.out(op);
    const int64_t n = (int64_t)op.aux;
    if (e.L(ia) != 1 || e.L(ib) != 1 || e.L(y) != 1 || e.L(a) >= (1ll << 31) ||
        e.L(bv) >= (1ll << 31))
      return false;
    in_mem(a);
    in_mem(bv);
    const Value sa = e.checked_run_start(ia, e.L(a), n);
    const Value sb = e.checked_run_start(ib, e.L(bv), n);
    const Value r =
        e.call_pure((const void*)&dot_value, mj::sig_of(&dot_value),
                    {at(vaddr(e.voff(a)), sa), at(vaddr(e.voff(bv)), sb), ci(n),
                     e.ci32((int32_t)op.sub)});
    e.put(y, 0, r);
    return true;
  }

  // AdjAccum.DotRule: per active side, dot_pullback of the seed t and the
  // other operand's run into the side's cells, as ColdCtx::exec_adj_accum
  // runs it (c[k] += 0.0 + t * x[k]); compensated, as ColdCtx::exec_adj_accum
  // runs it: each -0.0 + (0.0 + t * x[k]) folded into its cell.
  bool adj_dot(const Op& op) {
    if (op.n_in != 7) return false;
    const int64_t n = (int64_t)op.aux;
    const ValueId a = e.in(op, 2), bv = e.in(op, 4);
    if (e.L(e.in(op, 3)) != 1 || e.L(e.in(op, 5)) != 1 || e.L(e.in(op, 6)) != 1)
      return false;
    for (int side = 0; side < 2; ++side)
      if (((op.law >> side) & 1u) && !e.has_cell(e.in(op, side))) return false;
    const bool comp = (op.flags & kCompensated) != 0;
    const Value t = e.get(e.in(op, 6));
    const Value sa = b().f64_to_i64(e.get(e.in(op, 3)));
    const Value sb = b().f64_to_i64(e.get(e.in(op, 5)));
    in_mem(a);
    in_mem(bv);
    for (int side = 0; side < 2; ++side) {
      if (!((op.law >> side) & 1u)) continue;
      const ValueId d = e.in(op, side);
      const Value cb = at(aaddr(e.coff(d)), side == 0 ? sa : sb);
      const Value xb =
          at(vaddr(e.voff(side == 0 ? bv : a)), side == 0 ? sb : sa);
      const int64_t eoff = e.comp_off(d);
      const Value eb = comp && eoff >= 0
                           ? at(b().add(e.A_, ci(eoff)), side == 0 ? sa : sb)
                           : Value{};
      if (!comp && n >= 8) {
        // The interpreter's own loop, which the C++ compiler vectorizes.
        e.call_pure((const void*)&dot_pullback, mj::sig_of(&dot_pullback),
                    {cb, xb, ci(n), t});
        continue;
      }
      // Class 0: the run starts sa and sb are not checked here.
      loop(n, [&](Value k) {
        const Value p = at(xb, k);
        Value x = b().mul(t, b().load(Type::F64, p));
        if (comp) {
          fold_at(cb, mj::MemTag{}, eb, mj::MemTag{}, k,
                  b().add(e.cf(-0.0), x));
        } else {
          const Value q = at(cb, k);
          b().store(b().add(b().load(Type::F64, q), x), q);
        }
      });
    }
    wrote_adj();
    return true;
  }

  bool adj_accum(const Op& op) {
    if ((AdjMode)op.sub == AdjMode::DotRule) return adj_dot(op);
    if (op.flags & kCompensated)
      return adj_fma_fold(op) || adj_log_mix_fold(op) || adj_fold(op);
    if ((AdjMode)op.sub == AdjMode::TernaryRule &&
        (TernaryOp)(op.aux & 0xFFFFu) == TernaryOp::LogMix)
      return adj_log_mix(op);
    switch ((AdjMode)op.sub) {
      case AdjMode::InsertPull:
        return adj_insert_pull(op, false);
      case AdjMode::UnaryRule:
        return adj_unary_rule(op);
      case AdjMode::BinaryRule:
        return adj_binary_rule(op);
      case AdjMode::TernaryRule:
        return adj_fma_rule(op);
      case AdjMode::Whole:
      case AdjMode::Assign:
      case AdjMode::Slice:
      case AdjMode::Lp:
        return adj_whole(op);
      case AdjMode::Scatter:
        return adj_scatter(op, false);
      case AdjMode::GatherFrom:
        return adj_gather_from(op, false);
      case AdjMode::SelectRoute:
        return adj_select_route(op, false);
      default:
        return false;
    }
  }

  // Unary, Binary and FMA Ternary over a vector, as the interpreter's
  // VUnary, VAdd/VSub/VMul/VDiv/VBinGen and VFma run them (h_velem).
  bool elementwise(const Op& op) {
    if (op.n_out != 1) return false;
    const ValueId y = e.out(op);
    const int64_t len = e.L(y);
    if (len <= 1 || len >= (1ll << 31)) return false;
    if (op.kind == OpKind::Binary && op.n_in == 2 &&
        (inline_binary(op) || inline_pure_binary(op)))
      return true;
    if (op.kind == OpKind::Unary && op.n_in == 1 && inline_unary(op))
      return true;
    auto s = std::make_unique<VElemSlot>();
    *s = VElemSlot{};
    s->op = op.sub;
    s->len = (uint32_t)len;
    s->y = (uint32_t)e.voff(y);
    const auto st = [&](int k) { return e.L(e.in(op, k)) == 1 ? 0u : 1u; };
    const auto ov = [&](int k) {
      return overlap(e.voff(y), len, e.voff(e.in(op, k)), e.L(e.in(op, k)));
    };
    if (op.kind == OpKind::Unary) {
      if (op.n_in != 1) return false;
      s->kind = 0;
      s->aux = op.aux;
      s->a = (uint32_t)e.voff(e.in(op, 0));
      s->alias = ov(0) ? 1 : 0;
    } else if (op.kind == OpKind::Binary) {
      if (op.n_in != 2) return false;
      s->kind = 1;
      s->a = (uint32_t)e.voff(e.in(op, 0));
      s->b = (uint32_t)e.voff(e.in(op, 1));
      s->strides = (uint16_t)((st(0) << 1) | st(1));
      s->alias = (ov(0) || ov(1)) ? 1 : 0;
    } else {
      if (op.n_in != 3 || (TernaryOp)op.sub == TernaryOp::LogMix) return false;
      s->kind = 2;
      s->aux = op.aux;
      s->a = (uint32_t)e.voff(e.in(op, 0));
      s->b = (uint32_t)e.voff(e.in(op, 1));
      s->c = (uint32_t)e.voff(e.in(op, 2));
      s->strides = (uint16_t)((st(0) << 2) | (st(1) << 1) | st(2));
      s->alias = (ov(0) || ov(1) || ov(2)) ? 1 : 0;
    }
    const Value rc = e.call_helper((const void*)&h_velem, mj::sig_of(&h_velem),
                                   {e.F_, e.ptr(s.get())});
    e.code_.velems.push_back(std::move(s));
    e.check_rc(rc);
    wrote(y);
    return true;
  }

  // Add, Sub, Mul and Div over a vector, as one inline loop: each element
  // is the one IEEE operation that the interpreter's loops do. An operand
  // may be y itself (the same run) but not overlap it otherwise.
  bool inline_binary(const Op& op) {
    const BinaryOp bo = (BinaryOp)op.sub;
    if (bo != BinaryOp::Add && bo != BinaryOp::Sub && bo != BinaryOp::Mul &&
        bo != BinaryOp::Div)
      return false;
    const ValueId y = e.out(op), a = e.in(op, 0), c = e.in(op, 1);
    const int64_t n = e.L(y);
    if (!check_elem_operands(y, n, {a, c})) return false;
    in_mem(a);
    in_mem(c);
    // Scalar operands come from the environment, before y's entries go.
    const Value ra = e.L(a) == 1 ? e.get(a) : Value{};
    const Value rc = e.L(c) == 1 ? e.get(c) : Value{};
    wrote(y);
    const Value yb = vaddr(e.voff(y));
    lanes(n, [&](Value k, Type t) {
      const Value x = elem(a, ra, k, t), z = elem(c, rc, k, t);
      Value r;
      if (bo == BinaryOp::Add)
        r = b().add(x, z);
      else if (bo == BinaryOp::Sub)
        r = b().sub(x, z);
      else if (bo == BinaryOp::Mul)
        r = b().mul(x, z);
      else
        r = b().div(x, z);
      b().store(r, at(yb, k), 0, vt(y));
    });
    return true;
  }

  // A Binary op that pure_binary gives (Pow, Fmax, Fmin, Atan2, Hypot,
  // LogSumExp, MultiplyLog) over a vector: one call per element, in
  // order, as the interpreter's VBinGen loop calls binary_value. An operand
  // may be y itself (the same run) but not overlap it otherwise.
  bool inline_pure_binary(const Op& op) {
    const BinaryOp bo = (BinaryOp)op.sub;
    const bool is_ext = bo == BinaryOp::Fmax || bo == BinaryOp::Fmin;
    const PureBinary f = is_ext ? nullptr : pure_binary(op.sub);
    if (!is_ext && !f) return false;
    const ValueId y = e.out(op), a = e.in(op, 0), c = e.in(op, 1);
    const int64_t n = e.L(y);
    const uint8_t strides = static_cast<uint8_t>(((e.L(a) == n) ? 2u : 0u) |
                                                 ((e.L(c) == n) ? 1u : 0u));
    if (!is_ext && vmvec::binary_uses_block_math(bo, n, strides))
      return false;  // route through h_velem -> block_math
    if (!check_elem_operands(y, n, {a, c})) return false;
    in_mem(a);
    in_mem(c);
    const Value ra = scalar_of(a), rc = scalar_of(c);
    wrote(y);
    const Value yb = vaddr(e.voff(y));
    if (is_ext) {
      lanes(n, [&](Value k, Type t) {
        b().store(
            emit_extremum_value(
                b(), t,
                [&](double cv) {
                  return t == Type::F64V ? b().splat(e.cf(cv)) : e.cf(cv);
                },
                bo == BinaryOp::Fmax, elem(a, ra, k, t), elem(c, rc, k, t)),
            at(yb, k), 0, vt(y));
      });
      return true;
    }
    loop(n, [&](Value k) {
      const Value r =
          e.call_nomem((const void*)f, mj::sig_of(f),
                       {elem(a, ra, k, Type::F64), elem(c, rc, k, Type::F64)});
      b().store(r, at(yb, k), 0, vt(y));
    });
    return true;
  }

  // Neg, Fabs, Square, Sqrt and Inv over a vector, inline: the interpreter's
  // loops do the one lane operation. The ops that pure_unary gives call it once
  // per element, as vm_vunary_disjoint and vm_vunary_alias call libm, except
  // where vmvec::unary_uses_block_math routes the op and shape through
  // block_math.
  bool inline_unary(const Op& op) {
    const UnaryOp u = (UnaryOp)op.sub;
    const bool lane_op = u == UnaryOp::Neg || u == UnaryOp::Fabs ||
                         u == UnaryOp::Square || u == UnaryOp::Sqrt ||
                         u == UnaryOp::Inv;
    const ValueId y = e.out(op), x = e.in(op, 0);
    const int64_t n = e.L(y);
    if (e.L(x) != n) return false;
    if (overlap(e.voff(y), n, e.voff(x), n) && e.voff(x) != e.voff(y))
      return false;
    if (!lane_op && vmvec::unary_uses_block_math(u, n, e.voff(x) != e.voff(y)))
      return false;  // route through h_velem -> block_math
    const bool inl_math = Emitter::can_inline_elem_math(u, op.aux);
    const PureUnary f =
        (lane_op || inl_math) ? nullptr : pure_unary(op.sub, op.aux);
    if (!lane_op && !inl_math && !f) return false;
    in_mem(x);
    wrote(y);
    const Value xb = vaddr(e.voff(x)), yb = vaddr(e.voff(y));
    if (lane_op) {
      // -x, fabs (sign bit cleared), x * x, sqrt(x), and 1.0 / x.
      lanes(n, [&](Value k, Type t) {
        const Value v = b().load(t, at(xb, k), 0, vt(x));
        const Value r =
            u == UnaryOp::Neg      ? b().neg(v)
            : u == UnaryOp::Fabs   ? b().abs(v)
            : u == UnaryOp::Square ? b().mul(v, v)
            : u == UnaryOp::Sqrt
                ? b().sqrt(v)
                : b().div(t == Type::F64 ? e.cf(1.0) : b().splat(e.cf(1.0)), v);
        b().store(r, at(yb, k), 0, vt(y));
      });
      return true;
    }
    loop(n, [&](Value k) {
      const Value xv = b().load(Type::F64, at(xb, k), 0, vt(x));
      const Value yv = inl_math
                           ? e.emit_elem_math(u, xv)
                           : e.call_nomem((const void*)f, mj::sig_of(f), {xv});
      b().store(yv, at(yb, k), 0, vt(y));
    });
    return true;
  }

  // Cmp over a vector: 1.0 where the IEEE comparison holds, else 0.0.
  bool compare(const Op& op) {
    static const Cond conds[] = {Cond::Lt, Cond::Le, Cond::Gt,
                                 Cond::Ge, Cond::Eq, Cond::Ne};
    if (op.n_out != 1 || op.n_in != 2 || op.sub >= 6) return false;
    const ValueId y = e.out(op), a = e.in(op, 0), c = e.in(op, 1);
    const int64_t n = e.L(y);
    if (n <= 1 || n >= (1ll << 31)) return false;
    bool partial_ov = false;
    if (!check_elem_operands(y, n, {a, c}, &partial_ov)) return false;
    in_mem(a);
    in_mem(c);
    if (partial_ov) {
      e.flush_range(e.voff(y), e.voff(y) + n);
      wrote(y);
      const Value ab = vaddr(e.voff(a)), cb = vaddr(e.voff(c)),
                  yb = vaddr(e.voff(y));
      const bool sa = e.L(a) != 1, sc = e.L(c) != 1;
      loop(n, [&](Value k) {
        const Value av = load_maybe_strided(ab, sa, k);
        const Value cv = load_maybe_strided(cb, sc, k);
        b().store_idx(b().i32_to_f64(b().cmp(conds[op.sub], av, cv)), yb, k, 3);
      });
      return true;
    }
    const Value ra = scalar_of(a), rc = scalar_of(c);
    wrote(y);
    const Value yb = vaddr(e.voff(y));
    const Value one = e.cf(1.0), zero = e.cf(0.0);
    const Value one_v = b().splat(one), zero_v = b().splat(zero);
    lanes(n, [&](Value k, Type t) {
      const Value m =
          b().cmp(conds[op.sub], elem(a, ra, k, t), elem(c, rc, k, t));
      b().store(
          t == Type::F64 ? b().i32_to_f64(m) : b().vselect(m, one_v, zero_v),
          at(yb, k), 0, vt(y));
    });
    return true;
  }

  // Select over a vector of any length (L > 16 or overlapping): matches
  // VM_CASE(VSelect).
  bool select(const Op& op) {
    if (op.n_out != 1 || op.n_in != 3) return false;
    const ValueId y = e.out(op), c = e.in(op, 0), a = e.in(op, 1),
                  bv = e.in(op, 2);
    const int64_t n = e.L(y);
    if (n == 0) return true;
    if (n < 1 || n >= (1ll << 31)) return false;
    bool partial_ov = false;
    if (!check_elem_operands(y, n, {c, a, bv}, &partial_ov)) return false;
    in_mem(c);
    in_mem(a);
    in_mem(bv);
    if (partial_ov) {
      e.flush_range(e.voff(y), e.voff(y) + n);
      wrote(y);
      const Value cb = vaddr(e.voff(c)), ab = vaddr(e.voff(a)),
                  bb = vaddr(e.voff(bv)), yb = vaddr(e.voff(y));
      const bool sc = e.L(c) != 1, sa = e.L(a) != 1, sb = e.L(bv) != 1;
      const Value z = e.cf(0.0);
      loop(n, [&](Value k) {
        const Value cv = load_maybe_strided(cb, sc, k);
        const Value av = load_maybe_strided(ab, sa, k);
        const Value bval = load_maybe_strided(bb, sb, k);
        b().store_idx(b().select(b().cmp(Cond::Ne, cv, z), av, bval), yb, k, 3);
      });
      return true;
    }
    const Value rc = scalar_of(c), ra = scalar_of(a), rb = scalar_of(bv);
    wrote(y);
    const Value yb = vaddr(e.voff(y));
    const Value zero = e.cf(0.0), zero_v = b().splat(zero);
    lanes(n, [&](Value k, Type t) {
      const Value cv = elem(c, rc, k, t);
      const Value av = elem(a, ra, k, t);
      const Value bval = elem(bv, rb, k, t);
      const Value m = b().cmp(Cond::Ne, cv, t == Type::F64 ? zero : zero_v);
      b().store(
          t == Type::F64 ? b().select(m, av, bval) : b().vselect(m, av, bval),
          at(yb, k), 0, vt(y));
    });
    return true;
  }

  // TapePopBit / TapeReadBit: the bit below the top (or cursor), as 0 or 1.
  // TapePopTrip / TapeReadTrip: the trip count below it, as a double.
  bool tape_pop(const Op& op) {
    if (op.n_out != 1 || e.L(e.out(op)) != 1) return false;
    const ValueId y = e.out(op);
    const bool bit =
        op.kind == OpKind::TapePopBit || op.kind == OpKind::TapeReadBit;
    const bool read =
        op.kind == OpKind::TapeReadBit || op.kind == OpKind::TapeReadTrip;
    const int32_t pos = bit ? (read ? fo::tape_bit_cursor : fo::tape_bit_top)
                            : (read ? fo::tape_trip_cursor : fo::tape_trip_top);
    const Value p0 = b().load(Type::I64, e.F_, pos, Emitter::kFrameTag);
    const mj::Block cold = e.branch_cold(b().cmp(Cond::Lt, p0, ci(1)));
    const mj::Block cont = b().current();
    b().set_block(cold);
    e.emit_throw_tape_underflow(bit ? 1 : 2);
    b().set_block(cont);
    const Value p = b().sub(p0, ci(1));
    b().store(p, e.F_, pos, Emitter::kFrameTag);
    if (bit) {
      const Value words = e.load_ptr(e.F_, fo::tape_bits, Emitter::kFrameTag);
      const Value w = b().load_idx(Type::I64, words, b().lshr(p, ci(6)), 3);
      const Value one = b().band(b().lshr(w, b().band(p, ci(63))), ci(1));
      const Value i = b().narrow(one);
      e.put(y, 0, b().i32_to_f64(i), i, true);
    } else {
      const Value trips = e.load_ptr(e.F_, fo::tape_trips, Emitter::kFrameTag);
      const Value t = b().load_idx(Type::I64, trips, p, 3);
      e.put(y, 0, b().i64_to_f64(t));
    }
    return true;
  }

  // A density's summed pullback (KernelCall::DensityBackwardPop and
  // DensityBackwardRead), both uncompensated (inline) and compensated
  // (h_density_bwd_fold).
  bool density_backward(const Op& op) {
    if (op.aux >= e.m_.sites.size()) return false;
    const KernelSite& site = e.m_.sites[op.aux];
    const int n = op.law;
    const int64_t len = site.scratch_len;
    if (n < 1 || n > 6 || op.n_in != 2 * n + 2 || op.n_out != 0) return false;
    int64_t total = 0;
    for (int k = 0; k < n; ++k) total += e.L(e.in(op, n + k));
    if (total + 1 != len || len >= (1ll << 28)) return false;
    const DensityMode mode = DensityMode::of(site.variant);
    std::vector<int> act;
    for (int k = 0; k < n; ++k)
      if (mode.is_active(k) && ((site.adjoint_mask >> k) & 1u) &&
          e.has_cell(e.in(op, k))) {
        if (e.L(e.in(op, k)) < e.L(e.in(op, n + k))) return false;
        act.push_back(k);
      }
    const bool ow = (op.flags & kAdjOverwrite) != 0;
    const bool read = op.sub == (uint16_t)KernelCall::DensityBackwardRead;
    const ValueId out0 = e.in(op, 2 * n);
    if (op.flags & kCompensated) {
      auto slot = std::make_unique<DensityBwdSlot>();
      slot->scratch_len = len;
      slot->out_adj = e.has_cell(out0) ? e.coff(out0) : -1;
      slot->is_read = read ? 1 : 0;
      slot->ow = ow ? 1 : 0;
      int64_t off = 0;
      for (int k = 0; k < n; ++k) {
        const int64_t lk = e.L(e.in(op, n + k));
        if (std::find(act.begin(), act.end(), k) != act.end()) {
          const int q = slot->n_args++;
          slot->arg_cell[q] = e.coff(e.in(op, k));
          slot->arg_off[q] = off;
          slot->arg_len[q] = lk;
        }
        off += lk;
      }
      slot->n_fold =
          collect_fold_cells(site.adjoint_mask, std::min<int>(n, op.n_in),
                             slot->fold, [&](int k, FoldCell& c) {
                               const ValueId v = e.in(op, k);
                               const int64_t eb = e.comp_off(v);
                               if (eb < 0) return false;
                               c = FoldCell{e.coff(v), eb / 8, e.L(v)};
                               return true;
                             });
      if (slot->n_fold < 0) {
        e.emit_throw_logic("StanLIR: too many compensated kernel inputs");
        return true;
      }
      const Value rc = e.call_helper((const void*)&h_density_bwd_fold,
                                     mj::sig_of(&h_density_bwd_fold),
                                     {e.F_, e.ptr(slot.get())});
      e.code_.density_bwds.push_back(std::move(slot));
      e.check_rc(rc);
      wrote_adj();
      return true;
    }
    const int64_t key = read ? kKeyTapeCur : kKeyTapeTop;
    const Value pos = e.getk(key);
    const mj::Block cold = e.branch_cold(b().cmp(Cond::Lt, pos, ci(len + 1)));
    const mj::Block ok = b().current();
    b().set_block(cold);
    e.emit_throw_tape_underflow(3);
    b().set_block(ok);
    const Value end = at(e.getk(kKeyTapeBase), pos);
    const Value pad =
        b().f64_to_i64(b().load(Type::F64, end, -8, Emitter::kTapeTag));
    e.putk(key, b().sub(b().sub(pos, ci(len + 1)), pad));
    const Value scr = b().add(end, ci(-8 * (len + 1)));
    const Value flag =
        b().load(Type::F64, scr, (int32_t)(8 * (len - 1)), Emitter::kTapeTag);
    const mj::Block body = e.block(), done = e.block();
    const mj::Block none = ow ? e.block({}, true) : done;
    b().br_cond(b().cmp(Cond::Eq, flag, e.cf(0.0)), none, {}, body, {});
    if (ow) {
      b().set_block(none);
      for (int k : act) {
        const ValueId d = e.in(op, k);
        const int64_t lk = e.L(e.in(op, n + k));
        bcast(aaddr(e.coff(d)), ct(d, lk), e.cf(0.0), lk, true);
      }
      b().br(done);
    }
    b().set_block(body);
    const Value seed =
        e.has_cell(out0)
            ? b().load(Type::F64, aaddr(e.coff(out0)), 0, ct(out0, 1))
            : e.cf(0.0);
    const Value seed_v = b().splat(seed);
    int64_t off = 0;
    for (int k = 0; k < n; ++k) {
      const int64_t lk = e.L(e.in(op, n + k));
      if (std::find(act.begin(), act.end(), k) != act.end()) {
        const ValueId d = e.in(op, k);
        const Value cb = aaddr(e.coff(d)), sb = b().add(scr, ci(8 * off));
        const mj::MemTag tag = ct(d, lk);
        lanes(lk, [&](Value i, Type t) {
          const Value p = at(cb, i);
          const Value x = b().mul(t == Type::F64 ? seed : seed_v,
                                  b().load(t, at(sb, i), 0, Emitter::kTapeTag));
          b().store(ow ? x : b().add(b().load(t, p, 0, tag), x), p, 0, tag);
        });
      }
      off += lk;
    }
    b().br(done);
    b().set_block(done);
    wrote_adj();
    return true;
  }

  // TargetAdd of a vector: lp += x[n] in order (fold_add when compensated).
  bool target_add(OpId oi, const Op& op) {
    (void)oi;
    const ValueId x = e.in(op, 0);
    const int64_t n = e.L(x);
    if (n < 2) return false;
    const bool comp = (op.flags & kCompensated) != 0;
    if (n <= 4) {
      for (int64_t k = 0; k < n; ++k) {
        const Value v = e.get(x, k);
        if (comp) {
          Value c = e.getk(kKeyLp), ee = e.getk(kKeyLpComp);
          e.fold_add(c, ee, v);
          e.putk(kKeyLp, c);
          e.putk(kKeyLpComp, ee);
        } else {
          e.putk(kKeyLp, b().add(e.getk(kKeyLp), v));
        }
      }
      return true;
    }
    in_mem(x);
    const Value xb = vaddr(e.voff(x));
    std::vector<Value> init{e.getk(kKeyLp)};
    if (comp) init.push_back(e.getk(kKeyLpComp));
    const std::vector<Value> r =
        loop(ci(n), init, [&](Value k, std::vector<Value>& c) {
          const Value v = b().load_idx(Type::F64, xb, k, 3, vt(x));
          if (comp)
            e.fold_add(c[0], c[1], v);
          else
            c[0] = b().add(c[0], v);
        });
    e.putk(kKeyLp, r[0]);
    if (comp) e.putk(kKeyLpComp, r[1]);
    return true;
  }
};

bool Emitter::lower_vec(OpId oi, const Op& op, int /*depth*/) {
  VecGen g{*this};
  switch (op.kind) {
    case OpKind::Gather:
      return g.gather(op);
    case OpKind::ScatterAdd:
      return g.scatter_add(op);
    case OpKind::Concat:
      return g.concat(op);
    case OpKind::Insert:
      return g.insert(op);
    case OpKind::Const:
      return g.constant(op);
    case OpKind::Reshape:
    case OpKind::Broadcast:
      return g.copy_like(op);
    case OpKind::Cast:
      return g.cast(op);
    case OpKind::AdjRead:
      return g.adj_read(op);
    case OpKind::AdjAccum:
      return g.adj_accum(op);
    case OpKind::DotRun:
      return g.dot_run(op);
    case OpKind::Unary:
    case OpKind::Binary:
      return g.elementwise(op);
    case OpKind::Cmp:
      return g.compare(op);
    case OpKind::Select:
      return g.select(op);
    case OpKind::Ternary:
      if ((TernaryOp)op.sub == TernaryOp::LogMix) return g.log_mix(op);
      return g.elementwise(op);
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
      return g.tape_pop(op);
    case OpKind::AdjZero:
      return g.adj_zero_at(op);
    case OpKind::TargetAdd:
      return g.target_add(oi, op);
    case OpKind::CallKernel:
      if (op.sub == (uint16_t)KernelCall::DensityBackwardPop ||
          op.sub == (uint16_t)KernelCall::DensityBackwardRead)
        return g.density_backward(op);
      return false;
    default:
      return false;
  }
}

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_CPPJIT_FRONTEND
