// First-class kDyn container lowering split from stanlir_lower_mir.cpp.
// Included right after stanlir_lower_mir.cpp inside unity_stanlir_build.cpp.
#include "stanlir_lower_mir_internal.hpp"

namespace stanli {
namespace ir {
namespace {

// First-class kDyn container lowering (Option 2 Phase 3)
// ============================================================================

ValueId Lowerer::dyn_dim(const Val& v, uint32_t axis) {
  if (!v.is_dyn()) return axis == 0 ? runtime_rows(v) : runtime_cols(v);
  return b_.dyn_dim(v.v, axis);
}

ValueId Lowerer::dyn_len(const Val& v) {
  if (!v.is_dyn()) return runtime_len(v);
  ValueId n = b_.dyn_dim(v.v, 0);
  for (uint32_t k = 1; k < v.dyn_rank(); ++k)
    n = b_.binary(BinaryOp::IMul, n, b_.dyn_dim(v.v, k));
  return n;
}

ValueId Lowerer::dyn_check_nonneg_dim(ValueId d, const char* label) {
  return reject_if_args_pass(
      b_, b_.cmp(CmpOp::Lt, d, c0()), d, MessageError::Domain,
      {string(label) + " is ", ", but must be >= 0"}, {d}, true);
}

Val Lowerer::make_dyn_val(ValueId v, ViewKind kind, ViewKind leaf, uint8_t rank,
                          bool is_int, size_t n_array_dims) {
  Val out;
  out.v = v;
  out.kind = kind;
  out.leaf = leaf;
  out.is_int = is_int;
  out.set_dyn_rank(rank);
  if (kind == ViewKind::Array)
    out.set_raw_dims(vector<int64_t>(n_array_dims ? n_array_dims : rank, 0));
  return out;
}

Val Lowerer::dyn_alloc_val(ViewKind kind, ViewKind leaf,
                           const vector<ValueId>& dims, bool is_int,
                           DynInitKind init, ValueId fill_scalar,
                           size_t n_array_dims) {
  vector<ValueId> checked;
  checked.reserve(dims.size());
  for (ValueId d : dims)
    checked.push_back(dyn_check_nonneg_dim(d, "container size"));
  const Elem elem = is_int ? Elem::I32 : Elem::F64;
  ValueId fv = fill_scalar;
  if (init == DynInitKind::ScalarFill) {
    if (is_int && m_.type(fv).elem != Elem::I32) fv = to_i32(b_, fv);
    if (!is_int && m_.type(fv).elem != Elem::F64) fv = to_f64(b_, fv);
  }
  const bool matrix_leaf =
      checked.size() >= 2 &&
      (kind == ViewKind::Matrix ||
       (kind == ViewKind::Array && leaf == ViewKind::Matrix));
  const ValueId buf = b_.dyn_alloc(checked, elem, init, fv, matrix_leaf);
  return make_dyn_val(buf, kind, leaf, (uint8_t)checked.size(), is_int,
                      n_array_dims ? n_array_dims : checked.size());
}

Val Lowerer::dyn_convert_elem(const Val& x, bool want_int) {
  if (!x.is_dyn()) {
    Val out = x;
    out.is_int = want_int;
    if (out.scalar() && !out.known)
      out.v = want_int ? to_i32(b_, out.v) : to_f64(b_, out.v);
    return out;
  }
  if (x.is_int == want_int) return x;
  const uint8_t rank = x.dyn_rank();
  vector<ValueId> dims;
  dims.reserve(rank);
  for (uint32_t k = 0; k < rank; ++k) dims.push_back(b_.dyn_dim(x.v, k));
  Val out = dyn_alloc_val(x.kind, x.leaf, dims, want_int, DynInitKind::Zero,
                          ValueId{}, x.raw_dims().size());
  if (rank == 1) {
    out.v = dyn_1d_loop(b_, out.v, dims[0], [&](ValueId i, ValueId acc) {
      const ValueId e = b_.dyn_load(x.v, {i});
      return b_.dyn_store(acc, {i}, want_int ? to_i32(b_, e) : to_f64(b_, e));
    });
  } else if (rank == 2) {
    out.v = dyn_mat_2d_loop(
        b_, out.v, dims[0], dims[1], [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId e = b_.dyn_load(x.v, {i, j});
          return b_.dyn_store(acc, {i, j},
                              want_int ? to_i32(b_, e) : to_f64(b_, e));
        });
  } else if (rank >= 3 && rank <= kMaxDynRank) {
    vector<ValueId> idxs(rank);
    auto rec = [&](auto&& self, uint32_t d, ValueId acc) -> ValueId {
      if (d == rank) {
        const ValueId e = b_.dyn_load(x.v, idxs);
        return b_.dyn_store(acc, idxs,
                            want_int ? to_i32(b_, e) : to_f64(b_, e));
      }
      return dyn_1d_loop(b_, acc, dims[d], [&](ValueId t, ValueId cur) {
        idxs[d] = t;
        return self(self, d + 1, cur);
      });
    };
    out.v = rec(rec, 0, out.v);
  } else {
    refuse("dynamic element conversion unsupported for rank > " +
           to_string(kMaxDynRank));
  }
  return out;
}

Val Lowerer::dyn_filler(const Val& shape) {
  const uint8_t rk = shape.dyn_rank();
  if (rk == 0) refuse("internal: dyn_filler called on static value");
  vector<ValueId> zeros((size_t)rk, c0());
  return dyn_alloc_val(shape.kind, shape.leaf, zeros, shape.is_int,
                       DynInitKind::Zero, ValueId{}, shape.array_depth());
}

Val Lowerer::to_dyn(const Val& x, uint8_t target_rank,
                    optional<Elem> target_elem) {
  const bool want_int = target_elem ? (*target_elem == Elem::I32) : x.is_int;
  if (x.is_dyn()) {
    if (!x.v.valid()) refuse("internal: invalid dynamic value in to_dyn");
    if (target_rank == 0 || x.dyn_rank() == target_rank)
      return dyn_convert_elem(x, want_int);
    refuse("dynamic rank mismatch during conversion");
  }
  if (x.scalar()) refuse("internal: scalar passed to to_dyn");
  // Static container -> kDyn container.
  const uint8_t r = target_rank ? target_rank : natural_dyn_rank(x);
  if (r == 1) {
    const int64_t n = x.static_len();
    const ValueId xv = materialize(x);
    if (!want_int && m_.type(xv).elem == Elem::F64 && m_.type(xv).rank == 1 &&
        n >= 0) {
      const ValueId dv = b_.dyn_materialize(xv, Elem::F64);
      return make_dyn_val(dv, x.kind, x.leaf, 1, false,
                          x.kind == ViewKind::Array ? 1 : 0);
    }
    const ValueId nv = i32_k(b_, n);
    Val out = dyn_alloc_val(x.kind, x.leaf, {nv}, want_int, DynInitKind::Zero,
                            ValueId{}, x.kind == ViewKind::Array ? 1 : 0);
    out.v = dyn_1d_loop(b_, out.v, nv, [&](ValueId i, ValueId acc) {
      const ValueId e = b_.extract(xv, {i});
      return b_.dyn_store(acc, {i}, want_int ? to_i32(b_, e) : e);
    });
    return out;
  }
  if (r == 2 && x.kind == ViewKind::Matrix) {
    const int64_t rr = x.static_rows(), cc = x.static_cols();
    const ValueId xv = materialize(x);
    if (!want_int && m_.type(xv).elem == Elem::F64) {
      const ValueId m2 =
          m_.type(xv).rank == 2
              ? xv
              : b_.reshape(xv, Type::mat((int32_t)rr, (int32_t)cc));
      return make_dyn_val(b_.dyn_materialize(m2, Elem::F64, true),
                          ViewKind::Matrix, ViewKind::Flat, 2, false);
    }
    const ValueId rv = i32_k(b_, rr), cv = i32_k(b_, cc), ld = rv;
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {rv, cv},
                            want_int, DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, rv, cv, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId e = b_.extract(xv, {mat_offset_2d(b_, i, j, ld)});
          return b_.dyn_store(acc, {i, j}, want_int ? to_i32(b_, e) : e);
        });
    return out;
  }
  if (x.kind == ViewKind::Array && r >= 2 && r <= 4) {
    const vector<int64_t>& ds = x.static_dims();
    if (ds.size() != r) refuse("static->dyn array rank mismatch");
    vector<ValueId> dv;
    dv.reserve(r);
    for (int64_t d : ds) dv.push_back(i32_k(b_, d));
    const ValueId xv = materialize(x);
    if (!want_int && m_.type(xv).elem == Elem::F64 && m_.type(xv).rank == r) {
      const bool mat_leaf = x.leaf == ViewKind::Matrix;
      return make_dyn_val(b_.dyn_materialize(xv, Elem::F64, mat_leaf),
                          ViewKind::Array, x.leaf, r, false, r);
    }
    Val out = dyn_alloc_val(ViewKind::Array, x.leaf, dv, want_int,
                            DynInitKind::Zero, ValueId{}, r);
    if (r == 2) {
      const ValueId d1 = dv[1];
      out.v = dyn_mat_2d_loop(
          b_, out.v, dv[0], dv[1], [&](ValueId i, ValueId j, ValueId acc) {
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, i, d1), j);
            const ValueId e = b_.extract(xv, {off});
            return b_.dyn_store(acc, {i, j}, want_int ? to_i32(b_, e) : e);
          });
      return out;
    }
    const ValueId d0 = dv[0], d1 = dv[1], d2 = dv[2];
    const ValueId d3 = r == 4 ? dv[3] : c1();
    out.v = dyn_1d_loop(b_, out.v, d0, [&](ValueId i0, ValueId a0) {
      return dyn_1d_loop(b_, a0, d1, [&](ValueId i1, ValueId a1) {
        return dyn_1d_loop(b_, a1, d2, [&](ValueId i2, ValueId a2) {
          const bool mat_leaf = x.leaf == ViewKind::Matrix;
          if (r == 3) {
            const ValueId off =
                mat_leaf
                    ? i32_add(
                          b_,
                          b_.binary(BinaryOp::IMul, i0,
                                    b_.binary(BinaryOp::IMul, d1, d2)),
                          i32_add(b_, i1, b_.binary(BinaryOp::IMul, i2, d1)))
                    : i32_add(b_,
                              b_.binary(
                                  BinaryOp::IMul,
                                  i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1),
                                          i1),
                                  d2),
                              i2);
            const ValueId e = b_.extract(xv, {off});
            return b_.dyn_store(a2, {i0, i1, i2}, want_int ? to_i32(b_, e) : e);
          }
          return dyn_1d_loop(b_, a2, d3, [&](ValueId i3, ValueId a3) {
            const ValueId o01 =
                i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1), i1);
            const ValueId off =
                mat_leaf
                    ? i32_add(
                          b_,
                          b_.binary(BinaryOp::IMul, o01,
                                    b_.binary(BinaryOp::IMul, d2, d3)),
                          i32_add(b_, i2, b_.binary(BinaryOp::IMul, i3, d2)))
                    : i32_add(
                          b_,
                          b_.binary(
                              BinaryOp::IMul,
                              i32_add(b_, b_.binary(BinaryOp::IMul, o01, d2),
                                      i2),
                              d3),
                          i3);
            const ValueId e = b_.extract(xv, {off});
            return b_.dyn_store(a3, {i0, i1, i2, i3},
                                want_int ? to_i32(b_, e) : e);
          });
        });
      });
    });
    return out;
  }
  refuse("unsupported static->dyn conversion");
}

void Lowerer::check_dyn_shape_eq(const Val& a, const Val& b,
                                 const string& msg) {
  auto logical_dims = [&](const Val& v) -> vector<ValueId> {
    if (v.is_dyn()) {
      vector<ValueId> ds;
      const uint8_t rk = v.dyn_rank();
      ds.reserve(rk);
      for (uint32_t k = 0; k < rk; ++k) ds.push_back(b_.dyn_dim(v.v, k));
      return ds;
    }
    if (v.kind == ViewKind::Matrix) return {runtime_rows(v), runtime_cols(v)};
    if (v.kind == ViewKind::Array && v.static_dims().size() >= 2) {
      vector<ValueId> ds;
      for (int64_t d : v.static_dims()) ds.push_back(i32_k(b_, d));
      return ds;
    }
    return {runtime_len(v)};
  };
  const vector<ValueId> da = logical_dims(a);
  const vector<ValueId> db = logical_dims(b);
  if (da.size() != db.size()) {
    emit_reject(b_, MessageError::InvalidArgument, {msg});
    return;
  }
  for (size_t k = 0; k < da.size(); ++k) {
    reject_if_args(b_, b_.cmp(CmpOp::Ne, da[k], db[k]),
                   MessageError::InvalidArgument, {msg});
  }
}

Val Lowerer::dyn_narrow_to_static(const Val& src, const Val& target_shape,
                                  const string& lhs) {
  if (!src.is_dyn()) return src;
  const string msg = "assign: " + lhs + " size mismatch";
  if (target_shape.kind == ViewKind::Matrix) {
    if (src.kind != ViewKind::Matrix || src.dyn_rank() != 2) {
      emit_reject(b_, MessageError::InvalidArgument, {msg});
      return target_shape;
    }
    const int64_t r = target_shape.static_rows(),
                  c = target_shape.static_cols();
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or,
                  b_.cmp(CmpOp::Ne, b_.dyn_dim(src.v, 0), i32_k(b_, r)),
                  b_.cmp(CmpOp::Ne, b_.dyn_dim(src.v, 1), i32_k(b_, c))),
        MessageError::InvalidArgument, {msg});
    if (r * c == 0) return as_known_empty(target_shape);
    const ValueId m2 =
        b_.dyn_narrow_to_static(src.v, Type::mat((int32_t)r, (int32_t)c));
    return with_value(target_shape,
                      b_.reshape(m2, Type::vec((int32_t)(r * c))));
  }
  if (target_shape.kind == ViewKind::Array &&
      target_shape.static_dims().size() >= 2) {
    const vector<int64_t>& ds = target_shape.static_dims();
    if (src.dyn_rank() != ds.size()) {
      emit_reject(b_, MessageError::InvalidArgument, {msg});
      return target_shape;
    }
    for (size_t k = 0; k < ds.size(); ++k)
      reject_if_args(
          b_,
          b_.cmp(CmpOp::Ne, b_.dyn_dim(src.v, (uint32_t)k), i32_k(b_, ds[k])),
          MessageError::InvalidArgument, {msg});
    const int64_t total = target_shape.static_len();
    if (total == 0) return as_known_empty(target_shape);
    ValueId acc = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)total));
    const ValueId d0 = i32_k(b_, ds[0]), d1 = i32_k(b_, ds[1]);
    if (ds.size() == 2) {
      acc = dyn_mat_2d_loop(
          b_, acc, d0, d1, [&](ValueId i, ValueId j, ValueId cur) {
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, i, d1), j);
            ValueId e = b_.dyn_load(src.v, {i, j});
            if (src.is_int) e = to_f64(b_, e);
            return b_.insert(cur, {off}, e);
          });
      return with_value(target_shape, acc);
    }
    const ValueId d2 = i32_k(b_, ds[2]);
    const ValueId d3 = ds.size() == 4 ? i32_k(b_, ds[3]) : c1();
    acc = dyn_1d_loop(b_, acc, d0, [&](ValueId i0, ValueId a0) {
      return dyn_1d_loop(b_, a0, d1, [&](ValueId i1, ValueId a1) {
        return dyn_1d_loop(b_, a1, d2, [&](ValueId i2, ValueId a2) {
          const bool mat_leaf =
              src.leaf == ViewKind::Matrix || m_.type(src.v).has(kMatrixLeaf);
          if (ds.size() == 3) {
            const ValueId off =
                mat_leaf
                    ? i32_add(
                          b_,
                          b_.binary(BinaryOp::IMul, i0,
                                    b_.binary(BinaryOp::IMul, d1, d2)),
                          i32_add(b_, i1, b_.binary(BinaryOp::IMul, i2, d1)))
                    : i32_add(b_,
                              b_.binary(
                                  BinaryOp::IMul,
                                  i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1),
                                          i1),
                                  d2),
                              i2);
            ValueId e = b_.dyn_load(src.v, {i0, i1, i2});
            if (src.is_int) e = to_f64(b_, e);
            return b_.insert(a2, {off}, e);
          }
          return dyn_1d_loop(b_, a2, d3, [&](ValueId i3, ValueId a3) {
            const ValueId o01 =
                i32_add(b_, b_.binary(BinaryOp::IMul, i0, d1), i1);
            const ValueId off =
                mat_leaf
                    ? i32_add(
                          b_,
                          b_.binary(BinaryOp::IMul, o01,
                                    b_.binary(BinaryOp::IMul, d2, d3)),
                          i32_add(b_, i2, b_.binary(BinaryOp::IMul, i3, d2)))
                    : i32_add(
                          b_,
                          b_.binary(
                              BinaryOp::IMul,
                              i32_add(b_, b_.binary(BinaryOp::IMul, o01, d2),
                                      i2),
                              d3),
                          i3);
            ValueId e = b_.dyn_load(src.v, {i0, i1, i2, i3});
            if (src.is_int) e = to_f64(b_, e);
            return b_.insert(a3, {off}, e);
          });
        });
      });
    });
    return with_value(target_shape, acc);
  }
  const int64_t len = target_shape.static_len();
  const ValueId src_len = b_.dyn_dim(src.v, 0);
  const string display_lhs = assign_display_name(lhs);
  if (target_shape.kind == ViewKind::Array) {
    reject_if_args(b_, b_.cmp(CmpOp::Ne, src_len, i32_k(b_, len)),
                   MessageError::InvalidArgument,
                   {"assign array size: assigning variable " + display_lhs +
                        " (" + std::to_string(len) + ") and right hand side (",
                    ") must match in size"},
                   {src_len});
  } else if (target_shape.kind == ViewKind::Vector) {
    reject_if_args(
        b_, b_.cmp(CmpOp::Ne, src_len, i32_k(b_, len)),
        MessageError::InvalidArgument,
        {"vector assign rows: assigning variable " + display_lhs + " (" +
             std::to_string(len) + ") and right hand side rows (",
         ") must match in size"},
        {src_len});
  } else {
    reject_if_args(b_, b_.cmp(CmpOp::Ne, src_len, i32_k(b_, len)),
                   MessageError::InvalidArgument, {msg});
  }
  if (len == 0) return as_known_empty(target_shape);
  if (!src.is_int && !target_shape.is_int) {
    return with_value(target_shape,
                      b_.dyn_narrow_to_static(src.v, Type::vec((int32_t)len)));
  }
  ValueId acc = b_.broadcast(b_.constant(0.0), Type::vec((int32_t)len));
  const ValueId n = i32_k(b_, len);
  acc = dyn_1d_loop(b_, acc, n, [&](ValueId i, ValueId cur) {
    ValueId e = b_.dyn_load(src.v, {i});
    if (m_.type(e).elem == Elem::I32) e = to_f64(b_, e);
    return b_.insert(cur, {i}, e);
  });
  return with_value(target_shape, acc);
}

Val Lowerer::assign_dyn_whole(const Val& base, const Val& rhs,
                              const string& lhs) {
  const string msg = "assign: " + lhs + " size mismatch";
  check_dyn_shape_eq(base, rhs, msg);
  Val out = to_dyn(rhs, base.dyn_rank(), base.is_int ? Elem::I32 : Elem::F64);
  out.kind = base.kind;
  out.leaf = base.leaf;
  out.is_int = base.is_int;
  out.set_dyn_rank(base.dyn_rank());
  if (base.kind == ViewKind::Array) out.set_raw_dims(base.raw_dims());
  return out;
}

Val Lowerer::dyn_range_idx0_buf(ValueId lo0, ValueId len) {
  Val idx = dyn_alloc_val(ViewKind::Array, ViewKind::Flat, {len}, true,
                          DynInitKind::Zero, ValueId{}, 1);
  idx.v = dyn_1d_loop(b_, idx.v, len, [&](ValueId k, ValueId acc) {
    return b_.dyn_store(acc, {k}, i32_add(b_, lo0, k));
  });
  return idx;
}

Val Lowerer::dyn_eval_idx_vec0(const Val& idx_val, ValueId ext,
                               const char* label) {
  if (!idx_val.is_int || idx_val.kind != ViewKind::Array ||
      idx_val.array_depth() != 1)
    refuse("multi-index must be a 1D integer array");
  const ValueId n = runtime_len(idx_val);
  Val out = dyn_alloc_val(ViewKind::Array, ViewKind::Flat, {n}, true,
                          DynInitKind::Zero, ValueId{}, 1);
  const ValueId iv = idx_val.is_dyn() ? idx_val.v : materialize(idx_val);
  out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId k, ValueId acc) {
    const ValueId raw = idx_val.is_dyn() ? b_.dyn_load(iv, {k})
                                         : to_i32(b_, b_.extract(iv, {k}));
    const ValueId checked1 = check_idx_1_to(b_, raw, ext, label);
    return b_.dyn_store(acc, {k}, i32_sub1(b_, checked1));
  });
  return out;
}

Val Lowerer::dyn_eval_axis_idx0(const Expr& ax, ValueId ext,
                                const char* lbl_single, const char* lbl_min,
                                const char* lbl_max) {
  if (ax.kind == Expr::IndexAll) return dyn_range_idx0_buf(c0(), ext);
  if (ax.kind == Expr::IndexBetween && ax.args.size() == 2) {
    const Val lo_v = expr(ax.args[0]);
    const Val hi_v = expr(ax.args[1]);
    if (!is_int_scalar(lo_v) || !is_int_scalar(hi_v))
      refuse("range bounds must be integers");
    const auto [lo_c, hi_c] = check_range_1_to(
        b_, materialize(lo_v), materialize(hi_v), ext, lbl_min, lbl_max);
    const ValueId len = i32_range_len(b_, lo_c, hi_c);
    const ValueId lo0 =
        b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
    return dyn_range_idx0_buf(lo0, len);
  }
  if (ax.kind == Expr::IndexUpfrom && ax.args.size() == 1) {
    const Val lo_v = expr(ax.args[0]);
    if (!is_int_scalar(lo_v)) refuse("range bound must be an integer");
    const auto [lo_c, hi_c] =
        check_range_1_to(b_, materialize(lo_v), ext, ext, lbl_min, lbl_max);
    const ValueId len = i32_range_len(b_, lo_c, hi_c);
    const ValueId lo0 =
        b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
    return dyn_range_idx0_buf(lo0, len);
  }
  if (ax.kind == Expr::IndexMulti && ax.args.size() == 1) {
    const Val iv = expr(ax.args[0]);
    return dyn_eval_idx_vec0(iv, ext, lbl_single);
  }
  refuse("unsupported dynamic index expression");
}

bool Lowerer::any_arg_may_contain_dyn(const Expr& e, bool include_1d_slices) {
  for (const Expr& a : e.args)
    if (may_contain_dyn(a, include_1d_slices)) return true;
  return false;
}

bool Lowerer::is_pure_static_known_int(const Expr& ex, int depth) {
  if (depth > 8) return false;
  if (ex.kind == Expr::LitInt) return true;
  if (ex.kind == Expr::Var) {
    const Binding* b = lookup(ex.name);
    return b && b->val.scalar() && b->val.is_int && b->val.known;
  }
  if (ex.kind == Expr::Indexed && !ex.args.empty() &&
      ex.args[0].kind == Expr::Var) {
    Binding* b = find_local(ex.args[0].name);
    const Val* ev = (b && b->val.known && b->val.is_int)
                        ? &b->val
                        : lookup_extern_int_array(ex.args[0], b);
    if (!ev || !ev->known || !ev->is_int) return false;
    for (size_t k = 1; k < ex.args.size(); ++k) {
      if (ex.args[k].kind != Expr::IndexSingle || ex.args[k].args.size() != 1 ||
          !is_pure_static_known_int(ex.args[k].args[0], depth + 1))
        return false;
    }
    return true;
  }
  if (ex.kind == Expr::FunApp && ex.fn_lib == Expr::Lib::StanLib &&
      !ex.args.empty()) {
    if (ex.name == "Plus__" || ex.name == "Minus__" || ex.name == "Times__" ||
        ex.name == "PMinus__" || ex.name == "PPlus__" ||
        ex.name == "IntDivide__" || ex.name == "min" || ex.name == "max") {
      for (const Expr& sub : ex.args)
        if (!is_pure_static_known_int(sub, depth + 1)) return false;
      return true;
    }
    if (ex.args.size() == 1 &&
        (ex.name == "rows" || ex.name == "cols" || ex.name == "size" ||
         ex.name == "num_elements")) {
      const Expr& a0 = ex.args[0];
      if (a0.kind == Expr::Var) {
        if (const Binding* b = find_local(a0.name))
          return !b->val.is_dyn() && !b->val.scalar();
      }
      return false;
    }
    if (ex.args.size() == 1 && ex.name == "sum" &&
        ex.args[0].kind == Expr::Var) {
      Binding* b = find_local(ex.args[0].name);
      const Val* ev = (b && b->val.known && b->val.is_int)
                          ? &b->val
                          : lookup_extern_int_array(ex.args[0], b);
      return ev && ev->known && ev->is_int;
    }
  }
  return false;
}

bool Lowerer::may_contain_dyn(const Expr& a, bool include_1d_slices,
                              int depth) {
  if (depth > 8 || mir::language_scalar(a)) return false;
  const auto is_known_int = [&](const Expr& ex) {
    return is_pure_static_known_int(ex);
  };
  if (a.kind == Expr::Var)
    if (const Binding* b = lookup(a.name)) return b->val.is_dyn();
  if (a.kind == Expr::Indexed && !a.args.empty()) {
    if (a.args[0].kind == Expr::Var)
      if (const Binding* b = lookup(a.args[0].name); b && b->val.is_dyn())
        return true;
    for (size_t k = 1; k < a.args.size(); ++k) {
      const Expr& ix = a.args[k];
      if (ix.kind == Expr::IndexMulti) return true;
      if (include_1d_slices ||
          (a.args.size() == 3 &&
           a.args[0].unsized.leaf == UnsizedLeaf::Matrix)) {
        if (ix.kind == Expr::IndexBetween && ix.args.size() == 2) {
          if (!is_known_int(ix.args[0]) || !is_known_int(ix.args[1]))
            return true;
        } else if (ix.kind == Expr::IndexUpfrom && ix.args.size() == 1 &&
                   !is_known_int(ix.args[0])) {
          return true;
        }
      }
    }
    return may_contain_dyn(a.args[0], include_1d_slices, depth + 1);
  }
  if (a.kind == Expr::FunApp || a.kind == Expr::TernaryIf) {
    if (a.kind == Expr::FunApp && a.fn_lib == Expr::Lib::StanLib &&
        !a.args.empty()) {
      if (const BuiltinSpec* sl = shaped_builtin_spec(
              a.name, a.args.size(), BuiltinShapePolicy::SliceView)) {
        if (sl->slice == BuiltinSlice::RepVector ||
            sl->slice == BuiltinSlice::RepRowVector ||
            sl->slice == BuiltinSlice::RepMatrix ||
            sl->slice == BuiltinSlice::RepArray ||
            (include_1d_slices && (sl->slice == BuiltinSlice::Head ||
                                   sl->slice == BuiltinSlice::Tail ||
                                   sl->slice == BuiltinSlice::Segment))) {
          for (size_t k = 1; k < a.args.size(); ++k)
            if (!is_known_int(a.args[k])) return true;
        }
      }
      if (const BuiltinSpec* ctor = shaped_builtin_spec(
              a.name, a.args.size(), BuiltinShapePolicy::Constructor)) {
        if ((ctor->constructor == BuiltinConstructor::Zeros ||
             ctor->constructor == BuiltinConstructor::Ones) &&
            a.args.size() == 1 &&
            (ctor->constructor_container == FunctionContainerKind::Vector ||
             ctor->constructor_container == FunctionContainerKind::RowVector ||
             ctor->constructor_container == FunctionContainerKind::Array) &&
            !is_known_int(a.args[0]))
          return true;
      }
    }
    if (a.kind == Expr::FunApp && a.fn_lib == Expr::Lib::UserDefined &&
        !mir::language_scalar(a))
      return true;
    for (const Expr& sub : a.args)
      if (may_contain_dyn(sub, include_1d_slices, depth + 1)) return true;
  }
  return false;
}

vector<Val> Lowerer::eval_args_checked_dyn(const Expr& e, bool* any_dyn) {
  vector<Val> args;
  args.reserve(e.args.size());
  *any_dyn = false;
  for (const Expr& a : e.args) {
    Val v = expr(a);
    if (v.is_dyn()) *any_dyn = true;
    args.push_back(std::move(v));
  }
  return args;
}

bool Lowerer::try_dyn_declare(const Stmt& s) {
  if (in_prepare_data_) return false;
  if (should_prefer_unroll(UnrollSite::DynDeclare)) return false;
  const mir::SizedType& type = s.decl_type;
  const bool is_vec = type.base == "SVector" || type.base == "SRowVector";
  const bool is_mat = type.base == "SMatrix";
  const bool is_arr = type.base == "SArray";
  if (!is_vec && !is_mat && !is_arr) return false;
  const ViewKind leaf = is_arr ? leaf_of_base(type.elem_base) : ViewKind::Flat;
  if (type.dims.empty()) return false;
  if (std::all_of(type.dims.begin(), type.dims.end(),
                  [&](const Expr& d) { return is_pure_static_known_int(d); }))
    return false;
  OpenSnapshot snap{*this, nullptr};
  snap.at = std::make_unique<LoopSnapshot>(take_snapshot());
  ++open_snapshots_;
  vector<ValueId> dims;
  dims.reserve(type.dims.size());
  bool any_runtime = false;
  for (const Expr& d : type.dims) {
    const Val dv = eval_extent_int(d);
    if (!is_int_scalar(dv)) {
      restore_snapshot(*snap.at);
      return false;
    }
    if (dv.known) {
      const int64_t kv = (int64_t)dv.kv[0];
      if (kv < 0)
        emit_reject(b_, MessageError::Domain,
                    {"container size is ", ", but must be >= 0"});
      dims.push_back(i32_k(b_, std::max<int64_t>(0, kv)));
    } else {
      dims.push_back(materialize(dv));
      any_runtime = true;
    }
  }
  if (!any_runtime) {
    restore_snapshot(*snap.at);
    return false;
  }
  if (type.dims.size() > kMaxDynRank) {
    restore_snapshot(*snap.at);
    refuse("dynamic container rank > " + to_string(kMaxDynRank) +
           " is not supported");
  }
  const ViewKind kind = is_mat   ? ViewKind::Matrix
                        : is_arr ? ViewKind::Array
                                 : leaf_of_base(type.base);
  const bool is_int = is_arr && type.elem_base == "SInt";
  // If a compile-time upper bound exists and the caller requested unrolling
  // via legacy switch, still emit first-class kDyn with exact sentinels.
  const DynInitKind init =
      is_int ? DynInitKind::SentinelIntMin : DynInitKind::SentinelNaN;
  Val v = dyn_alloc_val(kind, leaf, dims, is_int, init, ValueId{},
                        is_arr ? dims.size() : 0);
  const bool var_type =
      !s.decl_data_only && frame().locals && !opts.in_write_array && !v.is_int;
  if (s.has_init && s.init.kind != Expr::Unsupported) {
    Val init_v = expr(s.init);
    if (!is_int) init_v = to_real(init_v);
    if (init_v.scalar() || init_v.is_int != is_int)
      refuse_cat("initializer of ", s.decl_id, " does not match its type");
    v = assign_dyn_whole(v, init_v, s.decl_id);
  }
  bind(s.decl_id, v, var_type);
  return true;
}

optional<Val> Lowerer::try_dyn_indexed(const Val& base, const vector<Expr>& idx,
                                       bool base_data_only) {
  if (base.scalar() || idx.empty()) return nullopt;
  const bool is_1d = is_1d_container(base);
  const bool is_mat = base.kind == ViewKind::Matrix;
  const bool is_nd_arr = base.kind == ViewKind::Array &&
                         ((base.is_dyn() && base.dyn_rank() >= 2) ||
                          (!base.is_dyn() && base.raw_dims().size() >= 2));

  auto is_static_known_int = [&](auto&&, const Expr& ex, int depth) -> bool {
    return is_pure_static_known_int(ex, depth);
  };
  bool has_multi = false;
  bool has_rt_range = false;
  for (const Expr& ix : idx) {
    if (ix.kind == Expr::IndexMulti) {
      has_multi = true;
    } else if (ix.kind == Expr::IndexBetween && ix.args.size() == 2) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0) ||
          !is_static_known_int(is_static_known_int, ix.args[1], 0))
        has_rt_range = true;
    } else if (ix.kind == Expr::IndexUpfrom && ix.args.size() == 1) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0))
        has_rt_range = true;
    }
  }
  if (!base.is_dyn() && !has_multi && !has_rt_range) return nullopt;
  if (in_prepare_data_ && !base.is_dyn()) return nullopt;
  if (!base.is_dyn() && should_prefer_unroll(UnrollSite::DynSlice))
    return nullopt;
  if (!base.is_dyn() && base_data_only && !unroll_.in_rolled_loop() &&
      !int_loops_.empty() && unroll_loops_ && refusal_catchers_ == 0 &&
      !unroll_loops_->count(int_loops_.back())) {
    bool all_data_only = true;
    for (const Expr& ix : idx)
      for (const Expr& sub : ix.args)
        if (!sub.data_only) all_data_only = false;
    if (all_data_only)
      refuse_unknown_int(
          "a data-only slice bound depends on a rolled integer loop");
  }
  // Static base with multi-index where index itself is statically known:
  // still fine to route through DynGather ONLY if the index is dynamic/bounded;
  // keep pure static multi-index on static path for zero regression.
  if (!base.is_dyn() && has_multi && !has_rt_range) {
    bool idx_dyn = false;
    for (const Expr& ix : idx) {
      if (ix.kind == Expr::IndexMulti && !ix.args.empty() &&
          may_contain_dyn(ix.args[0], true))
        idx_dyn = true;
    }
    if (!idx_dyn) return nullopt;
  }

  // Array-of-container with leading IndexSingle (e.g. xs[g][keep[1:nk]]):
  // peel one outer dimension via a zero-padding DynView slice, then recurse.
  if (base.kind == ViewKind::Array && base.leaf != ViewKind::Flat &&
      idx.size() >= 2 && idx[0].kind == Expr::IndexSingle && !base.is_dyn()) {
    const vector<int64_t>& ds = base.static_dims();
    const size_t ad = base.array_depth();
    if (ad >= 1 && ds.size() > ad) {
      const Val iv = expr(idx[0].args[0]);
      if (!is_int_scalar(iv)) refuse("array index must be an integer");
      const ValueId c_i = check_idx_1_to(b_, materialize(iv), i32_k(b_, ds[0]),
                                         "array[uni] indexing");
      int64_t stride = 1;
      for (size_t k = 1; k < ds.size(); ++k) stride *= ds[k];
      const ValueId lo0 =
          b_.binary(BinaryOp::IMul, i32_sub1(b_, c_i), i32_k(b_, stride));
      const ValueId len0 = i32_k(b_, stride);
      const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
      Val elem_v;
      if (ad == 1 && base.leaf == ViewKind::Matrix) {
        const ValueId nr = i32_k(b_, ds[1]), nc = i32_k(b_, ds[2]);
        const ValueId bv = materialize(base);
        Val mv = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {nr, nc},
                               base.is_int, DynInitKind::Zero);
        mv.v = dyn_mat_2d_loop(
            b_, mv.v, nr, nc, [&](ValueId i, ValueId j, ValueId acc) {
              const ValueId off = i32_add(b_, lo0, mat_offset_2d(b_, i, j, nr));
              ValueId e0 = b_.extract(bv, {off});
              if (base.is_int && m_.type(e0).elem != Elem::I32)
                e0 = to_i32(b_, e0);
              return b_.dyn_store(acc, {i, j}, e0);
            });
        elem_v = mv;
      } else if (ad == 1) {
        const ValueId vv = b_.dyn_view(materialize(base), lo0, len0, elem);
        elem_v = make_dyn_val(vv, base.leaf, ViewKind::Flat, 1, base.is_int);
      } else {
        const ValueId vv = b_.dyn_view(materialize(base), lo0, len0, elem);
        elem_v = make_dyn_val(vv, ViewKind::Array, base.leaf, 1, base.is_int,
                              ds.size() - 1);
      }
      const vector<Expr> rest(idx.begin() + 1, idx.end());
      if (optional<Val> sub = try_dyn_indexed(elem_v, rest)) return *sub;
      return elem_v;
    }
  }
  // Dynamic rectangular array (flat rank >= 2 or nested): peel leading
  // outer indices via contiguous DynView preserving kMatrixLeaf for matrix
  // leaves.
  if (base.is_dyn() && base.kind == ViewKind::Array && base.dyn_rank() >= 2 &&
      !idx.empty()) {
    const uint8_t rk = base.dyn_rank();
    const size_t lr = leaf_rank(base.leaf);
    if (rk > lr) {
      const size_t ad = rk - lr;
      const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
      const bool mat_leaf = base.leaf == ViewKind::Matrix;
      if (idx[0].kind == Expr::IndexSingle) {
        const Val iv = expr(idx[0].args[0]);
        if (!is_int_scalar(iv)) refuse("array index must be an integer");
        const ValueId ext0 = b_.dyn_dim(base.v, 0);
        const ValueId c_i =
            check_idx_1_to(b_, materialize(iv), ext0, "array[uni] indexing");
        vector<ValueId> elem_dims;
        elem_dims.reserve(rk - 1);
        ValueId stride = c1();
        for (uint32_t d = 1; d < rk; ++d) {
          const ValueId dd = b_.dyn_dim(base.v, d);
          elem_dims.push_back(dd);
          stride = b_.binary(BinaryOp::IMul, stride, dd);
        }
        const ValueId lo0 =
            b_.binary(BinaryOp::IMul, i32_sub1(b_, c_i), stride);
        const ViewKind ekind = (base.leaf == ViewKind::Flat || ad > 1)
                                   ? ViewKind::Array
                                   : base.leaf;
        const ViewKind eleaf = (base.leaf == ViewKind::Flat || ad == 1)
                                   ? ViewKind::Flat
                                   : base.leaf;
        const ValueId vv = elem_dims.size() == 1
                               ? b_.dyn_view(base.v, lo0, stride, elem)
                               : b_.dyn_view_nd(base.v, lo0, stride, elem_dims,
                                                elem, mat_leaf);
        Val elem_v = make_dyn_val(
            vv, ekind, eleaf, static_cast<uint8_t>(elem_dims.size()),
            base.is_int, ekind == ViewKind::Array ? elem_dims.size() : 0);
        if (idx.size() == 1) return elem_v;
        const vector<Expr> rest(idx.begin() + 1, idx.end());
        if (optional<Val> sub = try_dyn_indexed(elem_v, rest)) return *sub;
        return elem_v;
      }
      // Contiguous leading outer range slice (arr[lo:hi], arr[lo:], arr[:]).
      const bool rest_all =
          std::all_of(idx.begin() + 1, idx.end(),
                      [](const Expr& ax) { return ax.kind == Expr::IndexAll; });
      if (rest_all &&
          (idx[0].kind == Expr::IndexAll ||
           (idx[0].kind == Expr::IndexBetween && idx[0].args.size() == 2) ||
           (idx[0].kind == Expr::IndexUpfrom && idx[0].args.size() == 1))) {
        if (idx[0].kind == Expr::IndexAll) return base;
        const ValueId ext0 = b_.dyn_dim(base.v, 0);
        ValueId lo_c, hi_c;
        if (idx[0].kind == Expr::IndexBetween) {
          const Val lo_v = expr(idx[0].args[0]);
          const Val hi_v = expr(idx[0].args[1]);
          if (!is_int_scalar(lo_v) || !is_int_scalar(hi_v))
            refuse("range bounds must be integers");
          std::tie(lo_c, hi_c) = check_range_1_to(
              b_, materialize(lo_v), materialize(hi_v), ext0,
              "array[min_max] min indexing", "array[min_max] max indexing");
        } else {
          const Val lo_v = expr(idx[0].args[0]);
          if (!is_int_scalar(lo_v)) refuse("range bound must be an integer");
          std::tie(lo_c, hi_c) = check_range_1_to(
              b_, materialize(lo_v), ext0, ext0, "array[min_max] min indexing",
              "array[min_max] max indexing");
        }
        const ValueId cnt = i32_range_len(b_, lo_c, hi_c);
        vector<ValueId> out_dims;
        out_dims.reserve(rk);
        out_dims.push_back(cnt);
        ValueId inner_stride = c1();
        for (uint32_t d = 1; d < rk; ++d) {
          const ValueId dd = b_.dyn_dim(base.v, d);
          out_dims.push_back(dd);
          inner_stride = b_.binary(BinaryOp::IMul, inner_stride, dd);
        }
        const ValueId lo_elem = b_.select(
            b_.cmp(CmpOp::Gt, cnt, c0()),
            b_.binary(BinaryOp::IMul, i32_sub1(b_, lo_c), inner_stride), c0());
        const ValueId len_elem = b_.binary(BinaryOp::IMul, cnt, inner_stride);
        const ValueId vv =
            b_.dyn_view_nd(base.v, lo_elem, len_elem, out_dims, elem, mat_leaf);
        return make_dyn_val(vv, ViewKind::Array, base.leaf, rk, base.is_int,
                            rk);
      }
    }
  }
  // 1D container (vector / row_vector / 1D array)
  if (is_1d && idx.size() == 1) {
    const ValueId ext = runtime_len(base);
    if (idx[0].kind == Expr::IndexAll) return to_dyn(base, 1);
    if (idx[0].kind == Expr::IndexSingle) {
      const Val iv = expr(idx[0].args[0]);
      if (!is_int_scalar(iv)) refuse("index must be an integer");
      const ValueId c_i =
          check_idx_1_to(b_, materialize(iv), ext, "vector[uni] indexing");
      const ValueId i0 = i32_sub1(b_, c_i);
      const Val db = to_dyn(base, 1);
      Val out;
      out.is_int = base.is_int;
      out.v = b_.dyn_load(db.v, {i0});
      return out;
    }
    if (idx[0].kind == Expr::IndexBetween && idx[0].args.size() == 2) {
      if (!base.is_dyn() &&
          is_fixed_width_affine_bounds_pure(idx[0].args[0], idx[0].args[1],
                                            base.static_len()))
        return nullopt;
      const Val lo_v = expr(idx[0].args[0]);
      const Val hi_v = expr(idx[0].args[1]);
      if (!is_int_scalar(lo_v) || !is_int_scalar(hi_v))
        refuse("range bounds must be integers");
      const auto [lo_c, hi_c] = check_range_1_to(
          b_, materialize(lo_v), materialize(hi_v), ext,
          "vector[min_max] min indexing", "vector[min_max] max indexing");
      const ValueId len = i32_range_len(b_, lo_c, hi_c);
      const ValueId lo0 =
          b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
      const ValueId bv = base.is_dyn() ? base.v : materialize(base);
      const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
      if (base.is_int && !base.is_dyn()) {
        const Val db = to_dyn(base, 1, Elem::I32);
        return make_dyn_val(b_.dyn_view(db.v, lo0, len, Elem::I32), base.kind,
                            ViewKind::Flat, 1, true,
                            base.kind == ViewKind::Array ? 1 : 0);
      }
      return make_dyn_val(b_.dyn_view(bv, lo0, len, elem), base.kind,
                          ViewKind::Flat, 1, base.is_int,
                          base.kind == ViewKind::Array ? 1 : 0);
    }
    if (idx[0].kind == Expr::IndexUpfrom && idx[0].args.size() == 1) {
      const Val lo_v = expr(idx[0].args[0]);
      if (!is_int_scalar(lo_v)) refuse("range bound must be an integer");
      const auto [lo_c, hi_c] = check_range_1_to(
          b_, materialize(lo_v), ext, ext, "vector[min_max] min indexing",
          "vector[min_max] max indexing");
      const ValueId len = i32_range_len(b_, lo_c, hi_c);
      const ValueId lo0 =
          b_.select(b_.cmp(CmpOp::Gt, len, c0()), i32_sub1(b_, lo_c), c0());
      const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
      const ValueId bv = (base.is_int && !base.is_dyn())
                             ? to_dyn(base, 1, Elem::I32).v
                             : (base.is_dyn() ? base.v : materialize(base));
      return make_dyn_val(b_.dyn_view(bv, lo0, len, elem), base.kind,
                          ViewKind::Flat, 1, base.is_int,
                          base.kind == ViewKind::Array ? 1 : 0);
    }
    if (idx[0].kind == Expr::IndexMulti && idx[0].args.size() == 1) {
      const Val iv = expr(idx[0].args[0]);
      if (!base.is_dyn() && !iv.is_dyn() && idx[0].args[0].data_only)
        return nullopt;
      const Val idx0 = dyn_eval_idx_vec0(iv, ext, "vector[multi] indexing");
      ValueId bv = (base.is_int && !base.is_dyn())
                       ? to_dyn(base, 1, Elem::I32).v
                       : (base.is_dyn() ? base.v : materialize(base));
      if (m_.type(bv).rank < 1)
        bv = to_dyn(base, 1, base.is_int ? Elem::I32 : Elem::F64).v;
      return make_dyn_val(b_.dyn_gather(bv, idx0.v), base.kind, ViewKind::Flat,
                          1, base.is_int, base.kind == ViewKind::Array ? 1 : 0);
    }
  }

  // 2D Matrix indexing
  if (is_mat && idx.size() <= 2) {
    const Val db = to_dyn(base, 2, Elem::F64);
    const ValueId rr = b_.dyn_dim(db.v, 0);
    const ValueId cc = b_.dyn_dim(db.v, 1);
    if (idx.size() == 2 && idx[0].kind == Expr::IndexSingle &&
        idx[1].kind == Expr::IndexSingle) {
      const Val rv = expr(idx[0].args[0]), cv = expr(idx[1].args[0]);
      if (!is_int_scalar(rv) || !is_int_scalar(cv))
        refuse("matrix indices must be integers");
      const ValueId ri =
          i32_sub1(b_, check_idx_1_to(b_, materialize(rv), rr,
                                      "matrix[uni,uni] row indexing"));
      const ValueId ci =
          i32_sub1(b_, check_idx_1_to(b_, materialize(cv), cc,
                                      "matrix[uni,uni] column indexing"));
      return make_val(b_.dyn_load(db.v, {ri, ci}));
    }
    if (idx[0].kind == Expr::IndexSingle &&
        (idx.size() == 1 || idx[1].kind != Expr::IndexSingle)) {
      const Val rv = expr(idx[0].args[0]);
      if (!is_int_scalar(rv)) refuse("matrix row index must be integer");
      const ValueId ri =
          i32_sub1(b_, check_idx_1_to(b_, materialize(rv), rr,
                                      "matrix[uni,...] row indexing"));
      const Val col_idx =
          idx.size() == 1
              ? dyn_range_idx0_buf(c0(), cc)
              : dyn_eval_axis_idx0(idx[1], cc,
                                   "matrix[uni, multi] column indexing",
                                   "matrix[uni, min_max] min column indexing",
                                   "matrix[uni, min_max] max column indexing");
      const ValueId nc = b_.dyn_dim(col_idx.v, 0);
      Val out = dyn_alloc_val(ViewKind::RowVector, ViewKind::Flat, {nc}, false,
                              DynInitKind::Zero);
      out.v = dyn_1d_loop(b_, out.v, nc, [&](ValueId k, ValueId acc) {
        const ValueId ci = b_.dyn_load(col_idx.v, {k});
        return b_.dyn_store(acc, {k}, b_.dyn_load(db.v, {ri, ci}));
      });
      return out;
    }
    if (idx.size() == 2 && idx[1].kind == Expr::IndexSingle) {
      const Val cv = expr(idx[1].args[0]);
      if (!is_int_scalar(cv)) refuse("matrix column index must be integer");
      const ValueId ci =
          i32_sub1(b_, check_idx_1_to(b_, materialize(cv), cc,
                                      "matrix[...,uni] column indexing"));
      const Val row_idx =
          dyn_eval_axis_idx0(idx[0], rr, "matrix[multi, uni] row indexing",
                             "matrix[min_max, uni] min row indexing",
                             "matrix[min_max, uni] max row indexing");
      const ValueId nr = b_.dyn_dim(row_idx.v, 0);
      Val out = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {nr}, false,
                              DynInitKind::Zero);
      out.v = dyn_1d_loop(b_, out.v, nr, [&](ValueId k, ValueId acc) {
        const ValueId ri = b_.dyn_load(row_idx.v, {k});
        return b_.dyn_store(acc, {k}, b_.dyn_load(db.v, {ri, ci}));
      });
      return out;
    }
    const Val row_idx = dyn_eval_axis_idx0(
        idx[0], rr, "matrix[multi,...] row indexing",
        "matrix[min_max] min row indexing", "matrix[min_max] max row indexing");
    const Val col_idx =
        idx.size() < 2 ? dyn_range_idx0_buf(c0(), cc)
                       : dyn_eval_axis_idx0(
                             idx[1], cc, "matrix[...,multi] column indexing",
                             "matrix[..., min_max] min column indexing",
                             "matrix[..., min_max] max column indexing");
    const ValueId nr = b_.dyn_dim(row_idx.v, 0);
    const ValueId nc = b_.dyn_dim(col_idx.v, 0);
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {nr, nc}, false,
                            DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, nr, nc, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId ri = b_.dyn_load(row_idx.v, {i});
          const ValueId ci = b_.dyn_load(col_idx.v, {j});
          return b_.dyn_store(acc, {i, j}, b_.dyn_load(db.v, {ri, ci}));
        });
    return out;
  }

  // ND array single-element read (rank 2..4)
  if (is_nd_arr && idx.size() == (size_t)natural_dyn_rank(base)) {
    bool all_single = true;
    for (const Expr& ix : idx)
      if (ix.kind != Expr::IndexSingle) all_single = false;
    if (all_single) {
      const Val db = to_dyn(base, natural_dyn_rank(base),
                            base.is_int ? Elem::I32 : Elem::F64);
      vector<ValueId> i0s;
      i0s.reserve(idx.size());
      for (size_t k = 0; k < idx.size(); ++k) {
        const Val iv = expr(idx[k].args[0]);
        if (!is_int_scalar(iv)) refuse("array index must be an integer");
        const ValueId c =
            check_idx_1_to(b_, materialize(iv), b_.dyn_dim(db.v, (uint32_t)k),
                           "array[uni] indexing");
        i0s.push_back(i32_sub1(b_, c));
      }
      Val out;
      out.is_int = base.is_int;
      out.v = b_.dyn_load(db.v, i0s);
      return out;
    }
  }
  if (base.is_dyn()) refuse("unsupported indexing on dynamic container");
  return nullopt;
}

bool Lowerer::try_dyn_assign(const Stmt& s, Binding* target, const Val& base,
                             const Val& rhs) {
  const bool whole =
      std::all_of(s.lhs_idx.begin(), s.lhs_idx.end(),
                  [](const Expr& i) { return i.kind == Expr::IndexAll; });
  auto is_static_known_int = [&](auto&&, const Expr& ex, int depth) -> bool {
    return is_pure_static_known_int(ex, depth);
  };
  bool has_multi = false, has_rt_range = false;
  for (const Expr& ix : s.lhs_idx) {
    if (ix.kind == Expr::IndexMulti) has_multi = true;
    if (ix.kind == Expr::IndexBetween && ix.args.size() == 2) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0) ||
          !is_static_known_int(is_static_known_int, ix.args[1], 0))
        has_rt_range = true;
    }
    if (ix.kind == Expr::IndexUpfrom && ix.args.size() == 1) {
      if (!is_static_known_int(is_static_known_int, ix.args[0], 0))
        has_rt_range = true;
    }
  }
  if (!base.is_dyn() && !rhs.is_dyn() && !has_multi && !has_rt_range)
    return false;
  if (!base.is_dyn() && !rhs.is_dyn() &&
      should_prefer_unroll(UnrollSite::DynSlice))
    return false;
  if (!base.is_dyn() && !rhs.is_dyn() && has_multi && !has_rt_range) {
    bool idx_dyn = false;
    for (const Expr& ix : s.lhs_idx)
      if (ix.kind == Expr::IndexMulti && !ix.args.empty() &&
          may_contain_dyn(ix.args[0], true))
        idx_dyn = true;
    if (!idx_dyn) return false;
  }

  if (whole) {
    if (base.is_dyn()) {
      if (rhs.scalar()) refuse_cat("assignment of scalar to ", s.lhs);
      target->val = assign_dyn_whole(base, rhs, s.lhs);
      note_assigned(s.lhs);
      return true;
    }
    // Static LHS <- dynamic RHS: adopt for unread zero-size placeholder
    // declarations (e.g. tuple return temps / range-for array temps),
    // otherwise narrow with exact runtime shape check!
    if (rhs.is_dyn()) {
      if (base.scalar()) refuse_cat("assignment of container to ", s.lhs);
      if (base.static_len() == 0) {
        bool outer_var =
            frames_.size() == 1 && scopes_.front().count(s.lhs) != 0;
        for (size_t k = 1; outer_var && k < scopes_.size(); ++k)
          if (scopes_[k].count(s.lhs)) outer_var = false;
        size_t lvl = 0;
        (void)find_local(s.lhs, &lvl, false);
        const auto zd =
            outer_var ? zero_decls_.end() : zero_decls_.find({lvl, s.lhs});
        if (zd != zero_decls_.end() && !zd->second.read &&
            rhs.kind == base.kind && rhs.leaf == base.leaf &&
            rhs.is_int == base.is_int) {
          target->val = rhs;
          zero_decls_.erase(zd);
          note_assigned(s.lhs);
          return true;
        }
      }
      target->val = dyn_narrow_to_static(rhs, base, s.lhs);
      note_assigned(s.lhs);
      return true;
    }
    return false;
  }

  require_assigned(s.lhs);
  const bool was_static = !base.is_dyn();
  const Elem elem = base.is_int ? Elem::I32 : Elem::F64;
  const uint8_t rank = natural_dyn_rank(base);
  Val db = to_dyn(base, rank, elem);

  // 1D indexed assignment
  if (is_1d_container(base) && s.lhs_idx.size() == 1) {
    const ValueId ext = b_.dyn_dim(db.v, 0);
    const Expr& ix = s.lhs_idx[0];
    if (ix.kind == Expr::IndexSingle && rhs.scalar()) {
      const Val iv = expr(ix.args[0]);
      if (!is_int_scalar(iv)) refuse("index must be an integer");
      const ValueId c =
          check_idx_1_to(b_, materialize(iv), ext, "vector[uni] assign");
      ValueId rv = materialize(rhs);
      if (base.is_int && m_.type(rv).elem != Elem::I32) rv = to_i32(b_, rv);
      if (!base.is_int && m_.type(rv).elem != Elem::F64) rv = to_f64(b_, rv);
      db.v = b_.dyn_store(db.v, {i32_sub1(b_, c)}, rv);
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
    if (ix.kind == Expr::IndexBetween || ix.kind == Expr::IndexUpfrom ||
        ix.kind == Expr::IndexMulti) {
      const Val idx0 = dyn_eval_axis_idx0(ix, ext, "vector[multi] assign",
                                          "vector[min_max] min assign",
                                          "vector[min_max] max assign");
      const ValueId n_idx = b_.dyn_dim(idx0.v, 0);
      if (rhs.scalar()) {
        const Val rv =
            dyn_alloc_val(ViewKind::Array, ViewKind::Flat, {c1()}, base.is_int,
                          DynInitKind::ScalarFill, materialize(rhs), 1);
        db.v = b_.dyn_scatter_assign(db.v, idx0.v, rv.v);
      } else {
        const Val rv = to_dyn(rhs, 1, elem);
        reject_if_args(b_, b_.cmp(CmpOp::Ne, b_.dyn_dim(rv.v, 0), n_idx),
                       MessageError::InvalidArgument,
                       {"assign: " + s.lhs + " size mismatch"});
        db.v = b_.dyn_scatter_assign(db.v, idx0.v, rv.v);
      }
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
  }

  // Nested dynamic outer-array slice write (e.g. xs[i] = v, ms[i] = M,
  // ms2[i, j] = M) where all supplied indices are single outer indices.
  if (base.kind == ViewKind::Array && base.leaf != ViewKind::Flat &&
      !rhs.scalar() && s.lhs_idx.size() >= 1 &&
      s.lhs_idx.size() <= (size_t)(rank - leaf_rank(base.leaf))) {
    bool all_single = true;
    for (const Expr& ix : s.lhs_idx)
      if (ix.kind != Expr::IndexSingle) all_single = false;
    if (all_single) {
      const size_t n_outer = s.lhs_idx.size();
      const uint8_t rem_rk = static_cast<uint8_t>(rank - n_outer);
      vector<ValueId> outer_i0;
      outer_i0.reserve(n_outer);
      for (size_t k = 0; k < n_outer; ++k) {
        const Val iv = expr(s.lhs_idx[k].args[0]);
        if (!is_int_scalar(iv)) refuse("array index must be an integer");
        const ValueId c =
            check_idx_1_to(b_, materialize(iv), b_.dyn_dim(db.v, (uint32_t)k),
                           "array[uni] assign");
        outer_i0.push_back(i32_sub1(b_, c));
      }
      Val rv = to_dyn(rhs, rem_rk, elem);
      vector<ValueId> rem_dims;
      rem_dims.reserve(rem_rk);
      for (uint32_t p = 0; p < rem_rk; ++p) {
        const ValueId want = b_.dyn_dim(db.v, (uint32_t)(n_outer + p));
        const ValueId got = b_.dyn_dim(rv.v, p);
        reject_if_args(b_, b_.cmp(CmpOp::Ne, got, want),
                       MessageError::InvalidArgument,
                       {"assign: " + s.lhs + " size mismatch"});
        rem_dims.push_back(want);
      }
      if (rv.v == db.v) {
        Val snap =
            dyn_alloc_val(rv.kind, rv.leaf, rem_dims, rv.is_int,
                          DynInitKind::Zero, ValueId{}, rv.raw_dims().size());
        vector<ValueId> sidx(rem_rk);
        auto copy_rec = [&](auto&& self, size_t p, ValueId acc) -> ValueId {
          if (p == rem_rk)
            return b_.dyn_store(acc, sidx, b_.dyn_load(rv.v, sidx));
          return dyn_1d_loop(b_, acc, rem_dims[p], [&](ValueId t, ValueId cur) {
            sidx[p] = t;
            return self(self, p + 1, cur);
          });
        };
        snap.v = copy_rec(copy_rec, 0, snap.v);
        rv = snap;
      }
      vector<ValueId> dst_idx = outer_i0;
      dst_idx.resize(rank);
      vector<ValueId> src_idx(rem_rk);
      auto write_rec = [&](auto&& self, size_t p, ValueId acc) -> ValueId {
        if (p == rem_rk)
          return b_.dyn_store(acc, dst_idx, b_.dyn_load(rv.v, src_idx));
        return dyn_1d_loop(b_, acc, rem_dims[p], [&](ValueId t, ValueId cur) {
          src_idx[p] = t;
          dst_idx[n_outer + p] = t;
          return self(self, p + 1, cur);
        });
      };
      db.v = write_rec(write_rec, 0, db.v);
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
  }

  // 2D Matrix / ND array single-element write
  if ((base.kind == ViewKind::Matrix ||
       (base.kind == ViewKind::Array && rank >= 2)) &&
      s.lhs_idx.size() == (size_t)rank && rhs.scalar()) {
    bool all_single = true;
    for (const Expr& ix : s.lhs_idx)
      if (ix.kind != Expr::IndexSingle) all_single = false;
    if (all_single) {
      vector<ValueId> i0s;
      i0s.reserve(s.lhs_idx.size());
      for (size_t k = 0; k < s.lhs_idx.size(); ++k) {
        const Val iv = expr(s.lhs_idx[k].args[0]);
        if (!is_int_scalar(iv)) refuse("index must be an integer");
        const ValueId c =
            check_idx_1_to(b_, materialize(iv), b_.dyn_dim(db.v, (uint32_t)k),
                           "container[uni] assign");
        i0s.push_back(i32_sub1(b_, c));
      }
      ValueId rv = materialize(rhs);
      if (base.is_int && m_.type(rv).elem != Elem::I32) rv = to_i32(b_, rv);
      if (!base.is_int && m_.type(rv).elem != Elem::F64) rv = to_f64(b_, rv);
      db.v = b_.dyn_store(db.v, i0s, rv);
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
  }

  // Multi-dim slice / block writes on rank 2..4 dynamic containers
  // (e.g. M[1, 1:nk] += rv, M[1:nk, 1:nk] = B, A[i, 1:nk, j] = v).
  if (rank >= 2 && rank <= kMaxDynRank && s.lhs_idx.size() == (size_t)rank) {
    vector<bool> axis_single(rank, false);
    vector<ValueId> single_idx0(rank, ValueId{});
    vector<ValueId> slice_idx0(rank, ValueId{});
    vector<size_t> slice_axes;
    bool supported = true;
    for (size_t k = 0; k < (size_t)rank; ++k) {
      const Expr& ix = s.lhs_idx[k];
      const ValueId ext = b_.dyn_dim(db.v, (uint32_t)k);
      if (ix.kind == Expr::IndexSingle) {
        const Val iv = expr(ix.args[0]);
        if (!is_int_scalar(iv)) refuse("index must be an integer");
        const ValueId c =
            check_idx_1_to(b_, materialize(iv), ext, "container[uni] assign");
        axis_single[k] = true;
        single_idx0[k] = i32_sub1(b_, c);
      } else if (ix.kind == Expr::IndexAll) {
        slice_idx0[k] = dyn_range_idx0_buf(c0(), ext).v;
        slice_axes.push_back(k);
      } else if (ix.kind == Expr::IndexBetween ||
                 ix.kind == Expr::IndexUpfrom || ix.kind == Expr::IndexMulti) {
        slice_idx0[k] = dyn_eval_axis_idx0(ix, ext, "container[multi] assign",
                                           "container[min_max] min assign",
                                           "container[min_max] max assign")
                            .v;
        slice_axes.push_back(k);
      } else {
        supported = false;
        break;
      }
    }
    if (supported && !slice_axes.empty()) {
      const bool mat_slice_2d =
          base.kind == ViewKind::Matrix && slice_axes.size() == 2;
      auto store_at = [&](ValueId acc, const vector<ValueId>& dst_idx,
                          ValueId val) {
        if (base.is_int && m_.type(val).elem != Elem::I32)
          val = to_i32(b_, val);
        if (!base.is_int && m_.type(val).elem != Elem::F64)
          val = to_f64(b_, val);
        return b_.dyn_store(acc, dst_idx, val);
      };
      if (rhs.scalar()) {
        ValueId rv = materialize(rhs);
        vector<ValueId> dst_idx = single_idx0;
        auto rec = [&](auto&& self, size_t pos, ValueId acc) -> ValueId {
          if (pos == slice_axes.size()) return store_at(acc, dst_idx, rv);
          const size_t ax = slice_axes[pos];
          const ValueId n_ax = b_.dyn_dim(slice_idx0[ax], 0);
          return dyn_1d_loop(b_, acc, n_ax, [&](ValueId t, ValueId cur) {
            dst_idx[ax] = b_.dyn_load(slice_idx0[ax], {t});
            return self(self, pos + 1, cur);
          });
        };
        db.v = rec(rec, 0, db.v);
        target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
        return true;
      }
      const uint8_t srk = static_cast<uint8_t>(slice_axes.size());
      Val rv = to_dyn(rhs, srk, elem);
      for (size_t p = 0; p < slice_axes.size(); ++p) {
        const ValueId want = b_.dyn_dim(slice_idx0[slice_axes[p]], 0);
        const ValueId got = b_.dyn_dim(rv.v, (uint32_t)p);
        reject_if_args(b_, b_.cmp(CmpOp::Ne, got, want),
                       MessageError::InvalidArgument,
                       {"assign: " + s.lhs + " size mismatch"});
      }
      // Snapshot RHS if it shares the destination ValueId before writing.
      if (rv.v == db.v) {
        vector<ValueId> rdims;
        rdims.reserve(srk);
        for (uint32_t p = 0; p < srk; ++p) rdims.push_back(b_.dyn_dim(rv.v, p));
        Val snap =
            dyn_alloc_val(rv.kind, rv.leaf, rdims, rv.is_int, DynInitKind::Zero,
                          ValueId{}, rv.raw_dims().size());
        vector<ValueId> ridx(srk);
        auto copy_rec = [&](auto&& self, size_t p, ValueId acc) -> ValueId {
          if (p == srk) return b_.dyn_store(acc, ridx, b_.dyn_load(rv.v, ridx));
          return dyn_1d_loop(b_, acc, rdims[p], [&](ValueId t, ValueId cur) {
            ridx[p] = t;
            return self(self, p + 1, cur);
          });
        };
        snap.v = copy_rec(copy_rec, 0, snap.v);
        rv = snap;
      }
      vector<ValueId> dst_idx = single_idx0;
      vector<ValueId> src_idx(srk);
      if (mat_slice_2d) {
        const size_t ax0 = slice_axes[0], ax1 = slice_axes[1];
        const ValueId n0 = b_.dyn_dim(slice_idx0[ax0], 0);
        const ValueId n1 = b_.dyn_dim(slice_idx0[ax1], 0);
        db.v = dyn_mat_2d_loop(
            b_, db.v, n0, n1, [&](ValueId t0, ValueId t1, ValueId cur) {
              dst_idx[ax0] = b_.dyn_load(slice_idx0[ax0], {t0});
              dst_idx[ax1] = b_.dyn_load(slice_idx0[ax1], {t1});
              return store_at(cur, dst_idx, b_.dyn_load(rv.v, {t0, t1}));
            });
      } else {
        auto rec = [&](auto&& self, size_t pos, ValueId acc) -> ValueId {
          if (pos == slice_axes.size())
            return store_at(acc, dst_idx, b_.dyn_load(rv.v, src_idx));
          const size_t ax = slice_axes[pos];
          const ValueId n_ax = b_.dyn_dim(slice_idx0[ax], 0);
          return dyn_1d_loop(b_, acc, n_ax, [&](ValueId t, ValueId cur) {
            src_idx[pos] = t;
            dst_idx[ax] = b_.dyn_load(slice_idx0[ax], {t});
            return self(self, pos + 1, cur);
          });
        };
        db.v = rec(rec, 0, db.v);
      }
      target->val = was_static ? dyn_narrow_to_static(db, base, s.lhs) : db;
      return true;
    }
  }

  if (base.is_dyn())
    refuse_cat("unsupported indexed assignment on dynamic container ", s.lhs);
  return false;
}

optional<Val> Lowerer::try_dyn_shape_query(const Expr&, const BuiltinSpec& q,
                                           const Val& v) {
  if (!v.is_dyn()) return nullopt;
  switch (q.shape_query) {
    case BuiltinShapeQueryKind::Rows:
      if (v.kind == ViewKind::RowVector) return known_scalar(1, true);
      return make_val(b_.dyn_dim(v.v, 0), true);
    case BuiltinShapeQueryKind::Cols:
      if (v.kind == ViewKind::Vector) return known_scalar(1, true);
      return make_val(
          v.kind == ViewKind::Matrix ? b_.dyn_dim(v.v, 1) : b_.dyn_dim(v.v, 0),
          true);
    case BuiltinShapeQueryKind::Size:
      if (v.kind == ViewKind::Array) return make_val(b_.dyn_dim(v.v, 0), true);
      return make_val(dyn_len(v), true);
    case BuiltinShapeQueryKind::NumElements:
      return make_val(dyn_len(v), true);
    case BuiltinShapeQueryKind::Dims: {
      vector<ValueId> fds;
      if (v.kind == ViewKind::Matrix) {
        fds = {to_f64(b_, b_.dyn_dim(v.v, 0)), to_f64(b_, b_.dyn_dim(v.v, 1))};
      } else if (v.kind == ViewKind::Vector) {
        fds = {to_f64(b_, b_.dyn_dim(v.v, 0)), b_.constant(1.0)};
      } else if (v.kind == ViewKind::RowVector) {
        fds = {b_.constant(1.0), to_f64(b_, b_.dyn_dim(v.v, 0))};
      } else {
        for (uint32_t k = 0; k < v.dyn_rank(); ++k)
          fds.push_back(to_f64(b_, b_.dyn_dim(v.v, k)));
      }
      Val out;
      out.kind = ViewKind::Array;
      out.leaf = ViewKind::Flat;
      out.is_int = true;
      out.set_raw_len((int64_t)fds.size());
      out.set_raw_dims({out.raw_len()});
      out.v =
          fds.size() == 1 ? b_.broadcast(fds[0], Type::vec(1)) : b_.concat(fds);
      return out;
    }
    default:
      refuse("unsupported shape query on dynamic container");
  }
}

optional<Val> Lowerer::try_dyn_reduction(const Expr& e,
                                         bool include_1d_slices) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  const string& nm = e.name;
  const ReductionKind kind = classify_reduction(nm);
  const bool r1 = is_unary_reduction(kind);
  const bool r2 = is_binary_reduction(kind);
  if (!r1 && !r2) return nullopt;
  if (e.args.size() != (r2 ? 2u : 1u)) return nullopt;
  if (r1 && include_1d_slices && is_fixed_width_affine_slice_pure(e.args[0]))
    return nullopt;
  if (include_1d_slices && should_prefer_unroll(UnrollSite::RangedReduction))
    return nullopt;
  if (!any_arg_may_contain_dyn(e, include_1d_slices)) return nullopt;

  bool any_dyn = false;
  vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
  if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
  const Val& a = args[0];
  const bool integer = mir::is_unsized(e, UnsizedLeaf::Int);

  // Fast path: whitelisted native F64 CallKernels on dynamic buffers!
  if (!integer && !a.is_int && (!r2 || !args[1].is_int)) {
    uint16_t k_op = 0;
    uint8_t variant = 0;
    if ((r1 && a.is_dyn() &&
         !(kind == ReductionKind::Mean && !autodiff(e.args[0]))) ||
        (r2 && nm == "dot_product"))
      reduction_kernel_op(kind, &k_op, &variant);
    if (k_op != 0 && (!r2 || (a.is_dyn() || args[1].is_dyn()))) {
      vector<ValueId> ins;
      vector<int64_t> lens;
      for (const Val& av : args) {
        const Val dv =
            av.is_dyn() ? av : to_dyn(av, natural_dyn_rank(av), Elem::F64);
        ins.push_back(dv.v);
        lens.push_back(1);
      }
      if (r2) check_dyn_shape_eq(args[0], args[1], nm + ": sizes must match");
      KernelSite site;
      if (bind_kernel_site(k_op, variant, lens, 1, {}, nullptr, &site)) {
        site.adjoint_mask = (uint8_t)((autodiff(e.args[0]) ? 1u : 0u) |
                                      ((r2 && autodiff(e.args[1])) ? 2u : 0u));
        const uint32_t sid = b_.add_site(std::move(site));
        return make_val(b_.call_kernel(sid, ins, {Type::scalar(Elem::F64)})[0]);
      }
    }
  }

  const bool int_acc = integer || (kind == ReductionKind::Prod && a.is_int);
  // General fallback: rolled loop with DynLoad (supports I32, min, max, ND).
  const auto load_flat = [&](const Val& v, ValueId k) -> ValueId {
    ValueId elem;
    if (v.is_dyn()) {
      const uint8_t rk = v.dyn_rank();
      if (rk == 1) {
        elem = b_.dyn_load(v.v, {k});
      } else if (rk == 2) {
        const bool mat_leaf = m_.type(v.v).has(kMatrixLeaf);
        if (mat_leaf) {
          const ValueId rr = b_.dyn_dim(v.v, 0);
          elem = b_.dyn_load(v.v, {b_.binary(BinaryOp::IMod, k, rr),
                                   b_.binary(BinaryOp::IDiv, k, rr)});
        } else {
          const ValueId cc = b_.dyn_dim(v.v, 1);
          elem = b_.dyn_load(v.v, {b_.binary(BinaryOp::IDiv, k, cc),
                                   b_.binary(BinaryOp::IMod, k, cc)});
        }
      } else if (rk >= 3 && rk <= kMaxDynRank) {
        const bool mat_leaf = m_.type(v.v).has(kMatrixLeaf);
        const uint32_t outer = mat_leaf ? (rk - 2u) : rk;
        vector<ValueId> idxs(rk, c0());
        ValueId rem = k;
        if (mat_leaf) {
          const ValueId rr = b_.dyn_dim(v.v, rk - 2u);
          const ValueId cc = b_.dyn_dim(v.v, rk - 1u);
          const ValueId mat_sz = b_.binary(BinaryOp::IMul, rr, cc);
          const ValueId m_off = b_.binary(BinaryOp::IMod, rem, mat_sz);
          idxs[rk - 2u] = b_.binary(BinaryOp::IMod, m_off, rr);
          idxs[rk - 1u] = b_.binary(BinaryOp::IDiv, m_off, rr);
          rem = b_.binary(BinaryOp::IDiv, rem, mat_sz);
        }
        for (int d = (int)outer - 1; d >= 0; --d) {
          const ValueId dd = b_.dyn_dim(v.v, (uint32_t)d);
          idxs[(size_t)d] = b_.binary(BinaryOp::IMod, rem, dd);
          rem = b_.binary(BinaryOp::IDiv, rem, dd);
        }
        elem = b_.dyn_load(v.v, idxs);
      } else {
        refuse("dynamic reduction unsupported for rank > " +
               to_string(kMaxDynRank));
      }
    } else {
      elem = b_.extract(materialize(v), {k});
    }
    if (m_.type(elem).elem == Elem::I32 && !int_acc) return to_f64(b_, elem);
    if (m_.type(elem).elem == Elem::F64 && int_acc) return to_i32(b_, elem);
    return elem;
  };
  ValueId n_val = runtime_len(a);
  if (r2) {
    const ValueId nb = runtime_len(args[1]);
    n_val = reject_if_args_pass(
        b_, b_.cmp(CmpOp::Ne, n_val, nb), n_val, MessageError::InvalidArgument,
        {nm + ": size ", " and ", " must match"}, {n_val, nb}, true);
  }
  const ValueId zero_i = c0();
  const ValueId nm1 = i32_sub1(b_, n_val);
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, n_val, zero_i);
  Val out;
  out.is_int = integer;
  ValueId res = emit_reduction_loop(
      b_, kind, int_acc, !integer && !autodiff(e.args[0]), nm, n_val, zero_i,
      nm1, is_nonempty,
      [&](size_t idx, ValueId k) { return load_flat(args[idx], k); });
  if (!integer && int_acc) res = to_f64(b_, res);
  out.v = res;
  return out;
}

optional<Val> Lowerer::try_dyn_linalg(const Expr& e) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  const string& nm = e.name;
  const size_t arity = e.args.size();
  enum class DL {
    None,
    Chol,
    Tri,
    Spd,
    InvSpd,
    LogDet,
    Det,
    Qf,
    QfSym,
    MnChol,
    Mn,
    MatMul,
    CrossProd,
    TCrossProd,
    DiagPreMul,
    Trace,
    Diagonal,
    Reverse,
    CumSum,
    Softmax,
    LogSoftmax,
    SortAsc,
    SortDesc,
    SortIndicesAsc,
    SortIndicesDesc,
    Rank,
    Norm1,
    Norm2,
    GpExpQuadCov,
    Block,
    SubRow,
    SubCol
  };
  DL kind = DL::None;
  if (nm == "cholesky_decompose" && arity == 1)
    kind = DL::Chol;
  else if (nm == "mdivide_left_tri_low" && arity == 2)
    kind = DL::Tri;
  else if (nm == "mdivide_left_spd" && arity == 2)
    kind = DL::Spd;
  else if (nm == "inverse_spd" && arity == 1)
    kind = DL::InvSpd;
  else if (nm == "log_determinant_spd" && arity == 1)
    kind = DL::LogDet;
  else if (nm == "determinant" && arity == 1)
    kind = DL::Det;
  else if (nm == "quad_form" && arity == 2)
    kind = DL::Qf;
  else if (nm == "quad_form_sym" && arity == 2)
    kind = DL::QfSym;
  else if ((nm == "multi_normal_cholesky_lpdf" ||
            nm == "multi_normal_cholesky_log") &&
           arity == 3)
    kind = DL::MnChol;
  else if ((nm == "multi_normal_lpdf" || nm == "multi_normal_log") &&
           arity == 3)
    kind = DL::Mn;
  else if ((nm == "multiply" || nm == "Times__") && arity == 2 &&
           !mir::language_scalar(e.args[0]) && !mir::language_scalar(e.args[1]))
    kind = DL::MatMul;
  else if (nm == "crossprod" && arity == 1)
    kind = DL::CrossProd;
  else if (nm == "tcrossprod" && arity == 1)
    kind = DL::TCrossProd;
  else if (nm == "diag_pre_multiply" && arity == 2)
    kind = DL::DiagPreMul;
  else if (nm == "trace" && arity == 1)
    kind = DL::Trace;
  else if (nm == "diagonal" && arity == 1)
    kind = DL::Diagonal;
  else if (nm == "reverse" && arity == 1)
    kind = DL::Reverse;
  else if (nm == "cumulative_sum" && arity == 1)
    kind = DL::CumSum;
  else if (nm == "softmax" && arity == 1)
    kind = DL::Softmax;
  else if (nm == "log_softmax" && arity == 1)
    kind = DL::LogSoftmax;
  else if (nm == "sort_asc" && arity == 1)
    kind = DL::SortAsc;
  else if (nm == "sort_desc" && arity == 1)
    kind = DL::SortDesc;
  else if (nm == "sort_indices_asc" && arity == 1)
    kind = DL::SortIndicesAsc;
  else if (nm == "sort_indices_desc" && arity == 1)
    kind = DL::SortIndicesDesc;
  else if (nm == "rank" && arity == 2)
    kind = DL::Rank;
  else if (nm == "norm1" && arity == 1)
    kind = DL::Norm1;
  else if (nm == "norm2" && arity == 1)
    kind = DL::Norm2;
  else if (nm == "gp_exp_quad_cov" && arity == 3)
    kind = DL::GpExpQuadCov;
  else if (nm == "block" && arity == 5)
    kind = DL::Block;
  else if (nm == "sub_row" && arity == 4)
    kind = DL::SubRow;
  else if (nm == "sub_col" && arity == 4)
    kind = DL::SubCol;
  if (kind == DL::None) return nullopt;
  if (should_prefer_unroll(UnrollSite::DynLinalg) &&
      !any_arg_may_contain_dyn(e, false))
    return nullopt;
  if (!any_arg_may_contain_dyn(e, true)) return nullopt;

  bool any_dyn = false;
  vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
  if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
  const bool keep_int =
      kind == DL::Reverse || kind == DL::CumSum || kind == DL::SortAsc ||
      kind == DL::SortDesc || kind == DL::SortIndicesAsc ||
      kind == DL::SortIndicesDesc || kind == DL::Rank || kind == DL::Block ||
      kind == DL::SubRow || kind == DL::SubCol;
  if (!keep_int) {
    for (Val& v : args) v = to_real(v);
  }
  vector<bool> ad;
  for (const Expr& a : e.args) ad.push_back(autodiff(a));

  if (kind == DL::CrossProd) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId r = b_.dyn_dim(A.v, 0), c = b_.dyn_dim(A.v, 1);
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {c, c}, false,
                            DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, c, c, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId s =
              dyn_1d_loop(b_, b_.constant(0.0), r, [&](ValueId k, ValueId p) {
                return b_.binary(
                    BinaryOp::Add, p,
                    b_.binary(BinaryOp::Mul, b_.dyn_load(A.v, {k, i}),
                              b_.dyn_load(A.v, {k, j})));
              });
          return b_.dyn_store(acc, {i, j}, s);
        });
    return out;
  }
  if (kind == DL::TCrossProd) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId r = b_.dyn_dim(A.v, 0), c = b_.dyn_dim(A.v, 1);
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {r, r}, false,
                            DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, r, r, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId s =
              dyn_1d_loop(b_, b_.constant(0.0), c, [&](ValueId k, ValueId p) {
                return b_.binary(
                    BinaryOp::Add, p,
                    b_.binary(BinaryOp::Mul, b_.dyn_load(A.v, {i, k}),
                              b_.dyn_load(A.v, {j, k})));
              });
          return b_.dyn_store(acc, {i, j}, s);
        });
    return out;
  }
  if (kind == DL::DiagPreMul) {
    const Val v = to_dyn(args[0], 1, Elem::F64);
    const ValueId n = b_.dyn_dim(v.v, 0);
    if (args[1].kind == ViewKind::Matrix) {
      const Val M = to_dyn(args[1], 2, Elem::F64);
      const ValueId r = b_.dyn_dim(M.v, 0), c = b_.dyn_dim(M.v, 1);
      reject_if_args(b_, b_.cmp(CmpOp::Ne, n, r), MessageError::InvalidArgument,
                     {"diag_pre_multiply: dimensions must match"});
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {r, c}, false,
                              DynInitKind::Zero);
      out.v = dyn_mat_2d_loop(
          b_, out.v, r, c, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc, {i, j},
                                b_.binary(BinaryOp::Mul, b_.dyn_load(v.v, {i}),
                                          b_.dyn_load(M.v, {i, j})));
          });
      return out;
    }
    const Val M = to_dyn(args[1], 1, Elem::F64);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(M.v, 0)),
                   MessageError::InvalidArgument,
                   {"diag_pre_multiply: dimensions must match"});
    Val out = dyn_alloc_val(args[1].kind, ViewKind::Flat, {n}, false,
                            DynInitKind::Zero);
    out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
      return b_.dyn_store(acc, {i},
                          b_.binary(BinaryOp::Mul, b_.dyn_load(v.v, {i}),
                                    b_.dyn_load(M.v, {i})));
    });
    return out;
  }
  if (kind == DL::Trace) {
    const Val M = to_dyn(args[0], 2, Elem::F64);
    const ValueId r = b_.dyn_dim(M.v, 0), c = b_.dyn_dim(M.v, 1);
    const ValueId n = b_.select(b_.cmp(CmpOp::Lt, r, c), r, c);
    const ValueId s =
        dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId i, ValueId acc) {
          return b_.binary(BinaryOp::Add, acc, b_.dyn_load(M.v, {i, i}));
        });
    return make_val(s);
  }
  if (kind == DL::Diagonal) {
    const Val M = to_dyn(args[0], 2, Elem::F64);
    const ValueId r = b_.dyn_dim(M.v, 0), c = b_.dyn_dim(M.v, 1);
    const ValueId n = b_.select(b_.cmp(CmpOp::Lt, r, c), r, c);
    Val out = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {n}, false,
                            DynInitKind::Zero);
    out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
      return b_.dyn_store(acc, {i}, b_.dyn_load(M.v, {i, i}));
    });
    return out;
  }
  if (kind == DL::Reverse) {
    if (args[0].scalar() || !is_1d_container(args[0])) return nullopt;
    const bool is_int = args[0].is_int;
    const Elem elem = is_int ? Elem::I32 : Elem::F64;
    const Val a = to_dyn(args[0], 1, elem);
    const ValueId n = b_.dyn_dim(a.v, 0);
    const ValueId nm1 = i32_sub1(b_, n);
    Val out = dyn_alloc_val(args[0].kind, ViewKind::Flat, {n}, is_int,
                            DynInitKind::Zero, ValueId{},
                            args[0].kind == ViewKind::Array ? 1 : 0);
    out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
      const ValueId src = b_.binary(BinaryOp::ISub, nm1, i);
      return b_.dyn_store(acc, {i}, b_.dyn_load(a.v, {src}));
    });
    return out;
  }
  if (kind == DL::CumSum) {
    if (args[0].scalar() || !is_1d_container(args[0])) return nullopt;
    const bool is_int = args[0].is_int;
    const Elem elem = is_int ? Elem::I32 : Elem::F64;
    const Val a = to_dyn(args[0], 1, elem);
    const ValueId n = b_.dyn_dim(a.v, 0);
    Val out = dyn_alloc_val(args[0].kind, ViewKind::Flat, {n}, is_int,
                            DynInitKind::Zero, ValueId{},
                            args[0].kind == ViewKind::Array ? 1 : 0);
    const ValueId zero_v = is_int ? c0() : b_.constant(0.0);
    const auto res = if_two(
        b_, b_.cmp(CmpOp::Gt, n, c0()),
        [&]() -> pair<ValueId, ValueId> {
          const auto st = b_.for_loop(
              c0(), i32_sub1(b_, n), {out.v, zero_v},
              [&](ValueId i, const vector<ValueId>& cur) -> vector<ValueId> {
                const ValueId el = b_.dyn_load(a.v, {i});
                const ValueId next = b_.binary(
                    is_int ? BinaryOp::IAdd : BinaryOp::Add, cur[1], el);
                return {b_.dyn_store(cur[0], {i}, next), next};
              });
          return {st[0], st[1]};
        },
        [&]() -> pair<ValueId, ValueId> { return {out.v, zero_v}; });
    out.v = res.first;
    return out;
  }
  if (kind == DL::Softmax || kind == DL::LogSoftmax) {
    const Val x = to_dyn(to_real(args[0]), 1, Elem::F64);
    const ValueId n = b_.dyn_dim(x.v, 0);
    const ValueId mx = if_one(
        b_, b_.cmp(CmpOp::Gt, n, c0()),
        [&]() {
          const ValueId x0 = b_.dyn_load(x.v, {c0()});
          return dyn_1d_loop(b_, x0, n, [&](ValueId i, ValueId acc) {
            return b_.binary(BinaryOp::Fmax, acc, b_.dyn_load(x.v, {i}));
          });
        },
        [&]() { return b_.constant(0.0); });
    const ValueId sum_exp =
        dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId i, ValueId acc) {
          return b_.binary(
              BinaryOp::Add, acc,
              b_.unary(UnaryOp::Exp,
                       b_.binary(BinaryOp::Sub, b_.dyn_load(x.v, {i}), mx)));
        });
    Val out = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {n}, false,
                            DynInitKind::Zero);
    if (kind == DL::Softmax) {
      out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
        const ValueId ev = b_.unary(
            UnaryOp::Exp, b_.binary(BinaryOp::Sub, b_.dyn_load(x.v, {i}), mx));
        return b_.dyn_store(acc, {i}, b_.binary(BinaryOp::Div, ev, sum_exp));
      });
    } else {
      // Guard mx == +Inf so log(sum_exp) (NaN from exp(+Inf - +Inf)) does not
      // clobber finite entries x[i] - +Inf = -Inf into NaN, while preserving
      // cancellation-free (x[i] - mx) - log(sum_exp) for large finite mx.
      const ValueId log_sum_exp =
          b_.select(b_.cmp(CmpOp::Eq, mx, b_.constant(INFINITY)),
                    b_.constant(0.0), b_.unary(UnaryOp::Log, sum_exp));
      out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
        const ValueId shifted =
            b_.binary(BinaryOp::Sub, b_.dyn_load(x.v, {i}), mx);
        return b_.dyn_store(acc, {i},
                            b_.binary(BinaryOp::Sub, shifted, log_sum_exp));
      });
    }
    return out;
  }
  if (kind == DL::SortAsc || kind == DL::SortDesc) {
    if (args[0].scalar() || !is_1d_container(args[0])) return nullopt;
    const bool is_int = args[0].is_int;
    const bool asc = kind == DL::SortAsc;
    const Elem elem = is_int ? Elem::I32 : Elem::F64;
    const Val a = to_dyn(args[0], 1, elem);
    const ValueId n = b_.dyn_dim(a.v, 0);
    Val out = dyn_alloc_val(args[0].kind, ViewKind::Flat, {n}, is_int,
                            DynInitKind::Zero, ValueId{},
                            args[0].kind == ViewKind::Array ? 1 : 0);
    const char* sfnm = asc ? "sort_asc" : "sort_desc";
    out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
      const ValueId el = b_.dyn_load(a.v, {i});
      if (!is_int) {
        reject_if_args(
            b_, b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Eq, el, el)),
            MessageError::Domain,
            {string(sfnm) + ": element is ", ", but must not be nan"}, {el});
      }
      return b_.dyn_store(acc, {i}, el);
    });
    const ValueId nm1 = i32_sub1(b_, n);
    out.v = if_one(
        b_, b_.cmp(CmpOp::Gt, n, c1()),
        [&]() {
          return b_.for_loop(
              c0(), i32_sub1(b_, nm1), {out.v},
              [&](ValueId k, const vector<ValueId>& st) -> vector<ValueId> {
                const ValueId cur = st[0];
                const ValueId rem = b_.binary(BinaryOp::ISub, n, k);
                const ValueId vk0 = b_.dyn_load(cur, {k});
                const auto pick = b_.for_loop(
                    c0(), i32_sub1(b_, rem), {k, vk0},
                    [&](ValueId off,
                        const vector<ValueId>& ps) -> vector<ValueId> {
                      const ValueId j = i32_add(b_, k, off);
                      const ValueId vj = b_.dyn_load(cur, {j});
                      const ValueId better =
                          b_.cmp(asc ? CmpOp::Lt : CmpOp::Gt, vj, ps[1]);
                      return {b_.select(better, j, ps[0]),
                              b_.select(better, vj, ps[1])};
                    });
                const ValueId best = pick[0];
                return {if_one(
                    b_, b_.cmp(CmpOp::Ne, best, k),
                    [&]() {
                      const ValueId vk = b_.dyn_load(cur, {k});
                      const ValueId vb = b_.dyn_load(cur, {best});
                      ValueId next = b_.dyn_store(cur, {k}, vb);
                      return b_.dyn_store(next, {best}, vk);
                    },
                    [&]() { return cur; })};
              })[0];
        },
        [&]() { return out.v; });
    return out;
  }
  if (kind == DL::SortIndicesAsc || kind == DL::SortIndicesDesc ||
      kind == DL::Rank) {
    if (args[0].scalar() || !is_1d_container(args[0])) return nullopt;
    const Elem elem0 = args[0].is_int ? Elem::I32 : Elem::F64;
    const Val a = to_dyn(args[0], 1, elem0);
    if (kind == DL::Rank) {
      if (!args[1].scalar() || !is_int_scalar(args[1])) return nullopt;
      const ValueId pos = materialize(args[1]);
      KernelSite site;
      if (!bind_kernel_site(OP_ORDERING,
                            static_cast<uint8_t>(BuiltinOrdering::Rank), {1, 1},
                            1, {}, nullptr, &site))
        refuse("rank kernel unavailable");
      site.adjoint_mask = 0;
      const uint32_t sid = b_.add_site(std::move(site));
      Val out;
      out.is_int = true;
      out.v = b_.call_kernel(sid, {a.v, pos}, {Type::scalar(Elem::I32)})[0];
      return out;
    }
    const BuiltinOrdering ord = kind == DL::SortIndicesAsc
                                    ? BuiltinOrdering::IndicesAsc
                                    : BuiltinOrdering::IndicesDesc;
    KernelSite site;
    if (!bind_kernel_site(OP_ORDERING, static_cast<uint8_t>(ord), {1}, 1, {},
                          nullptr, &site))
      refuse("sort_indices kernel unavailable");
    site.adjoint_mask = 0;
    const uint32_t sid = b_.add_site(std::move(site));
    const ValueId res =
        b_.call_kernel(sid, {a.v}, {Type::dyn_vec(Elem::I32)})[0];
    return make_dyn_val(res, ViewKind::Array, ViewKind::Flat, 1, true, 1);
  }
  if (kind == DL::Norm1) {
    const Val x = to_dyn(to_real(args[0]), 1, Elem::F64);
    const ValueId n = b_.dyn_dim(x.v, 0);
    const ValueId s =
        dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId i, ValueId acc) {
          return b_.binary(BinaryOp::Add, acc,
                           b_.unary(UnaryOp::Fabs, b_.dyn_load(x.v, {i})));
        });
    return make_val(s);
  }
  if (kind == DL::Norm2) {
    const Val x = to_dyn(to_real(args[0]), 1, Elem::F64);
    KernelSite site;
    if (!bind_kernel_site(OP_NORM2, 0, {1}, 1, {}, nullptr, &site))
      refuse("norm2 kernel unavailable");
    site.adjoint_mask = ad[0] ? 1 : 0;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_val(b_.call_kernel(sid, {x.v}, {Type::scalar(Elem::F64)})[0]);
  }
  if (kind == DL::GpExpQuadCov) {
    const Val x = to_dyn(to_real(args[0]), 1, Elem::F64);
    const ValueId alpha = materialize(to_real(args[1]));
    const ValueId rho = materialize(to_real(args[2]));
    reject_if_args(
        b_, b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Gt, alpha, b_.constant(0.0))),
        MessageError::Domain,
        {"gp_exp_quad_cov: magnitude is ", ", but must be positive"}, {alpha});
    reject_if_args(
        b_, b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Gt, rho, b_.constant(0.0))),
        MessageError::Domain,
        {"gp_exp_quad_cov: length_scale is ", ", but must be positive"}, {rho});
    const ValueId n = b_.dyn_dim(x.v, 0);
    (void)dyn_1d_loop(b_, c0(), n, [&](ValueId i, ValueId acc) {
      const ValueId xi = b_.dyn_load(x.v, {i});
      reject_if_args(
          b_, b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Eq, xi, xi)),
          MessageError::Domain,
          {"gp_exp_quad_cov: x element is ", ", but must not be nan"}, {xi});
      return acc;
    });
    const ValueId a2 = b_.binary(BinaryOp::Mul, alpha, alpha);
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                            DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, n, n, [&](ValueId i, ValueId j, ValueId acc) {
          return if_one(
              b_, b_.cmp(CmpOp::Eq, i, j),
              [&]() { return b_.dyn_store(acc, {i, j}, a2); },
              [&]() {
                const ValueId d =
                    b_.binary(BinaryOp::Sub, b_.dyn_load(x.v, {i}),
                              b_.dyn_load(x.v, {j}));
                // Coincident points give alpha^2 with finite derivative even
                // when rho is subnormal; otherwise scale d / rho before
                // squaring so rho^2 never underflows to 0 prematurely.
                const ValueId kv = if_one(
                    b_, b_.cmp(CmpOp::Eq, d, b_.constant(0.0)),
                    [&]() { return a2; },
                    [&]() {
                      const ValueId z = b_.binary(BinaryOp::Div, d, rho);
                      const ValueId arg =
                          b_.binary(BinaryOp::Mul, b_.constant(-0.5),
                                    b_.binary(BinaryOp::Mul, z, z));
                      return if_one(
                          b_, b_.cmp(CmpOp::Lt, arg, b_.constant(-746.0)),
                          [&]() { return b_.constant(0.0); },
                          [&]() {
                            return b_.binary(BinaryOp::Mul, a2,
                                             b_.unary(UnaryOp::Exp, arg));
                          });
                    });
                return b_.dyn_store(acc, {i, j}, kv);
              });
        });
    return out;
  }
  if (kind == DL::Block) {
    const bool is_int = args[0].is_int;
    const Val M = to_dyn(args[0], 2, is_int ? Elem::I32 : Elem::F64);
    const ValueId r = b_.dyn_dim(M.v, 0), c = b_.dyn_dim(M.v, 1);
    const ValueId i0 = materialize(args[1]), j0 = materialize(args[2]);
    const ValueId nr = materialize(args[3]), nc = materialize(args[4]);
    reject_if_args(b_,
                   b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, i0, c1()),
                             b_.cmp(CmpOp::Gt, i0, r)),
                   MessageError::OutOfRange, {"block: row index out of range"});
    reject_if_args(b_,
                   b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, j0, c1()),
                             b_.cmp(CmpOp::Gt, j0, c)),
                   MessageError::OutOfRange,
                   {"block: column index out of range"});
    reject_if_args(b_, b_.cmp(CmpOp::Lt, nr, c0()), MessageError::OutOfRange,
                   {"block: n_rows out of range"});
    reject_if_args(b_, b_.cmp(CmpOp::Lt, nc, c0()), MessageError::OutOfRange,
                   {"block: n_cols out of range"});
    const ValueId ri = i32_sub1(b_, i0), ci = i32_sub1(b_, j0);
    const ValueId r_end = i32_add(b_, ri, nr);
    const ValueId c_end = i32_add(b_, ci, nc);
    reject_if_args(b_,
                   b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, r_end, c1()),
                             b_.cmp(CmpOp::Gt, r_end, r)),
                   MessageError::OutOfRange, {"block: i+nrows-1 out of range"});
    reject_if_args(b_,
                   b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, c_end, c1()),
                             b_.cmp(CmpOp::Gt, c_end, c)),
                   MessageError::OutOfRange, {"block: j+ncols-1 out of range"});
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {nr, nc}, is_int,
                            DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, nr, nc, [&](ValueId ii, ValueId jj, ValueId acc) {
          return b_.dyn_store(
              acc, {ii, jj},
              b_.dyn_load(M.v, {i32_add(b_, ri, ii), i32_add(b_, ci, jj)}));
        });
    return out;
  }
  if (kind == DL::SubRow || kind == DL::SubCol) {
    const bool is_row = kind == DL::SubRow;
    const bool is_int = args[0].is_int;
    const Val M = to_dyn(args[0], 2, is_int ? Elem::I32 : Elem::F64);
    const ValueId r = b_.dyn_dim(M.v, 0), c = b_.dyn_dim(M.v, 1);
    const ValueId i0 = materialize(args[1]), j0 = materialize(args[2]);
    const ValueId len = materialize(args[3]);
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, i0, c1()),
                  b_.cmp(CmpOp::Gt, i0, r)),
        MessageError::OutOfRange,
        {string(is_row ? "sub_row" : "sub_col") + ": row index out of range"});
    reject_if_args(b_,
                   b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, j0, c1()),
                             b_.cmp(CmpOp::Gt, j0, c)),
                   MessageError::OutOfRange,
                   {string(is_row ? "sub_row" : "sub_col") +
                    ": column index out of range"});
    const ValueId ri = i32_sub1(b_, i0), ci = i32_sub1(b_, j0);
    const ValueId rem = is_row ? b_.binary(BinaryOp::ISub, c, ci)
                               : b_.binary(BinaryOp::ISub, r, ri);
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, len, c0()),
                  b_.cmp(CmpOp::Gt, len, rem)),
        MessageError::OutOfRange,
        {string(is_row ? "sub_row" : "sub_col") + ": length out of range"});
    Val out = dyn_alloc_val(is_row ? ViewKind::RowVector : ViewKind::Vector,
                            ViewKind::Flat, {len}, is_int, DynInitKind::Zero);
    out.v = dyn_1d_loop(b_, out.v, len, [&](ValueId k, ValueId acc) {
      return b_.dyn_store(acc, {k},
                          b_.dyn_load(M.v, {is_row ? ri : i32_add(b_, ri, k),
                                            is_row ? i32_add(b_, ci, k) : ci}));
    });
    return out;
  }
  if (kind == DL::Chol) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    KernelSite site;
    if (!bind_kernel_site(OP_CHOLESKY, 0, {1}, 1, {1}, nullptr, &site))
      refuse("cholesky_decompose kernel unavailable");
    site.adjoint_mask = ad_mask_of(ad);
    const uint32_t sid = b_.add_site(std::move(site));
    return make_dyn_val(
        b_.call_kernel(sid, {A.v}, {Type::dyn_mat(Elem::F64)})[0],
        ViewKind::Matrix, ViewKind::Flat, 2, false);
  }
  if (kind == DL::Tri) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const bool b_vec = args[1].kind != ViewKind::Matrix;
    const Val B = to_dyn(args[1], b_vec ? 1 : 2, Elem::F64);
    KernelSite site;
    if (!bind_kernel_site(OP_MDIVIDE_LEFT_TRI_LOW, 0, {1, 1}, 1, {1, 1},
                          nullptr, &site))
      refuse("mdivide_left_tri_low kernel unavailable");
    site.adjoint_mask = ad_mask_of(ad);
    const uint32_t sid = b_.add_site(std::move(site));
    const Type ot = b_vec ? Type::dyn_vec(Elem::F64) : Type::dyn_mat(Elem::F64);
    return make_dyn_val(b_.call_kernel(sid, {A.v, B.v}, {ot})[0],
                        b_vec ? ViewKind::Vector : ViewKind::Matrix,
                        ViewKind::Flat, b_vec ? 1 : 2, false);
  }
  if (kind == DL::Qf || kind == DL::QfSym) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const bool b_vec = args[1].kind != ViewKind::Matrix;
    const Val B = to_dyn(args[1], b_vec ? 1 : 2, Elem::F64);
    const uint8_t var = b_vec ? 1 : 0;
    KernelSite site;
    const uint16_t op = kind == DL::Qf ? OP_QUAD_FORM : OP_QUAD_FORM_SYM;
    if (!bind_kernel_site(op, var, {1, 1}, 1, {1, 1}, nullptr, &site))
      refuse_cat(nm, " kernel unavailable");
    site.adjoint_mask = ad_mask_of(ad);
    const uint32_t sid = b_.add_site(std::move(site));
    if (b_vec)
      return make_val(
          b_.call_kernel(sid, {A.v, B.v}, {Type::scalar(Elem::F64)})[0]);
    return make_dyn_val(
        b_.call_kernel(sid, {A.v, B.v}, {Type::dyn_mat(Elem::F64)})[0],
        ViewKind::Matrix, ViewKind::Flat, 2, false);
  }
  // Helpers for SPD / determinant decompositions composed on whitelisted kDyn
  // ops.
  const auto emit_chol = [&](const Val& A, uint8_t mask) -> Val {
    KernelSite site;
    if (!bind_kernel_site(OP_CHOLESKY, 0, {1}, 1, {1}, nullptr, &site))
      refuse("cholesky_decompose kernel unavailable");
    site.adjoint_mask = mask;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_dyn_val(
        b_.call_kernel(sid, {A.v}, {Type::dyn_mat(Elem::F64)})[0],
        ViewKind::Matrix, ViewKind::Flat, 2, false);
  };
  const auto emit_tri_low = [&](const Val& L, const Val& B, bool b_vec,
                                uint8_t mask) -> Val {
    KernelSite site;
    if (!bind_kernel_site(OP_MDIVIDE_LEFT_TRI_LOW, 0, {1, 1}, 1, {1, 1},
                          nullptr, &site))
      refuse("mdivide_left_tri_low kernel unavailable");
    site.adjoint_mask = mask;
    const uint32_t sid = b_.add_site(std::move(site));
    const Type ot = b_vec ? Type::dyn_vec(Elem::F64) : Type::dyn_mat(Elem::F64);
    return make_dyn_val(b_.call_kernel(sid, {L.v, B.v}, {ot})[0],
                        b_vec ? ViewKind::Vector : ViewKind::Matrix,
                        ViewKind::Flat, b_vec ? 1 : 2, false);
  };
  if (kind == DL::Spd) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const bool b_vec = args[1].kind != ViewKind::Matrix;
    const Val B = to_dyn(args[1], b_vec ? 1 : 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    const ValueId m = b_vec ? c1() : b_.dyn_dim(B.v, 1);
    const Val L = emit_chol(A, ad[0] ? 1 : 0);
    const Val Z = emit_tri_low(L, B, b_vec, ad_mask_of(ad));
    // Backward substitution solving L^T * X = Z for each column j in [0..m).
    Val X = b_vec ? dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {n}, false,
                                  DynInitKind::Zero)
                  : dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, m},
                                  false, DynInitKind::Zero);
    const ValueId nm1 = i32_sub1(b_, n);
    X.v = dyn_1d_loop(b_, X.v, m, [&](ValueId j, ValueId x_col) {
      return dyn_1d_loop(b_, x_col, n, [&](ValueId step, ValueId cur) {
        const ValueId i = b_.binary(BinaryOp::ISub, nm1, step);
        const ValueId rhs_ij =
            b_vec ? b_.dyn_load(Z.v, {i}) : b_.dyn_load(Z.v, {i, j});
        const ValueId sum = dyn_1d_loop(
            b_, b_.constant(0.0), step, [&](ValueId s_idx, ValueId acc) {
              const ValueId k = i32_add(b_, i32_add(b_, i, c1()), s_idx);
              const ValueId xv =
                  b_vec ? b_.dyn_load(cur, {k}) : b_.dyn_load(cur, {k, j});
              return b_.binary(
                  BinaryOp::Add, acc,
                  b_.binary(BinaryOp::Mul, b_.dyn_load(L.v, {k, i}), xv));
            });
        const ValueId val =
            b_.binary(BinaryOp::Div, b_.binary(BinaryOp::Sub, rhs_ij, sum),
                      b_.dyn_load(L.v, {i, i}));
        return b_vec ? b_.dyn_store(cur, {i}, val)
                     : b_.dyn_store(cur, {i, j}, val);
      });
    });
    return X;
  }
  if (kind == DL::InvSpd) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(A.v, 1)),
                   MessageError::InvalidArgument,
                   {"inverse_spd: matrix must be square"});
    const Val L = emit_chol(A, ad[0] ? 1 : 0);
    Val I = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                          DynInitKind::Zero);
    I.v = dyn_1d_loop(b_, I.v, n, [&](ValueId i, ValueId cur) {
      return b_.dyn_store(cur, {i, i}, b_.constant(1.0));
    });
    const Val Linv = emit_tri_low(L, I, false, ad[0] ? 1 : 0);
    // Return Linv^T * Linv.
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                            DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, n, n, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId s =
              dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId sum) {
                return b_.binary(
                    BinaryOp::Add, sum,
                    b_.binary(BinaryOp::Mul, b_.dyn_load(Linv.v, {k, i}),
                              b_.dyn_load(Linv.v, {k, j})));
              });
          return b_.dyn_store(acc, {i, j}, s);
        });
    return out;
  }
  if (kind == DL::LogDet) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(A.v, 1)),
                   MessageError::InvalidArgument,
                   {"log_determinant_spd: matrix must be square"});
    const Val L = emit_chol(A, ad[0] ? 1 : 0);
    const ValueId s =
        dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId i, ValueId sum) {
          return b_.binary(BinaryOp::Add, sum,
                           b_.unary(UnaryOp::Log, b_.dyn_load(L.v, {i, i})));
        });
    return make_val(b_.binary(BinaryOp::Mul, b_.constant(2.0), s));
  }
  if (kind == DL::Det) {
    const Val A = to_dyn(args[0], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(A.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(A.v, 1)),
                   MessageError::InvalidArgument,
                   {"determinant: matrix must be square"});
    KernelSite site;
    if (!bind_kernel_site(OP_DETERMINANT, 0, {1}, 1, {1}, nullptr, &site))
      refuse("determinant kernel unavailable");
    site.adjoint_mask = ad[0] ? 1 : 0;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_val(b_.call_kernel(sid, {A.v}, {Type::scalar(Elem::F64)})[0]);
  }
  if (kind == DL::Mn) {
    const Val y = to_dyn(args[0], 1, Elem::F64);
    const Val mu = to_dyn(args[1], 1, Elem::F64);
    const Val S = to_dyn(args[2], 2, Elem::F64);
    const ValueId n = b_.dyn_dim(y.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Eq, n, c0()),
                   MessageError::InvalidArgument,
                   {nm + ": size must be positive"});
    const Val L = emit_chol(S, ad[2] ? 1 : 0);
    const uint8_t active = ad_mask_of(ad);
    const uint8_t variant = DensityMode{active, false, propto_active(e)}.byte();
    KernelSite site;
    if (!bind_kernel_site(OP_MULTI_NORMAL_CHOL_LPDF, variant, {1, 1, 1}, 1,
                          {1, 1, 1, 0}, nullptr, &site))
      refuse("multi_normal_cholesky_lpdf kernel unavailable");
    site.adjoint_mask = active;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_val(
        b_.call_kernel(sid, {y.v, mu.v, L.v}, {Type::scalar(Elem::F64)})[0]);
  }
  if (kind == DL::MnChol) {
    const Val y = to_dyn(args[0], 1, Elem::F64);
    const Val mu = to_dyn(args[1], 1, Elem::F64);
    const Val L = to_dyn(args[2], 2, Elem::F64);
    const uint8_t active = ad_mask_of(ad);
    const uint8_t variant = DensityMode{active, false, propto_active(e)}.byte();
    KernelSite site;
    if (!bind_kernel_site(OP_MULTI_NORMAL_CHOL_LPDF, variant, {1, 1, 1}, 1,
                          {1, 1, 1, 0}, nullptr, &site))
      refuse("multi_normal_cholesky_lpdf kernel unavailable");
    site.adjoint_mask = active;
    const uint32_t sid = b_.add_site(std::move(site));
    return make_val(
        b_.call_kernel(sid, {y.v, mu.v, L.v}, {Type::scalar(Elem::F64)})[0]);
  }
  // DL::MatMul: rolled exact matrix/vector multiply on dynamic buffers.
  const Val& A = args[0];
  const Val& B = args[1];
  const bool a_mat = A.kind == ViewKind::Matrix;
  const bool b_mat = B.kind == ViewKind::Matrix;
  const bool outer =
      A.kind == ViewKind::Vector && B.kind == ViewKind::RowVector;
  const Val dA = to_dyn(A, a_mat ? 2 : 1, Elem::F64);
  const Val dB = to_dyn(B, b_mat ? 2 : 1, Elem::F64);
  const ValueId ra =
      a_mat ? b_.dyn_dim(dA.v, 0) : (outer ? b_.dyn_dim(dA.v, 0) : c1());
  const ValueId ka =
      a_mat ? b_.dyn_dim(dA.v, 1) : (outer ? c1() : b_.dyn_dim(dA.v, 0));
  const ValueId kb =
      b_mat ? b_.dyn_dim(dB.v, 0) : (outer ? c1() : b_.dyn_dim(dB.v, 0));
  const ValueId cb =
      b_mat ? b_.dyn_dim(dB.v, 1) : (outer ? b_.dyn_dim(dB.v, 0) : c1());
  if (!outer)
    reject_if_args(b_, b_.cmp(CmpOp::Ne, ka, kb), MessageError::InvalidArgument,
                   {nm + ": inner dimensions must match"});
  const auto read_a = [&](ValueId i, ValueId k) {
    return a_mat ? b_.dyn_load(dA.v, {i, k})
                 : b_.dyn_load(dA.v, {outer ? i : k});
  };
  const auto read_b = [&](ValueId k, ValueId j) {
    return b_mat ? b_.dyn_load(dB.v, {k, j})
                 : b_.dyn_load(dB.v, {outer ? j : k});
  };
  if (a_mat || outer) {
    if (b_mat || outer) {
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {ra, cb}, false,
                              DynInitKind::Zero);
      out.v = dyn_mat_2d_loop(
          b_, out.v, ra, cb, [&](ValueId i, ValueId j, ValueId acc) {
            const ValueId s = dyn_1d_loop(
                b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
                  return b_.binary(
                      BinaryOp::Add, sum,
                      b_.binary(BinaryOp::Mul, read_a(i, k), read_b(k, j)));
                });
            return b_.dyn_store(acc, {i, j}, s);
          });
      return out;
    }
    Val out = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {ra}, false,
                            DynInitKind::Zero);
    out.v = dyn_1d_loop(b_, out.v, ra, [&](ValueId i, ValueId acc) {
      const ValueId s =
          dyn_1d_loop(b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
            return b_.binary(
                BinaryOp::Add, sum,
                b_.binary(BinaryOp::Mul, read_a(i, k), read_b(k, c0())));
          });
      return b_.dyn_store(acc, {i}, s);
    });
    return out;
  }
  if (b_mat) {
    Val out = dyn_alloc_val(ViewKind::RowVector, ViewKind::Flat, {cb}, false,
                            DynInitKind::Zero);
    out.v = dyn_1d_loop(b_, out.v, cb, [&](ValueId j, ValueId acc) {
      const ValueId s =
          dyn_1d_loop(b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
            return b_.binary(
                BinaryOp::Add, sum,
                b_.binary(BinaryOp::Mul, read_a(c0(), k), read_b(k, j)));
          });
      return b_.dyn_store(acc, {j}, s);
    });
    return out;
  }
  // row_vector * vector -> scalar dot product
  const ValueId s =
      dyn_1d_loop(b_, b_.constant(0.0), ka, [&](ValueId k, ValueId sum) {
        return b_.binary(
            BinaryOp::Add, sum,
            b_.binary(BinaryOp::Mul, read_a(c0(), k), read_b(k, c0())));
      });
  return make_val(s);
}

optional<Val> Lowerer::try_dyn_elementwise(const Expr& e) {
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty() || e.args.size() > 3)
    return nullopt;
  if (!is_elementwise_slice_funapp(e)) return nullopt;
  if (should_prefer_unroll(UnrollSite::DynSlice) &&
      !any_arg_may_contain_dyn(e, false))
    return nullopt;
  if (!any_arg_may_contain_dyn(e, true)) return nullopt;

  bool any_dyn = false;
  vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
  if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
  size_t shape_idx = 0;
  for (size_t k = 0; k < args.size(); ++k)
    if (args[k].is_dyn()) shape_idx = k;
  const Val& shape = args[shape_idx];
  const bool out_int = e.unsized.leaf == UnsizedLeaf::Int;
  for (size_t k = 0; k < args.size(); ++k) {
    if (!args[k].scalar())
      check_dyn_shape_eq(args[k], shape,
                         e.name + ": dynamic operands differ in size");
    if (!args[k].is_int) args[k] = to_real(args[k]);
    if (!args[k].scalar() && !args[k].is_dyn())
      args[k] = to_dyn(args[k], natural_dyn_rank(args[k]),
                       args[k].is_int ? Elem::I32 : Elem::F64);
  }
  const uint8_t rk = shape.dyn_rank();
  vector<ValueId> dims;
  dims.reserve(rk);
  for (uint32_t d = 0; d < rk; ++d) dims.push_back(b_.dyn_dim(shape.v, d));
  Val out =
      dyn_alloc_val(shape.kind, shape.leaf, dims, out_int, DynInitKind::Zero,
                    ValueId{}, shape.raw_dims().size());

  const auto emit_scalar_op = [&](const vector<Val>& s_args) -> ValueId {
    TempBindingGuard guard(*this);
    vector<Expr> call_args;
    call_args.reserve(s_args.size());
    for (size_t k = 0; k < s_args.size(); ++k) {
      const string tnm =
          "__d_" + to_string(k) + "_" + to_string((uintptr_t)this & 0xFFFFu);
      const bool ad = autodiff(e.args[k]);
      guard.bind(tnm, Binding{s_args[k], ad}, ad);
      call_args.push_back(make_temp_var_expr(tnm, s_args[k].is_int, false, ad));
    }
    Val r = call(make_scalar_call_expr(e, std::move(call_args), false));
    ValueId rv = materialize(out_int ? r : to_real(r));
    if (out_int && m_.type(rv).elem != Elem::I32) rv = to_i32(b_, rv);
    if (!out_int && m_.type(rv).elem != Elem::F64) rv = to_f64(b_, rv);
    return rv;
  };
  const auto load_arg = [&](const Val& v, const vector<ValueId>& idx) -> Val {
    if (v.scalar()) return v;
    if (v.is_dyn()) {
      Val sv;
      sv.is_int = v.is_int;
      sv.v = b_.dyn_load(v.v, idx);
      return sv;
    }
    const ValueId off =
        idx.size() == 1
            ? idx[0]
            : mat_offset_2d(b_, idx[0], idx[1], i32_k(b_, v.static_rows()));
    Val sv;
    sv.is_int = v.is_int;
    ValueId e0 = b_.extract(materialize(v), {off});
    sv.v = v.is_int ? to_i32(b_, e0) : e0;
    return sv;
  };
  if (rk == 1) {
    out.v = dyn_1d_loop(b_, out.v, dims[0], [&](ValueId i, ValueId acc) {
      vector<Val> sa;
      sa.reserve(args.size());
      for (const Val& a : args) sa.push_back(load_arg(a, {i}));
      return b_.dyn_store(acc, {i}, emit_scalar_op(sa));
    });
    return out;
  }
  if (rk == 2) {
    out.v = dyn_mat_2d_loop(
        b_, out.v, dims[0], dims[1], [&](ValueId i, ValueId j, ValueId acc) {
          vector<Val> sa;
          sa.reserve(args.size());
          for (const Val& a : args) sa.push_back(load_arg(a, {i, j}));
          return b_.dyn_store(acc, {i, j}, emit_scalar_op(sa));
        });
    return out;
  }
  if (rk >= 3 && rk <= kMaxDynRank) {
    vector<ValueId> idxs(rk);
    auto rec = [&](auto&& self, uint32_t d, ValueId acc) -> ValueId {
      if (d == rk) {
        vector<Val> sa;
        sa.reserve(args.size());
        for (const Val& a : args) sa.push_back(load_arg(a, idxs));
        return b_.dyn_store(acc, idxs, emit_scalar_op(sa));
      }
      return dyn_1d_loop(b_, acc, dims[d], [&](ValueId t, ValueId cur) {
        idxs[d] = t;
        return self(self, d + 1, cur);
      });
    };
    out.v = rec(rec, 0, out.v);
    return out;
  }
  refuse("dynamic elementwise op unsupported for rank > " +
         to_string(kMaxDynRank));
}

optional<Val> Lowerer::try_dyn_density(const Expr& e, const DensitySpec* spec,
                                       const vector<Val>& evaluated) {
  const string& dnm = e.name;
  const bool propto = propto_active(e);
  // Dynamic multinomial_logit_lpmf/lupmf/log(y | beta)
  if ((dnm == "multinomial_logit_lpmf" || dnm == "multinomial_logit_lupmf" ||
       dnm == "multinomial_logit_log") &&
      evaluated.size() == 2 && !evaluated[0].scalar()) {
    const Val y = to_dyn(evaluated[0], 1, Elem::I32);
    const Val beta = to_dyn(to_real(evaluated[1]), 1, Elem::F64);
    const ValueId K = b_.dyn_dim(y.v, 0);
    const ValueId Kb = b_.dyn_dim(beta.v, 0);
    reject_if_args(
        b_, b_.cmp(CmpOp::Ne, K, Kb), MessageError::InvalidArgument,
        {dnm + ": Size of number of trials variable (",
         ") and rows of log-probabilities parameter (", ") must match in size"},
        {K, Kb}, true);
    (void)dyn_1d_loop(b_, c0(), K, [&](ValueId k, ValueId acc) {
      const ValueId yk = b_.dyn_load(y.v, {k});
      reject_if_args(b_, b_.cmp(CmpOp::Lt, yk, c0()), MessageError::Domain,
                     {dnm + ": Number of trials variable is ",
                      ", but must be nonnegative!"},
                     {yk}, true);
      return acc;
    });
    (void)dyn_1d_loop(b_, c0(), K, [&](ValueId k, ValueId acc) {
      const ValueId bk = b_.dyn_load(beta.v, {k});
      const ValueId bad_b =
          b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, bk),
                                        b_.constant(INFINITY)));
      reject_if_args(
          b_, bad_b, MessageError::Domain,
          {dnm + ": log-probabilities parameter is ", ", but must be finite"},
          {bk});
      return acc;
    });
    const bool inc_beta = !propto || autodiff(e.args[1]);
    return make_val(if_one(
        b_, b_.cmp(CmpOp::Gt, K, c0()),
        [&]() {
          const ValueId mx = dyn_1d_loop(
              b_, b_.dyn_load(beta.v, {c0()}), K, [&](ValueId k, ValueId acc) {
                return b_.binary(BinaryOp::Fmax, acc, b_.dyn_load(beta.v, {k}));
              });
          const ValueId sum_exp =
              dyn_1d_loop(b_, b_.constant(0.0), K, [&](ValueId k, ValueId acc) {
                return b_.binary(
                    BinaryOp::Add, acc,
                    b_.unary(UnaryOp::Exp,
                             b_.binary(BinaryOp::Sub, b_.dyn_load(beta.v, {k}),
                                       mx)));
              });
          const ValueId lse =
              b_.binary(BinaryOp::Add, mx, b_.unary(UnaryOp::Log, sum_exp));
          const ValueId sum_y =
              dyn_1d_loop(b_, b_.constant(0.0), K, [&](ValueId k, ValueId acc) {
                return b_.binary(BinaryOp::Add, acc,
                                 to_f64(b_, b_.dyn_load(y.v, {k})));
              });
          const ValueId lp_beta =
              dyn_1d_loop(b_, b_.constant(0.0), K, [&](ValueId k, ValueId acc) {
                const ValueId yk = to_f64(b_, b_.dyn_load(y.v, {k}));
                const ValueId bk = b_.dyn_load(beta.v, {k});
                const ValueId lpk = b_.binary(BinaryOp::Sub, bk, lse);
                return b_.binary(
                    BinaryOp::Add, acc,
                    b_.select(b_.cmp(CmpOp::Eq, yk, b_.constant(0.0)),
                              b_.constant(0.0),
                              b_.binary(BinaryOp::Mul, yk, lpk)));
              });
          if (propto) return inc_beta ? lp_beta : b_.constant(0.0);
          const ValueId norm =
              b_.unary(UnaryOp::Lgamma,
                       b_.binary(BinaryOp::Add, sum_y, b_.constant(1.0)));
          const ValueId denom =
              dyn_1d_loop(b_, b_.constant(0.0), K, [&](ValueId k, ValueId acc) {
                const ValueId yk = to_f64(b_, b_.dyn_load(y.v, {k}));
                return b_.binary(
                    BinaryOp::Add, acc,
                    b_.unary(UnaryOp::Lgamma,
                             b_.binary(BinaryOp::Add, yk, b_.constant(1.0))));
              });
          return b_.binary(BinaryOp::Add, b_.binary(BinaryOp::Sub, norm, denom),
                           lp_beta);
        },
        [&]() { return b_.constant(0.0); }));
  }
  // Dynamic categorical_logit_lpmf/lupmf/log(y | beta)
  if ((dnm == "categorical_logit_lpmf" || dnm == "categorical_logit_lupmf" ||
       dnm == "categorical_logit_log") &&
      evaluated.size() == 2) {
    const Val beta = to_dyn(to_real(evaluated[1]), 1, Elem::F64);
    const ValueId K = b_.dyn_dim(beta.v, 0);
    const bool inc = !propto || autodiff(e.args[1]);
    (void)dyn_1d_loop(b_, c0(), K, [&](ValueId k, ValueId acc) {
      const ValueId bk = b_.dyn_load(beta.v, {k});
      const ValueId bad_b =
          b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, bk),
                                        b_.constant(INFINITY)));
      reject_if_args(b_, bad_b, MessageError::Domain,
                     {dnm + ": log odds parameter is ", ", but must be finite"},
                     {bk});
      return acc;
    });
    const auto eval_with_beta = [&](const auto& with_lse) -> ValueId {
      return if_one(
          b_, b_.cmp(CmpOp::Gt, K, c0()),
          [&]() {
            const ValueId mx =
                dyn_1d_loop(b_, b_.dyn_load(beta.v, {c0()}), K,
                            [&](ValueId k, ValueId acc) {
                              return b_.binary(BinaryOp::Fmax, acc,
                                               b_.dyn_load(beta.v, {k}));
                            });
            const ValueId sum_exp = dyn_1d_loop(
                b_, b_.constant(0.0), K, [&](ValueId k, ValueId acc) {
                  return b_.binary(
                      BinaryOp::Add, acc,
                      b_.unary(UnaryOp::Exp,
                               b_.binary(BinaryOp::Sub,
                                         b_.dyn_load(beta.v, {k}), mx)));
                });
            const ValueId lse =
                b_.binary(BinaryOp::Add, mx, b_.unary(UnaryOp::Log, sum_exp));
            return with_lse(lse);
          },
          [&]() { return b_.constant(0.0); });
    };
    const auto check_y = [&](ValueId yi) {
      const ValueId bad_y = b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, yi, c1()),
                                      b_.cmp(CmpOp::Gt, yi, K));
      reject_if_args(b_, bad_y, MessageError::Domain,
                     {dnm + ": y is ", ", but must be in [1, K]"}, {yi});
    };
    if (evaluated[0].scalar()) {
      const ValueId yi = materialize(evaluated[0]);
      check_y(yi);
      if (!inc) return make_val(b_.constant(0.0));
      return make_val(eval_with_beta([&](ValueId lse) {
        return b_.binary(BinaryOp::Sub, b_.dyn_load(beta.v, {i32_sub1(b_, yi)}),
                         lse);
      }));
    }
    const Val y = to_dyn(evaluated[0], 1, Elem::I32);
    const ValueId n = b_.dyn_dim(y.v, 0);
    (void)dyn_1d_loop(b_, c0(), n, [&](ValueId i, ValueId acc) {
      check_y(b_.dyn_load(y.v, {i}));
      return acc;
    });
    if (!inc) return make_val(b_.constant(0.0));
    return make_val(if_one(
        b_, b_.cmp(CmpOp::Gt, n, c0()),
        [&]() {
          return eval_with_beta([&](ValueId lse) {
            return dyn_1d_loop(
                b_, b_.constant(0.0), n, [&](ValueId i, ValueId acc) {
                  const ValueId yi = b_.dyn_load(y.v, {i});
                  return b_.binary(
                      BinaryOp::Add, acc,
                      b_.binary(BinaryOp::Sub,
                                b_.dyn_load(beta.v, {i32_sub1(b_, yi)}), lse));
                });
          });
        },
        [&]() { return b_.constant(0.0); }));
  }
  // Dynamic ordered_logistic_lpmf/lupmf/log(y | eta, c)
  if ((dnm == "ordered_logistic_lpmf" || dnm == "ordered_logistic_lupmf" ||
       dnm == "ordered_logistic_log") &&
      evaluated.size() == 3) {
    const Val c = to_dyn(to_real(evaluated[2]), 1, Elem::F64);
    const ValueId nm_cuts = b_.dyn_dim(c.v, 0);
    const ValueId K = i32_add(b_, nm_cuts, c1());
    const bool inc = !propto || autodiff(e.args[1]) || autodiff(e.args[2]);
    // Validate all cutpoints are finite and strictly ordered.
    (void)dyn_1d_loop(b_, c0(), nm_cuts, [&](ValueId k, ValueId acc) {
      const ValueId ck = b_.dyn_load(c.v, {k});
      const ValueId bad_c =
          b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, ck),
                                        b_.constant(INFINITY)));
      reject_if_args(b_, bad_c, MessageError::Domain,
                     {dnm + ": cutpoint is ", ", but must be finite"}, {ck});
      return acc;
    });
    (void)if_one(
        b_, b_.cmp(CmpOp::Gt, nm_cuts, c1()),
        [&]() {
          return dyn_1d_loop(
              b_, c0(), i32_sub1(b_, nm_cuts), [&](ValueId k, ValueId acc) {
                const ValueId ck = b_.dyn_load(c.v, {k});
                const ValueId ck1 = b_.dyn_load(c.v, {i32_add(b_, k, c1())});
                reject_if_args(
                    b_, b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Lt, ck, ck1)),
                    MessageError::Domain,
                    {dnm + ": cutpoints must be strictly ordered"});
                return acc;
              });
        },
        [&]() { return c0(); });
    const auto log_inv_logit = [&](ValueId z) {
      return b_.unary(UnaryOp::Neg,
                      b_.unary(UnaryOp::Log1pExp, b_.unary(UnaryOp::Neg, z)));
    };
    const auto log1m_inv_logit = [&](ValueId z) {
      return b_.unary(UnaryOp::Neg, b_.unary(UnaryOp::Log1pExp, z));
    };
    const auto check_eta_finite = [&](ValueId etai) {
      const ValueId eta_bad = b_.unary(
          UnaryOp::Not, b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, etai),
                               b_.constant(INFINITY)));
      reject_if_args(b_, eta_bad, MessageError::Domain,
                     {dnm + ": Location parameter is ", ", but must be finite"},
                     {etai});
    };
    const auto one_ol = [&](ValueId yi, ValueId etai) -> ValueId {
      check_eta_finite(etai);
      const ValueId bad_y = b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, yi, c1()),
                                      b_.cmp(CmpOp::Gt, yi, K));
      reject_if_args(b_, bad_y, MessageError::Domain,
                     {dnm + ": y is ", ", but must be in [1, K]"}, {yi});
      if (!inc) return b_.constant(0.0);
      // K == 1 (0 cutpoints): unique category has probability 1 (log p == 0).
      return if_one(
          b_, b_.cmp(CmpOp::Eq, nm_cuts, c0()),
          [&]() { return b_.constant(0.0); },
          [&]() {
            return if_one(
                b_, b_.cmp(CmpOp::Eq, yi, c1()),
                [&]() {
                  return log1m_inv_logit(
                      b_.binary(BinaryOp::Sub, etai, b_.dyn_load(c.v, {c0()})));
                },
                [&]() {
                  return if_one(
                      b_, b_.cmp(CmpOp::Eq, yi, K),
                      [&]() {
                        return log_inv_logit(b_.binary(
                            BinaryOp::Sub, etai,
                            b_.dyn_load(c.v, {i32_sub1(b_, nm_cuts)})));
                      },
                      [&]() {
                        // Stable Stan Math interior formula:
                        //   log_inv_logit(eta - lo) + log1m_inv_logit(eta - hi)
                        //   + log1m_exp(lo - hi)
                        const ValueId lo_idx =
                            b_.binary(BinaryOp::ISub, yi, b_.constant_i32(2));
                        const ValueId hi_idx = i32_sub1(b_, yi);
                        const ValueId lo = b_.dyn_load(c.v, {lo_idx});
                        const ValueId hi = b_.dyn_load(c.v, {hi_idx});
                        const ValueId t1 =
                            log_inv_logit(b_.binary(BinaryOp::Sub, etai, lo));
                        const ValueId t2 =
                            log1m_inv_logit(b_.binary(BinaryOp::Sub, etai, hi));
                        const ValueId log1m_exp_lohi = b_.unary(
                            UnaryOp::Log,
                            b_.unary(
                                UnaryOp::Neg,
                                b_.unary(UnaryOp::Expm1,
                                         b_.binary(BinaryOp::Sub, lo, hi))));
                        return b_.binary(BinaryOp::Add,
                                         b_.binary(BinaryOp::Add, t1, t2),
                                         log1m_exp_lohi);
                      });
                });
          });
    };
    const bool y_sc = evaluated[0].scalar();
    const bool eta_sc = evaluated[1].scalar();
    if (y_sc && eta_sc) {
      return make_val(one_ol(materialize(evaluated[0]),
                             materialize(to_real(evaluated[1]))));
    }
    const Val y = y_sc ? evaluated[0] : to_dyn(evaluated[0], 1, Elem::I32);
    const Val eta =
        eta_sc ? evaluated[1] : to_dyn(to_real(evaluated[1]), 1, Elem::F64);
    const ValueId n = y_sc ? b_.dyn_dim(eta.v, 0) : b_.dyn_dim(y.v, 0);
    if (!y_sc && !eta_sc) {
      reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(eta.v, 0)),
                     MessageError::InvalidArgument,
                     {dnm + ": y and eta dimensions must match"});
    }
    // Validate scalar eta even when y is empty (and before propto pruning).
    if (eta_sc) check_eta_finite(materialize(to_real(eta)));
    const ValueId lp =
        dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId i, ValueId acc) {
          const ValueId yi = y_sc ? materialize(y) : b_.dyn_load(y.v, {i});
          const ValueId etai =
              eta_sc ? materialize(to_real(eta)) : b_.dyn_load(eta.v, {i});
          return b_.binary(BinaryOp::Add, acc, one_ol(yi, etai));
        });
    return make_val(lp);
  }
  // Dynamic dirichlet_lpdf/lupdf/log(theta | alpha)
  if ((dnm == "dirichlet_lpdf" || dnm == "dirichlet_lupdf" ||
       dnm == "dirichlet_log") &&
      evaluated.size() == 2) {
    const Val theta = to_dyn(to_real(evaluated[0]), 1, Elem::F64);
    const Val alpha = to_dyn(to_real(evaluated[1]), 1, Elem::F64);
    const ValueId n = b_.dyn_dim(theta.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(alpha.v, 0)),
                   MessageError::InvalidArgument,
                   {dnm + ": dimensions must match"});
    reject_if_args(b_, b_.cmp(CmpOp::Eq, n, c0()),
                   MessageError::InvalidArgument,
                   {dnm + ": size must be positive"});
    const bool inc_alpha = !propto || autodiff(e.args[1]);
    const bool inc_theta =
        !propto || autodiff(e.args[0]) || autodiff(e.args[1]);
    // Validate alpha (positive finite) before checking theta is a simplex,
    // matching Stan Math and runtime/stdlib/matrix/dirichlet.stanfunctions.
    const ValueId sum_a =
        dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
          const ValueId ak = b_.dyn_load(alpha.v, {k});
          const ValueId ak_bad = b_.binary(
              BinaryOp::Or,
              b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Gt, ak, b_.constant(0.0))),
              b_.cmp(CmpOp::Eq, ak, b_.constant(INFINITY)));
          reject_if_args(
              b_, ak_bad, MessageError::Domain,
              {dnm + ": alpha element is ", ", but must be positive finite"},
              {ak});
          return b_.binary(BinaryOp::Add, acc, ak);
        });
    const ValueId sum_th =
        dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
          const ValueId tk = b_.dyn_load(theta.v, {k});
          reject_if_args(
              b_,
              b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Ge, tk, b_.constant(0.0))),
              MessageError::Domain,
              {dnm + ": theta element is ", ", but must be >= 0"}, {tk});
          return b_.binary(BinaryOp::Add, acc, tk);
        });
    const ValueId simplex_bad = b_.unary(
        UnaryOp::Not,
        b_.cmp(CmpOp::Le,
               b_.unary(UnaryOp::Fabs,
                        b_.binary(BinaryOp::Sub, sum_th, b_.constant(1.0))),
               b_.constant(1e-8)));
    reject_if_args(b_, simplex_bad, MessageError::Domain,
                   {dnm + ": theta is not a valid simplex"});
    ValueId lp = b_.constant(0.0);
    if (inc_alpha) {
      // Cancellation-safe normalizer for max(alpha) < 0.1 matching stdlib
      // dirichlet_log_normalizer.
      const ValueId max_a = dyn_1d_loop(
          b_, b_.dyn_load(alpha.v, {c0()}), n, [&](ValueId k, ValueId acc) {
            return b_.binary(BinaryOp::Fmax, acc, b_.dyn_load(alpha.v, {k}));
          });
      const ValueId norm = if_one(
          b_, b_.cmp(CmpOp::Ge, max_a, b_.constant(0.1)),
          [&]() {
            const ValueId sum_lg_a = dyn_1d_loop(
                b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
                  return b_.binary(
                      BinaryOp::Add, acc,
                      b_.unary(UnaryOp::Lgamma, b_.dyn_load(alpha.v, {k})));
                });
            return b_.binary(BinaryOp::Sub, b_.unary(UnaryOp::Lgamma, sum_a),
                             sum_lg_a);
          },
          [&]() {
            const ValueId k_top = b_.for_loop(
                b_.constant_i32(1), i32_sub1(b_, n),
                {c0(), b_.dyn_load(alpha.v, {c0()})},
                [&](ValueId k, const vector<ValueId>& c) {
                  const ValueId ak = b_.dyn_load(alpha.v, {k});
                  const ValueId better = b_.cmp(CmpOp::Gt, ak, c[1]);
                  return vector<ValueId>{b_.select(better, k, c[0]),
                                         b_.select(better, ak, c[1])};
                })[0];
            const ValueId top = b_.dyn_load(alpha.v, {k_top});
            const ValueId q = dyn_1d_loop(
                b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
                  return b_.select(
                      b_.cmp(CmpOp::Eq, k, k_top), acc,
                      b_.binary(BinaryOp::Add, acc, b_.dyn_load(alpha.v, {k})));
                });
            const ValueId rest_lg = dyn_1d_loop(
                b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
                  return b_.select(
                      b_.cmp(CmpOp::Eq, k, k_top), acc,
                      b_.binary(BinaryOp::Add, acc,
                                b_.unary(UnaryOp::Lgamma,
                                         b_.dyn_load(alpha.v, {k}))));
                });
            const ValueId t1 = b_.unary(
                UnaryOp::Lgamma, b_.binary(BinaryOp::Add, b_.constant(1.0),
                                           b_.binary(BinaryOp::Add, top, q)));
            const ValueId t2 =
                b_.unary(UnaryOp::Lgamma,
                         b_.binary(BinaryOp::Add, b_.constant(1.0), top));
            const ValueId t3 =
                b_.unary(UnaryOp::Log1p, b_.binary(BinaryOp::Div, q, top));
            return b_.binary(
                BinaryOp::Sub,
                b_.binary(BinaryOp::Sub, b_.binary(BinaryOp::Sub, t1, t2), t3),
                rest_lg);
          });
      lp = b_.binary(BinaryOp::Add, lp, norm);
    }
    if (inc_theta) {
      const ValueId th_term =
          dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
            const ValueId tk = b_.dyn_load(theta.v, {k});
            const ValueId ak = b_.dyn_load(alpha.v, {k});
            return b_.binary(
                BinaryOp::Add, acc,
                b_.binary(BinaryOp::Mul,
                          b_.binary(BinaryOp::Sub, ak, b_.constant(1.0)),
                          b_.unary(UnaryOp::Log, tk)));
          });
      lp = b_.binary(BinaryOp::Add, lp, th_term);
    }
    return make_val(lp);
  }
  // Dynamic multi_student_t_lpdf/lupdf/log(y | nu, mu, Sigma)
  if ((dnm == "multi_student_t_lpdf" || dnm == "multi_student_t_lupdf" ||
       dnm == "multi_student_t_log") &&
      evaluated.size() == 4) {
    const Val y = to_dyn(to_real(evaluated[0]), 1, Elem::F64);
    const ValueId nu = materialize(to_real(evaluated[1]));
    const Val mu = to_dyn(to_real(evaluated[2]), 1, Elem::F64);
    const Val S = to_dyn(to_real(evaluated[3]), 2, Elem::F64);
    const ValueId n = b_.dyn_dim(y.v, 0);
    reject_if_args(b_, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(mu.v, 0)),
                   MessageError::InvalidArgument,
                   {dnm + ": y and mu dimensions must match"});
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, n, b_.dyn_dim(S.v, 0)),
                  b_.cmp(CmpOp::Ne, n, b_.dyn_dim(S.v, 1))),
        MessageError::InvalidArgument,
        {dnm + ": Sigma dimensions must match y"});
    const ValueId nu_bad = b_.binary(
        BinaryOp::Or,
        b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Gt, nu, b_.constant(0.0))),
        b_.cmp(CmpOp::Eq, nu, b_.constant(INFINITY)));
    reject_if_args(b_, nu_bad, MessageError::Domain,
                   {dnm + ": nu is ", ", but must be positive finite"}, {nu});
    const bool inc_quad = !propto || autodiff(e.args[0]) ||
                          autodiff(e.args[1]) || autodiff(e.args[2]) ||
                          autodiff(e.args[3]);
    const ValueId lp = if_one(
        b_, b_.cmp(CmpOp::Eq, n, c0()), [&]() { return b_.constant(0.0); },
        [&]() {
          // diff = y - mu (with finite mu and non-NaN y checks per Stan Math)
          Val diff = dyn_alloc_val(ViewKind::Vector, ViewKind::Flat, {n}, false,
                                   DynInitKind::Zero);
          diff.v = dyn_1d_loop(b_, diff.v, n, [&](ValueId k, ValueId acc) {
            const ValueId yk = b_.dyn_load(y.v, {k});
            const ValueId mk = b_.dyn_load(mu.v, {k});
            const ValueId mu_bad = b_.unary(
                UnaryOp::Not, b_.cmp(CmpOp::Lt, b_.unary(UnaryOp::Fabs, mk),
                                     b_.constant(INFINITY)));
            reject_if_args(
                b_, mu_bad, MessageError::Domain,
                {dnm + ": Location parameter is ", ", but must be finite"},
                {mk});
            const ValueId y_bad =
                b_.unary(UnaryOp::Not, b_.cmp(CmpOp::Eq, yk, yk));
            reject_if_args(
                b_, y_bad, MessageError::Domain,
                {dnm + ": Random variable is ", ", but must not be nan"}, {yk});
            return b_.dyn_store(acc, {k}, b_.binary(BinaryOp::Sub, yk, mk));
          });
          // L = cholesky_decompose(S)
          KernelSite chol_site;
          if (!bind_kernel_site(OP_CHOLESKY, 0, {1}, 1, {1}, nullptr,
                                &chol_site))
            refuse("cholesky_decompose kernel unavailable");
          chol_site.adjoint_mask = autodiff(e.args[3]) ? 1 : 0;
          const uint32_t csid = b_.add_site(std::move(chol_site));
          const ValueId L_v =
              b_.call_kernel(csid, {S.v}, {Type::dyn_mat(Elem::F64)})[0];
          // z = mdivide_left_tri_low(L, diff)
          KernelSite tri_site;
          if (!bind_kernel_site(OP_MDIVIDE_LEFT_TRI_LOW, 0, {1, 1}, 1, {1, 1},
                                nullptr, &tri_site))
            refuse("mdivide_left_tri_low kernel unavailable");
          tri_site.adjoint_mask =
              (uint8_t)((autodiff(e.args[3]) ? 1u : 0u) |
                        ((autodiff(e.args[0]) || autodiff(e.args[2])) ? 2u
                                                                      : 0u));
          const uint32_t tsid = b_.add_site(std::move(tri_site));
          const ValueId z_v = b_.call_kernel(tsid, {L_v, diff.v},
                                             {Type::dyn_vec(Elem::F64)})[0];
          // log_det_S = 2 * sum_i log(L[i, i])
          const ValueId log_det_half =
              dyn_1d_loop(b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
                return b_.binary(
                    BinaryOp::Add, acc,
                    b_.unary(UnaryOp::Log, b_.dyn_load(L_v, {k, k})));
              });
          const ValueId kf = to_f64(b_, n);
          const ValueId half = b_.constant(0.5);
          const ValueId half_nu = b_.binary(BinaryOp::Mul, half, nu);
          const ValueId half_nu_k =
              b_.binary(BinaryOp::Mul, half, b_.binary(BinaryOp::Add, nu, kf));
          ValueId lp_in = b_.constant(0.0);
          if (!propto || autodiff(e.args[1])) {
            lp_in = b_.binary(
                BinaryOp::Add, lp_in,
                b_.binary(BinaryOp::Sub, b_.unary(UnaryOp::Lgamma, half_nu_k),
                          b_.unary(UnaryOp::Lgamma, half_nu)));
            lp_in = b_.binary(
                BinaryOp::Sub, lp_in,
                b_.binary(BinaryOp::Mul, b_.binary(BinaryOp::Mul, half, kf),
                          b_.unary(UnaryOp::Log, nu)));
          }
          if (!propto) {
            lp_in = b_.binary(
                BinaryOp::Sub, lp_in,
                b_.binary(BinaryOp::Mul, b_.binary(BinaryOp::Mul, half, kf),
                          b_.constant(std::log(M_PI))));
          }
          if (!propto || autodiff(e.args[3]))
            lp_in = b_.binary(BinaryOp::Sub, lp_in, log_det_half);
          if (inc_quad) {
            const ValueId quad = dyn_1d_loop(
                b_, b_.constant(0.0), n, [&](ValueId k, ValueId acc) {
                  const ValueId zk = b_.dyn_load(z_v, {k});
                  return b_.binary(BinaryOp::Add, acc,
                                   b_.binary(BinaryOp::Mul, zk, zk));
                });
            lp_in = b_.binary(
                BinaryOp::Sub, lp_in,
                b_.binary(BinaryOp::Mul, half_nu_k,
                          b_.unary(UnaryOp::Log1p,
                                   b_.binary(BinaryOp::Div, quad, nu))));
          }
          return lp_in;
        });
    return make_val(lp);
  }
  const bool is_cdf_prod =
      spec && spec->shape == DensityShape::Plain && !spec->glm_layout &&
      spec->vectorized_vector_args == 0 && (int)e.args.size() == spec->arity &&
      ((dnm.size() >= 4 && dnm.compare(dnm.size() - 4, 4, "_cdf") == 0) ||
       (dnm.size() >= 5 && dnm.compare(dnm.size() - 5, 5, "_ccdf") == 0));
  if (!spec || (!is_slice_loop_density(*spec, e) && !is_cdf_prod))
    return nullopt;
  ValueId rt_len;
  vector<bool> is_container(evaluated.size(), false);
  vector<bool> orig_ad(evaluated.size(), false);
  for (size_t j = 0; j < evaluated.size(); ++j) {
    orig_ad[j] = autodiff(e.args[j]);
    const Val& v = evaluated[j];
    if (v.scalar()) continue;
    if (!is_1d_container(v)) return nullopt;
    is_container[j] = true;
    const ValueId len = runtime_len(v);
    if (!rt_len.valid()) {
      rt_len = len;
    } else {
      reject_if_args(b_, b_.cmp(CmpOp::Ne, rt_len, len),
                     MessageError::InvalidArgument,
                     {e.name + ": dynamic container sizes do not match"});
    }
  }
  if (!rt_len.valid()) return nullopt;
  const auto run_with_temps = [&](const vector<Val>& lane_vals,
                                  const vector<bool>& as_empty) -> ValueId {
    TempBindingGuard guard(*this);
    vector<Expr> call_args;
    call_args.reserve(lane_vals.size());
    for (size_t j = 0; j < lane_vals.size(); ++j) {
      const string nm =
          "\x01"
          "dd_" +
          to_string(j);
      const bool ad = orig_ad[j];
      guard.bind(nm, Binding{lane_vals[j], ad}, ad);
      call_args.push_back(make_temp_var_expr(nm, is_density_int_arg(*spec, j),
                                             as_empty[j], ad));
    }
    return materialize(to_real(
        density(make_scalar_call_expr(e, std::move(call_args)), *spec)));
  };
  const auto load_lane = [&](size_t j, ValueId k) -> Val {
    const Val& v = evaluated[j];
    if (v.is_dyn()) {
      Val sv;
      sv.is_int = is_density_int_arg(*spec, j);
      ValueId el = b_.dyn_load(v.v, {k});
      if (sv.is_int && m_.type(el).elem != Elem::I32) el = to_i32(b_, el);
      if (!sv.is_int && m_.type(el).elem != Elem::F64) el = to_f64(b_, el);
      sv.v = el;
      return sv;
    }
    Val sv;
    sv.is_int = is_density_int_arg(*spec, j);
    ValueId el = b_.extract(materialize(v), {k});
    if (sv.is_int && m_.type(el).elem != Elem::I32) el = to_i32(b_, el);
    sv.v = el;
    return sv;
  };
  const ValueId is_nonempty = b_.cmp(CmpOp::Gt, rt_len, c0());
  const ValueId nm1 = i32_sub1(b_, rt_len);
  const auto eval_lane = [&](ValueId k) {
    vector<Val> lv;
    vector<bool> ae(evaluated.size(), false);
    lv.reserve(evaluated.size());
    for (size_t j = 0; j < evaluated.size(); ++j)
      lv.push_back(is_container[j] ? load_lane(j, k) : evaluated[j]);
    return run_with_temps(lv, ae);
  };
  const auto eval_empty = [&] {
    vector<Val> lv;
    vector<bool> ae(evaluated.size(), false);
    lv.reserve(evaluated.size());
    for (size_t j = 0; j < evaluated.size(); ++j) {
      if (is_container[j]) {
        ae[j] = true;
        lv.push_back(make_empty_density_arg(is_density_int_arg(*spec, j)));
      } else {
        lv.push_back(evaluated[j]);
      }
    }
    return run_with_temps(lv, ae);
  };
  const ValueId total =
      is_cdf_prod
          ? if_one(
                b_, is_nonempty,
                [&] {
                  return for_one(b_, c0(), nm1, b_.constant(1.0),
                                 [&](ValueId k, ValueId carried) {
                                   return b_.binary(BinaryOp::Mul, carried,
                                                    eval_lane(k));
                                 });
                },
                eval_empty)
          : emit_sum_loop_or_empty(b_, is_nonempty, c0(), nm1, eval_lane,
                                   eval_empty);
  return make_val(total);
}

optional<Val> Lowerer::try_dyn_rep_append(const Expr& e,
                                          const BuiltinSpec& slice,
                                          const Val& a) {
  if (in_prepare_data_) return nullopt;
  const bool integer = e.unsized.leaf == UnsizedLeaf::Int;
  const auto is_rep = slice.slice == BuiltinSlice::RepVector ||
                      slice.slice == BuiltinSlice::RepRowVector ||
                      slice.slice == BuiltinSlice::RepMatrix ||
                      slice.slice == BuiltinSlice::RepArray;
  const bool append = builtin_slice_is_append(slice.slice);
  if (is_rep) {
    bool any_rt_ext = false;
    vector<Val> exts;
    for (size_t k = 1; k < e.args.size(); ++k) {
      Val ev = eval_extent_int(e.args[k]);
      if (!is_int_scalar(ev)) return nullopt;
      if (!ev.known) any_rt_ext = true;
      exts.push_back(ev);
    }
    if (!any_rt_ext && !a.is_dyn()) return nullopt;
    if (slice.slice == BuiltinSlice::RepVector ||
        slice.slice == BuiltinSlice::RepRowVector ||
        (slice.slice == BuiltinSlice::RepArray && e.args.size() == 2)) {
      if (!a.scalar()) return nullopt;
      const bool is_arr = slice.slice == BuiltinSlice::RepArray;
      const ViewKind kind = is_arr ? ViewKind::Array
                            : slice.slice == BuiltinSlice::RepVector
                                ? ViewKind::Vector
                                : ViewKind::RowVector;
      const bool out_int = is_arr && integer;
      return dyn_alloc_val(kind, ViewKind::Flat, {materialize(exts[0])},
                           out_int, DynInitKind::ScalarFill,
                           materialize(out_int ? a : to_real(a)),
                           is_arr ? 1 : 0);
    }
    if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 3 &&
        a.scalar()) {
      return dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat,
                           {materialize(exts[0]), materialize(exts[1])}, false,
                           DynInitKind::ScalarFill, materialize(to_real(a)));
    }
    if (slice.slice == BuiltinSlice::RepMatrix && e.args.size() == 2 &&
        is_vec_or_row(a.kind)) {
      const bool by_rows = a.kind == ViewKind::RowVector;
      const Val da = to_dyn(a, 1, Elem::F64);
      const ValueId cnt =
          dyn_check_nonneg_dim(materialize(exts[0]), "rep_matrix");
      const ValueId rr = by_rows ? cnt : b_.dyn_dim(da.v, 0);
      const ValueId cc = by_rows ? b_.dyn_dim(da.v, 0) : cnt;
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {rr, cc}, false,
                              DynInitKind::Zero);
      out.v = dyn_mat_2d_loop(
          b_, out.v, rr, cc, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc, {i, j},
                                b_.dyn_load(da.v, {by_rows ? j : i}));
          });
      return out;
    }
    return nullopt;
  }
  if (append) {
    if (!a.is_dyn() && !may_contain_dyn(e.args[1], true)) return nullopt;
    const Val b = expr(e.args[1]);
    if (!a.is_dyn() && !b.is_dyn()) return nullopt;
    const bool is_arr_app = slice.slice == BuiltinSlice::AppendArray;
    const bool by_row = slice.slice == BuiltinSlice::AppendRow;
    const bool out_int = is_arr_app && integer;
    const Elem elem = out_int ? Elem::I32 : Elem::F64;
    const auto elem_1d = [&](const Val& v, ValueId k) -> ValueId {
      if (v.scalar()) {
        ValueId sv = materialize(out_int ? v : to_real(v));
        return out_int && m_.type(sv).elem != Elem::I32 ? to_i32(b_, sv) : sv;
      }
      ValueId el =
          v.is_dyn() ? b_.dyn_load(v.v, {k}) : b_.extract(materialize(v), {k});
      if (out_int && m_.type(el).elem != Elem::I32) el = to_i32(b_, el);
      if (!out_int && m_.type(el).elem != Elem::F64) el = to_f64(b_, el);
      return el;
    };
    const bool both_1d_or_s =
        (a.scalar() || is_1d_container(a)) &&
        (b.scalar() || is_1d_container(b)) &&
        (is_arr_app ||
         (by_row ? (!a.scalar() && a.kind == ViewKind::Vector) ||
                       (!b.scalar() && b.kind == ViewKind::Vector)
                 : (!a.scalar() && a.kind == ViewKind::RowVector) ||
                       (!b.scalar() && b.kind == ViewKind::RowVector)));
    if (both_1d_or_s) {
      const ValueId na = a.scalar() ? c1() : runtime_len(a);
      const ValueId nb = b.scalar() ? c1() : runtime_len(b);
      const ViewKind ok = is_arr_app ? ViewKind::Array
                          : by_row   ? ViewKind::Vector
                                     : ViewKind::RowVector;
      Val out =
          dyn_alloc_val(ok, ViewKind::Flat, {i32_add(b_, na, nb)}, out_int,
                        DynInitKind::Zero, ValueId{}, is_arr_app ? 1 : 0);
      out.v = dyn_1d_loop(b_, out.v, na, [&](ValueId k, ValueId acc) {
        return b_.dyn_store(acc, {k}, elem_1d(a, k));
      });
      out.v = dyn_1d_loop(b_, out.v, nb, [&](ValueId k, ValueId acc) {
        return b_.dyn_store(acc, {i32_add(b_, na, k)}, elem_1d(b, k));
      });
      return out;
    }
    if (!is_arr_app) {
      const auto mat_rc = [&](const Val& v) -> pair<ValueId, ValueId> {
        if (v.kind == ViewKind::Matrix)
          return {runtime_rows(v), runtime_cols(v)};
        if (v.kind == ViewKind::RowVector) return {c1(), runtime_len(v)};
        if (v.scalar()) return {c1(), c1()};
        return {runtime_len(v), c1()};
      };
      const pair<ValueId, ValueId> rca = mat_rc(a);
      const pair<ValueId, ValueId> rcb = mat_rc(b);
      const ValueId ra = rca.first, ca = rca.second;
      const ValueId rb = rcb.first, cb = rcb.second;
      if (by_row)
        reject_if_args(b_, b_.cmp(CmpOp::Ne, ca, cb),
                       MessageError::InvalidArgument,
                       {e.name + ": columns must match"});
      else
        reject_if_args(b_, b_.cmp(CmpOp::Ne, ra, rb),
                       MessageError::InvalidArgument,
                       {e.name + ": rows must match"});
      const ValueId rr = by_row ? i32_add(b_, ra, rb) : ra;
      const ValueId cc = by_row ? ca : i32_add(b_, ca, cb);
      const auto rd = [&](const Val& v, ValueId i, ValueId j) {
        if (v.scalar()) return materialize(to_real(v));
        const Val dv = to_dyn(v, v.kind == ViewKind::Matrix ? 2 : 1, elem);
        if (v.kind == ViewKind::Matrix) return b_.dyn_load(dv.v, {i, j});
        return b_.dyn_load(dv.v, {v.kind == ViewKind::RowVector ? j : i});
      };
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {rr, cc}, false,
                              DynInitKind::Zero);
      out.v = dyn_mat_2d_loop(b_, out.v, ra, ca,
                              [&](ValueId i, ValueId j, ValueId acc) {
                                return b_.dyn_store(acc, {i, j}, rd(a, i, j));
                              });
      out.v = dyn_mat_2d_loop(
          b_, out.v, rb, cb, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc,
                                {by_row ? i32_add(b_, ra, i) : i,
                                 by_row ? j : i32_add(b_, ca, j)},
                                rd(b, i, j));
          });
      return out;
    }
    return nullopt;
  }
  // Static 1D base with runtime head/tail/segment bounds -> dynamic view.
  if (!a.is_dyn() && !in_prepare_data_ && !a.scalar() && is_1d_container(a) &&
      !should_prefer_unroll(UnrollSite::DynSlice) &&
      (e.name == "head" || e.name == "tail" || e.name == "segment")) {
    bool any_rt_bound = false;
    for (size_t k = 1; k < e.args.size(); ++k)
      if (!is_pure_static_known_int(e.args[k])) any_rt_bound = true;
    if (any_rt_bound) {
      const Val da = to_dyn(a, 1, a.is_int ? Elem::I32 : Elem::F64);
      return try_dyn_rep_append(e, slice, da);
    }
  }
  // Unary dynamic transforms: transpose, reverse, to_vector, to_row_vector,
  // to_array_1d, head, tail, segment.
  if (!a.is_dyn()) return nullopt;
  if (slice.slice == BuiltinSlice::Transpose) {
    if (is_vec_or_row(a.kind)) {
      Val out = a;
      out.kind =
          a.kind == ViewKind::Vector ? ViewKind::RowVector : ViewKind::Vector;
      return out;
    }
    if (a.kind == ViewKind::Matrix) {
      const ValueId rr = b_.dyn_dim(a.v, 0), cc = b_.dyn_dim(a.v, 1);
      Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {cc, rr},
                              a.is_int, DynInitKind::Zero);
      out.v = dyn_mat_2d_loop(
          b_, out.v, rr, cc, [&](ValueId i, ValueId j, ValueId acc) {
            return b_.dyn_store(acc, {j, i}, b_.dyn_load(a.v, {i, j}));
          });
      return out;
    }
  }
  if (e.name == "to_vector" || e.name == "to_row_vector" ||
      e.name == "to_array_1d") {
    const ViewKind ok = e.name == "to_vector"       ? ViewKind::Vector
                        : e.name == "to_row_vector" ? ViewKind::RowVector
                                                    : ViewKind::Array;
    if (a.dyn_rank() == 1) {
      Val out = a;
      out.kind = ok;
      out.set_raw_dims(ok == ViewKind::Array ? vector<int64_t>{0}
                                             : vector<int64_t>{});
      return out;
    }
    if (a.dyn_rank() == 2 && a.kind == ViewKind::Matrix) {
      const ValueId rr = b_.dyn_dim(a.v, 0), cc = b_.dyn_dim(a.v, 1);
      const ValueId tot = b_.binary(BinaryOp::IMul, rr, cc);
      Val out =
          dyn_alloc_val(ok, ViewKind::Flat, {tot}, integer, DynInitKind::Zero,
                        ValueId{}, ok == ViewKind::Array ? 1 : 0);
      out.v = dyn_mat_2d_loop(
          b_, out.v, rr, cc, [&](ValueId i, ValueId j, ValueId acc) {
            const ValueId off =
                i32_add(b_, b_.binary(BinaryOp::IMul, j, rr), i);
            return b_.dyn_store(acc, {off}, b_.dyn_load(a.v, {i, j}));
          });
      return out;
    }
  }
  if (e.name == "head" && e.args.size() == 2 && a.dyn_rank() == 1) {
    const ValueId len = b_.dyn_dim(a.v, 0);
    ValueId n = materialize(eval_extent_int(e.args[1]));
    const ValueId bad_n = b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, n, c0()),
                                    b_.cmp(CmpOp::Gt, n, len));
    n = reject_if_args_pass(b_, bad_n, n, MessageError::OutOfRange,
                            {"head: n ", " out of range"}, {n}, true);
    return make_dyn_val(
        b_.dyn_view(a.v, c0(), n, a.is_int ? Elem::I32 : Elem::F64), a.kind,
        ViewKind::Flat, 1, a.is_int, a.kind == ViewKind::Array ? 1 : 0);
  }
  if (e.name == "tail" && e.args.size() == 2 && a.dyn_rank() == 1) {
    const ValueId len = b_.dyn_dim(a.v, 0);
    ValueId n = materialize(eval_extent_int(e.args[1]));
    const ValueId bad_n = b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Lt, n, c0()),
                                    b_.cmp(CmpOp::Gt, n, len));
    n = reject_if_args_pass(b_, bad_n, n, MessageError::OutOfRange,
                            {"tail: n ", " out of range"}, {n}, true);
    const ValueId lo0 = b_.binary(BinaryOp::ISub, len, n);
    return make_dyn_val(
        b_.dyn_view(a.v, lo0, n, a.is_int ? Elem::I32 : Elem::F64), a.kind,
        ViewKind::Flat, 1, a.is_int, a.kind == ViewKind::Array ? 1 : 0);
  }
  if (e.name == "segment" && e.args.size() == 3 && a.dyn_rank() == 1) {
    const ValueId len = b_.dyn_dim(a.v, 0);
    ValueId pos = materialize(eval_extent_int(e.args[1]));
    ValueId n = materialize(eval_extent_int(e.args[2]));
    const ValueId bad_pos =
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Le, pos, c0()),
                  b_.cmp(CmpOp::Gt, pos, len));
    pos = reject_if_args_pass(b_, bad_pos, pos, MessageError::Domain,
                              {"segment: i is ", ", but must be in [1, len]"},
                              {pos}, true);
    n = reject_if_args_pass(
        b_, b_.cmp(CmpOp::Lt, n, c0()), n, MessageError::Domain,
        {"segment: n is ", ", but must be >= 0"}, {n}, true);
    const ValueId lo0 = i32_sub1(b_, pos);
    const ValueId rem = b_.binary(BinaryOp::ISub, len, lo0);
    const ValueId bad_end = b_.binary(BinaryOp::And, b_.cmp(CmpOp::Gt, n, c0()),
                                      b_.cmp(CmpOp::Gt, n, rem));
    n = reject_if_args_pass(b_, bad_end, n, MessageError::Domain,
                            {"segment: i+n-1 exceeds vector size (n=", ")"},
                            {n}, true);
    return make_dyn_val(
        b_.dyn_view(a.v, lo0, n, a.is_int ? Elem::I32 : Elem::F64), a.kind,
        ViewKind::Flat, 1, a.is_int, a.kind == ViewKind::Array ? 1 : 0);
  }
  refuse_cat(e.name, ": unsupported operation on dynamic container");
}

optional<Val> Lowerer::try_dyn_matrix_fn(const Expr& e) {
  if (skip_bounded_expr_ == &e) return nullopt;
  if (e.fn_lib != Expr::Lib::StanLib || e.args.empty()) return nullopt;
  if (!any_arg_may_contain_dyn(e, true)) return nullopt;
  if (e.name == "diag_matrix" && e.args.size() == 1) {
    bool any_dyn = false;
    vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
    if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
    const Val v = to_dyn(to_real(args[0]), 1, Elem::F64);
    const ValueId n = b_.dyn_dim(v.v, 0);
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                            DynInitKind::Zero);
    out.v = dyn_1d_loop(b_, out.v, n, [&](ValueId i, ValueId acc) {
      return b_.dyn_store(acc, {i, i}, b_.dyn_load(v.v, {i}));
    });
    return out;
  }
  if (e.name == "quad_form_diag" && e.args.size() == 2) {
    bool any_dyn = false;
    vector<Val> args = eval_args_checked_dyn(e, &any_dyn);
    if (!any_dyn) return fallthrough_with_pre_eval(e, std::move(args));
    const Val M = to_dyn(to_real(args[0]), 2, Elem::F64);
    const Val v = to_dyn(to_real(args[1]), 1, Elem::F64);
    const ValueId n = b_.dyn_dim(v.v, 0);
    reject_if_args(
        b_,
        b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Ne, b_.dyn_dim(M.v, 0), n),
                  b_.cmp(CmpOp::Ne, b_.dyn_dim(M.v, 1), n)),
        MessageError::InvalidArgument,
        {"quad_form_diag: matrix and vector dimensions must match"});
    Val out = dyn_alloc_val(ViewKind::Matrix, ViewKind::Flat, {n, n}, false,
                            DynInitKind::Zero);
    out.v = dyn_mat_2d_loop(
        b_, out.v, n, n, [&](ValueId i, ValueId j, ValueId acc) {
          const ValueId val =
              b_.binary(BinaryOp::Mul,
                        b_.binary(BinaryOp::Mul, b_.dyn_load(v.v, {i}),
                                  b_.dyn_load(M.v, {i, j})),
                        b_.dyn_load(v.v, {j}));
          return b_.dyn_store(acc, {i, j}, val);
        });
    return out;
  }
  return nullopt;
}

ValueId Lowerer::runtime_rows(const Val& v) {
  if (v.is_dyn()) return dyn_dim(v, 0);
  return b_.constant_i32(
      (int32_t)(v.kind == ViewKind::Matrix ? v.raw_rows() : v.raw_len()));
}

ValueId Lowerer::runtime_cols(const Val& v) {
  if (v.is_dyn())
    return v.kind == ViewKind::Matrix && v.dyn_rank() >= 2 ? dyn_dim(v, 1)
                                                           : c1();
  return b_.constant_i32(
      (int32_t)(v.kind == ViewKind::Matrix ? v.raw_cols() : 1));
}

ValueId Lowerer::runtime_len(const Val& v) {
  if (v.is_dyn()) return dyn_len(v);
  if (v.kind == ViewKind::Matrix) return i32_k(b_, v.raw_len());
  return runtime_rows(v);
}

}  // namespace
}  // namespace ir
}  // namespace stanli
