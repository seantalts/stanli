// StanLIR IR builder (Builder methods declared in stanli/stanlir.hpp).
// Kept in its own translation unit without kernel-registry or Stan Math
// dependencies so pure IR/stage unit tests can link stanli_ir cleanly.
#include <stanli/stanlir.hpp>

#include <climits>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

// ---------------------------------------------------------------------------
// Builder

uint32_t Builder::begin_function(FunctionRole role) {
  Function f;
  f.role = role;
  f.body = RegionId{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  fn_ = (uint32_t)m_.functions.size();
  m_.functions.push_back(std::move(f));
  region_ = m_.functions[fn_].body;
  return fn_;
}

ValueId Builder::new_value(Type t) {
  ValueId v{(uint32_t)m_.types.size()};
  m_.types.push_back(t);
  return v;
}

ValueId Builder::param(Type t, bool static_var, bool active) {
  t.flags = static_cast<uint8_t>((t.flags & kMatrixLeaf) |
                                 (static_var ? kStaticVar : kNoTypeFlags));
  const ValueId v = new_value(t);
  Function& f = m_.functions[fn_];
  if (!active && f.param_active.empty())
    f.param_active.assign(f.params.size(), 1);
  f.params.push_back(v);
  if (!f.param_active.empty() || !active)
    f.param_active.push_back(active ? 1 : 0);
  return v;
}

void Builder::set_results(const std::vector<ValueId>& results) {
  m_.functions[fn_].results = results;
}

uint32_t Builder::add_site(KernelSite site) {
  m_.sites.push_back(std::move(site));
  return (uint32_t)m_.sites.size() - 1;
}

uint32_t Builder::add_message(std::string text) {
  m_.messages.push_back(std::move(text));
  return (uint32_t)m_.messages.size() - 1;
}

uint32_t Builder::add_message(const MessageSpec& spec) {
  std::string text;
  for (const std::string& chunk : spec.chunks) text += chunk;
  const uint32_t at = add_message(std::move(text));
  if (m_.message_specs.size() <= at) m_.message_specs.resize(at + 1);
  m_.message_specs[at] = spec;
  return at;
}

void Builder::message(OpKind kind, const MessageSpec& spec,
                      const std::vector<ValueId>& args) {
  if (kind != OpKind::Print && kind != OpKind::Reject &&
      kind != OpKind::FatalError)
    throw std::logic_error("StanLIR: not a message op");
  if (spec.shapes.size() != args.size())
    throw std::logic_error("StanLIR: message template takes " +
                           std::to_string(spec.shapes.size()) + " values");
  const uint8_t flags =
      kind == OpKind::Print ? kEffect : (uint8_t)(kEffect | kMayThrow);
  emit(kind, 0, args, {}, add_message(spec), 0, flags);
}

void Builder::unsupported_check(const MessageSpec& spec) {
  if (!spec.shapes.empty())
    throw std::logic_error(
        "StanLIR: an unsupported-program check has no "
        "values");
  emit(OpKind::Reject, 0, {}, {}, add_message(spec), 0, kMayThrow);
}

ValueId Builder::check_index(ValueId i, int64_t extent,
                             const std::string& label) {
  if (extent < 0 || extent > (int64_t)UINT32_MAX)
    throw std::logic_error("StanLIR: index extent out of range");
  uint16_t sub = 0;
  if (!label.empty()) {
    const uint32_t at = add_message(label);
    if (at >= UINT16_MAX) throw std::logic_error("StanLIR: too many messages");
    sub = (uint16_t)(at + 1);
  }
  Type t = Type::scalar(Elem::I32);
  t.flags = m_.type(i).flags & kData;
  return emit1(OpKind::CheckIndex, sub, {i}, t, (uint32_t)extent, 0,
               kEffect | kMayThrow);
}

OpId Builder::emit(OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
                   const std::vector<ValueId>& outs, uint32_t aux, uint8_t law,
                   uint8_t flags, uint16_t n_regions, RegionId first_region) {
  if (!region_.valid()) throw std::logic_error("StanLIR: no current region");
  Op op;
  op.kind = kind;
  op.sub = sub;
  op.law = law;
  op.flags = flags;
  op.n_in = (uint16_t)ins.size();
  op.n_out = (uint16_t)outs.size();
  op.n_regions = n_regions;
  op.first_region = first_region.valid() ? first_region.v : 0;
  op.aux = aux;
  op.first_in = (uint32_t)m_.operands.size();
  m_.operands.insert(m_.operands.end(), ins.begin(), ins.end());
  op.first_out = (uint32_t)m_.operands.size();
  m_.operands.insert(m_.operands.end(), outs.begin(), outs.end());
  const OpId idx = m_.add_op(op);
  m_.region(region_).ops.push_back(idx);
  return idx;
}

ValueId Builder::emit1(OpKind kind, uint16_t sub,
                       const std::vector<ValueId>& ins, Type out, uint32_t aux,
                       uint8_t law, uint8_t flags) {
  const ValueId y = new_value(out);
  emit(kind, sub, ins, {y}, aux, law, flags);
  return y;
}

uint8_t Builder::static_var_of(std::initializer_list<ValueId> ins) const {
  for (ValueId v : ins)
    if (m_.types[v.v].has(kStaticVar)) return kStaticVar;
  return 0;
}

namespace {
Type plain(Type t, Elem e, uint8_t flags) {
  t.elem = e;
  t.flags =
      static_cast<uint8_t>((t.flags & kMatrixLeaf) | (flags & ~kMatrixLeaf));
  return t;
}
Type wider_type(const Type& a, const Type& b) {
  // An empty vector broadcast against a scalar stays empty instead of
  // producing a length-1 result that reads element 0 out of bounds.
  if (a.size() == 0) return a;
  if (b.size() == 0) return b;
  return a.size() >= b.size() ? a : b;
}
Type wider(const Module& m, ValueId a, ValueId b) {
  return wider_type(m.type(a), m.type(b));
}
}  // namespace

ValueId Builder::constant(double x) { return constant_vec({x}); }

ValueId Builder::constant_i32(int32_t x) {
  const uint32_t at = (uint32_t)m_.pool.size();
  m_.pool.push_back((double)x);
  return emit1(OpKind::Const, 0, {}, plain(Type::scalar(), Elem::I32, kData),
               at);
}

uint32_t Builder::pool_offset(const std::vector<double>& x) {
  // Short runs are cheaper to copy than to look up.
  constexpr size_t kShared = 8;
  if (x.size() < kShared) {
    const uint32_t at = (uint32_t)m_.pool.size();
    m_.pool.insert(m_.pool.end(), x.begin(), x.end());
    return at;
  }
  // The key hashes at most 64 evenly spaced elements: the memcmp below
  // decides equality, so a weaker key only costs a comparison, and a
  // large table is pooled often (each read of a known data array).
  uint64_t h = 1469598103934665603ull ^ x.size();
  const size_t step = x.size() / 64 + 1;
  for (size_t k = 0; k < x.size(); k += step) {
    uint64_t bits;
    std::memcpy(&bits, &x[k], sizeof bits);
    h = (h ^ bits) * 1099511628211ull;
  }
  std::vector<uint32_t>& seen = pooled_[h];
  for (uint32_t at : seen)
    if (at + x.size() <= m_.pool.size() &&
        std::memcmp(m_.pool.data() + at, x.data(), x.size() * sizeof(double)) ==
            0)
      return at;
  const uint32_t at = (uint32_t)m_.pool.size();
  m_.pool.insert(m_.pool.end(), x.begin(), x.end());
  seen.push_back(at);
  return at;
}

Builder::Mark Builder::mark() const {
  Mark at;
  at.types = m_.types.size();
  at.ops = m_.num_ops();
  at.operands = m_.operands.size();
  at.regions = m_.regions.size();
  at.functions = m_.functions.size();
  at.pool = m_.pool.size();
  at.sites = m_.sites.size();
  at.messages = m_.messages.size();
  at.message_specs = m_.message_specs.size();
  at.idata = m_.idata.size();
  at.data_pool = m_.data_pool.size();
  at.storage_of = m_.storage_of.size();
  at.fn = fn_;
  at.region = region_;
  if (region_.valid()) at.region_ops = m_.region(region_).ops.size();
  if (fn_ != kNone) at.function = m_.functions[fn_];
  at.has_observable_effect = m_.has_observable_effect;
  return at;
}

void Builder::rollback(const Mark& at) {
  m_.types.resize(at.types);
  m_.truncate_ops(at.ops);
  m_.operands.resize(at.operands);
  m_.regions.resize(at.regions);
  m_.functions.resize(at.functions);
  m_.pool.resize(at.pool);
  m_.sites.resize(at.sites);
  m_.messages.resize(at.messages);
  m_.message_specs.resize(at.message_specs);
  m_.idata.resize(at.idata);
  m_.data_pool.resize(at.data_pool);
  m_.storage_of.resize(at.storage_of);
  fn_ = at.fn;
  region_ = at.region;
  if (region_.valid()) m_.region(region_).ops.resize(at.region_ops);
  if (fn_ != kNone) m_.functions[fn_] = at.function;
  m_.has_observable_effect = at.has_observable_effect;
  for (auto& entry : pooled_) {
    std::vector<uint32_t>& offsets = entry.second;
    offsets.erase(std::remove_if(offsets.begin(), offsets.end(),
                                 [&](uint32_t o) { return o >= at.pool; }),
                  offsets.end());
  }
}

ValueId Builder::constant_vec(const std::vector<double>& x) {
  const uint32_t at = pool_offset(x);
  const Type t = x.size() == 1 ? Type::scalar() : Type::vec((int32_t)x.size());
  return emit1(OpKind::Const, 0, {}, plain(t, Elem::F64, kData), at);
}

ValueId Builder::constant_ivec(const std::vector<int32_t>& x) {
  const uint32_t at = pool_offset(std::vector<double>(x.begin(), x.end()));
  return emit1(OpKind::Const, 0, {},
               plain(Type::vec((int32_t)x.size()), Elem::I32, kData), at);
}

ValueId Builder::data(Type t, int64_t offset) {
  t.flags = kData;
  return emit1(OpKind::Arg, 0, {}, t, (uint32_t)offset);
}

ValueId Builder::unary(UnaryOp op, ValueId x) {
  const Type& t = m_.type(x);
  return emit1(OpKind::Unary, (uint16_t)op, {x},
               plain(t, t.elem, static_var_of({x})));
}

ValueId Builder::binary(BinaryOp op, ValueId a, ValueId b, uint8_t law) {
  Type t = wider(m_, a, b);
  uint8_t flags = 0;
  switch (op) {
    case BinaryOp::Fmax:
    case BinaryOp::Fmin:
      law = (uint8_t)((m_.type(a).has(kStaticVar) ? 1u : 0u) |
                      (m_.type(b).has(kStaticVar) ? 2u : 0u));
      break;
    case BinaryOp::IDiv:
    case BinaryOp::IMod:
      flags = kMayThrow;
      break;
    case BinaryOp::TripCount:
      t = Type::scalar(Elem::I32);
      break;
    default:
      break;
  }
  return emit1(OpKind::Binary, (uint16_t)op, {a, b},
               plain(t, t.elem, static_var_of({a, b})), 0, law, flags);
}

ValueId Builder::fma(ValueId a, ValueId b, ValueId c) {
  const Type t = wider_type(wider(m_, a, b), m_.type(c));
  return emit1(OpKind::Ternary, (uint16_t)TernaryOp::Fma, {a, b, c},
               plain(t, Elem::F64, static_var_of({a, b, c})));
}

ValueId Builder::cmp(CmpOp op, ValueId a, ValueId b) {
  return emit1(OpKind::Cmp, (uint16_t)op, {a, b},
               plain(wider(m_, a, b), Elem::I1, 0));
}

ValueId Builder::select(ValueId c, ValueId a, ValueId b) {
  const Type t = wider(m_, a, b);
  return emit1(OpKind::Select, 0, {c, a, b},
               plain(t, t.elem, static_var_of({a, b})));
}

ValueId Builder::cast(CastOp op, ValueId x) {
  const Type& t = m_.type(x);
  switch (op) {
    case CastOp::ToF64:
      return emit1(OpKind::Cast, (uint16_t)op, {x},
                   plain(t, Elem::F64, static_var_of({x})));
    case CastOp::ToI32:
      // An I1 (0 or 1) is never NaN or out of range.
      return emit1(OpKind::Cast, (uint16_t)op, {x}, plain(t, Elem::I32, 0), 0,
                   0, t.elem == Elem::I1 ? 0 : kMayThrow);
    default:
      return emit1(OpKind::Cast, (uint16_t)op, {x}, plain(t, Elem::I1, 0));
  }
}

ValueId Builder::copy(ValueId x) {
  return emit1(OpKind::Copy, 0, {x}, m_.type(x));
}

ValueId Builder::extract(ValueId x, const std::vector<ValueId>& idx) {
  std::vector<ValueId> ins{x};
  ins.insert(ins.end(), idx.begin(), idx.end());
  return emit1(OpKind::Extract, 0, ins,
               plain(Type::scalar(), m_.type(x).elem, static_var_of({x})), 0, 0,
               kMayThrow);
}

ValueId Builder::insert(ValueId x, const std::vector<ValueId>& idx, ValueId v) {
  std::vector<ValueId> ins{x};
  ins.insert(ins.end(), idx.begin(), idx.end());
  ins.push_back(v);
  const Type& t = m_.type(x);
  return emit1(OpKind::Insert, 0, ins, plain(t, t.elem, static_var_of({x, v})),
               0, 0, kMayThrow);
}

ValueId Builder::insert_run(ValueId x, ValueId start, ValueId v) {
  if (m_.type(start).size() != 1)
    throw std::logic_error("StanLIR: a run insert takes one start");
  const Type& t = m_.type(x);
  return emit1(OpKind::Insert, 0, {x, start, v},
               plain(t, t.elem, static_var_of({x, v})), 0, kInsertRun,
               kMayThrow);
}

ValueId Builder::gather(ValueId x, ValueId idx) {
  return emit1(OpKind::Gather, 0, {x, idx},
               plain(Type::vec((int32_t)m_.type(idx).size()), m_.type(x).elem,
                     static_var_of({x})),
               0, 0, kMayThrow);
}

ValueId Builder::gather_run(ValueId x, ValueId start, int32_t n) {
  if (m_.type(start).size() != 1)
    throw std::logic_error("StanLIR: a run gather takes one start");
  return emit1(OpKind::Gather, 0, {x, start},
               plain(Type::vec(n), m_.type(x).elem, static_var_of({x})), 0,
               kGatherRun, kMayThrow);
}

ValueId Builder::scatter_add(ValueId base, ValueId idx, ValueId v) {
  const Type& t = m_.type(base);
  return emit1(OpKind::ScatterAdd, 0, {base, idx, v},
               plain(t, t.elem, static_var_of({base, v})), 0, 0, kMayThrow);
}

ValueId Builder::dyn_alloc(const std::vector<ValueId>& dims, Elem e,
                           DynInitKind init, ValueId fill_scalar,
                           bool matrix_leaf) {
  if (dims.empty() || dims.size() > kMaxDynRank)
    throw std::invalid_argument("Builder::dyn_alloc: rank must be in 1.." +
                                std::to_string(kMaxDynRank));
  if (matrix_leaf && dims.size() < 2)
    throw std::invalid_argument(
        "Builder::dyn_alloc: matrix_leaf requires rank >= 2");
  if (init == DynInitKind::SentinelNaN && e != Elem::F64)
    throw std::invalid_argument(
        "Builder::dyn_alloc: SentinelNaN requires Elem::F64");
  if (init == DynInitKind::SentinelIntMin && e != Elem::I32)
    throw std::invalid_argument(
        "Builder::dyn_alloc: SentinelIntMin requires Elem::I32");
  std::vector<ValueId> ins = dims;
  if (init == DynInitKind::ScalarFill) {
    if (!fill_scalar.valid())
      throw std::invalid_argument(
          "Builder::dyn_alloc: ScalarFill requires fill_scalar");
    ins.push_back(fill_scalar);
  }
  Type out = Type::dyn(static_cast<uint8_t>(dims.size()), e);
  out.flags =
      static_cast<uint8_t>(((e == Elem::F64 && init == DynInitKind::ScalarFill)
                                ? static_var_of({fill_scalar})
                                : uint8_t{0}) |
                           (matrix_leaf ? kMatrixLeaf : uint8_t{0}));
  return emit1(OpKind::DynAlloc, 0, ins, out, static_cast<uint32_t>(init),
               static_cast<uint8_t>(dims.size()), kMayThrow);
}

ValueId Builder::allocate_like(const Type& like,
                               const std::vector<ValueId>& dims,
                               DynInitKind init, ValueId fill_scalar) {
  if (dims.size() != like.rank)
    throw std::logic_error(
        "StanLIR: allocate_like rank mismatch (dims.size() != like.rank)");
  return dyn_alloc(dims, like.elem, init, fill_scalar, like.has(kMatrixLeaf));
}

ValueId Builder::dyn_view(ValueId base, ValueId lo0, ValueId len0, Elem e) {
  Type out = Type::dyn_vec(e);
  out.flags = static_var_of({base});
  return emit1(OpKind::DynView, 0, {base, lo0, len0}, out, 0, 0, kMayThrow);
}

ValueId Builder::dyn_view_nd(ValueId base, ValueId lo0, ValueId len0,
                             const std::vector<ValueId>& dims, Elem e,
                             bool matrix_leaf) {
  if (dims.empty() || dims.size() > kMaxDynRank)
    throw std::invalid_argument("Builder::dyn_view_nd: rank must be in 1.." +
                                std::to_string(kMaxDynRank));
  if (matrix_leaf && dims.size() < 2)
    throw std::invalid_argument(
        "Builder::dyn_view_nd: matrix_leaf requires rank >= 2");
  if (dims.size() == 1) return dyn_view(base, lo0, len0, e);
  std::vector<ValueId> ins;
  ins.reserve(3 + dims.size());
  ins.push_back(base);
  ins.push_back(lo0);
  ins.push_back(len0);
  ins.insert(ins.end(), dims.begin(), dims.end());
  Type out = Type::dyn(static_cast<uint8_t>(dims.size()), e);
  out.flags = static_cast<uint8_t>(static_var_of({base}) |
                                   (matrix_leaf ? kMatrixLeaf : uint8_t{0}));
  return emit1(OpKind::DynView, 0, ins, out, 0, 0, kMayThrow);
}

ValueId Builder::dyn_view_2d(ValueId base, ValueId lo0, ValueId len0,
                             ValueId d0, ValueId d1, Elem e) {
  return dyn_view_nd(base, lo0, len0, {d0, d1}, e, true);
}

ValueId Builder::dyn_dim(ValueId buf, uint32_t axis) {
  if (axis >= m_.type(buf).rank)
    throw std::invalid_argument("Builder::dyn_dim: axis out of range");
  return emit1(OpKind::DynDim, 0, {buf}, Type::scalar(Elem::I32), axis, 0, 0);
}

ValueId Builder::dyn_load(ValueId buf, const std::vector<ValueId>& idx0) {
  if (idx0.empty() || idx0.size() > kMaxDynRank)
    throw std::invalid_argument("Builder::dyn_load: bad index count");
  std::vector<ValueId> ins;
  ins.reserve(1 + idx0.size());
  ins.push_back(buf);
  ins.insert(ins.end(), idx0.begin(), idx0.end());
  Type out = Type::scalar(m_.type(buf).elem);
  out.flags = static_var_of({buf});
  return emit1(OpKind::DynLoad, 0, ins, out, 0, 0, kMayThrow);
}

ValueId Builder::dyn_store(ValueId buf, const std::vector<ValueId>& idx0,
                           ValueId val) {
  if (idx0.empty() || idx0.size() > kMaxDynRank)
    throw std::invalid_argument("Builder::dyn_store: bad index count");
  std::vector<ValueId> ins;
  ins.reserve(2 + idx0.size());
  ins.push_back(buf);
  ins.insert(ins.end(), idx0.begin(), idx0.end());
  ins.push_back(val);
  Type out = m_.type(buf);
  out.flags = static_cast<uint8_t>((out.flags & kMatrixLeaf) |
                                   static_var_of({buf, val}));
  return emit1(OpKind::DynStore, 0, ins, out, 0, 0, kMayThrow);
}

ValueId Builder::dyn_gather(ValueId base, ValueId idx0) {
  Type out = Type::dyn_vec(m_.type(base).elem);
  out.flags = static_var_of({base});
  return emit1(OpKind::DynGather, 0, {base, idx0}, out, 0, 0, kMayThrow);
}

ValueId Builder::dyn_scatter_add(ValueId base, ValueId idx0, ValueId vals) {
  Type out = m_.type(base);
  out.flags = static_cast<uint8_t>((out.flags & kMatrixLeaf) |
                                   static_var_of({base, vals}));
  return emit1(OpKind::DynScatterAdd, 0, {base, idx0, vals}, out, 0, 0,
               kMayThrow);
}

ValueId Builder::dyn_scatter_assign(ValueId base, ValueId idx0, ValueId vals) {
  Type out = m_.type(base);
  out.flags = static_cast<uint8_t>((out.flags & kMatrixLeaf) |
                                   static_var_of({base, vals}));
  return emit1(OpKind::DynScatterAssign, 0, {base, idx0, vals}, out, 0, 0,
               kMayThrow);
}

ValueId Builder::dyn_materialize(ValueId static_src, Elem e, bool matrix_leaf) {
  const Type& st = m_.type(static_src);
  if (st.is_dyn() || st.rank < 1)
    throw std::invalid_argument(
        "Builder::dyn_materialize: source must be a static container");
  if (matrix_leaf && st.rank < 2)
    throw std::invalid_argument(
        "Builder::dyn_materialize: matrix_leaf requires rank >= 2");
  Type out = Type::dyn(st.rank, e);
  out.flags = static_cast<uint8_t>(static_var_of({static_src}) |
                                   (matrix_leaf ? kMatrixLeaf : uint8_t{0}));
  return emit1(OpKind::DynMaterialize, 0, {static_src}, out, 0, 0, kMayThrow);
}

ValueId Builder::dyn_narrow_to_static(ValueId dyn_src, Type static_type) {
  if (!m_.type(dyn_src).is_dyn() || static_type.is_dyn() ||
      static_type.rank < 1)
    throw std::invalid_argument(
        "Builder::dyn_narrow_to_static: requires dyn source and static target");
  static_type.flags = static_var_of({dyn_src});
  return emit1(OpKind::DynNarrowToStatic, 0, {dyn_src}, static_type, 0, 0,
               kMayThrow);
}

ValueId Builder::broadcast(ValueId x, Type t) {
  return emit1(OpKind::Broadcast, 0, {x},
               plain(t, m_.type(x).elem, static_var_of({x})));
}

ValueId Builder::reshape(ValueId x, Type t) {
  return emit1(OpKind::Reshape, 0, {x},
               plain(t, m_.type(x).elem, static_var_of({x})));
}

ValueId Builder::concat(const std::vector<ValueId>& parts) {
  int64_t n = 0;
  uint8_t flags = 0;
  for (ValueId p : parts) {
    n += m_.type(p).size();
    flags |= m_.type(p).flags & kStaticVar;
  }
  return emit1(OpKind::Concat, 0, parts,
               plain(Type::vec((int32_t)n), m_.type(parts.at(0)).elem, flags));
}

ValueId Builder::reduce(ReduceOp op, ValueId x, SumGrouping grouping,
                        int64_t phase) {
  return emit1(OpKind::Reduce, (uint16_t)op, {x},
               plain(Type::scalar(), Elem::F64, static_var_of({x})),
               (uint32_t)phase, (uint8_t)grouping);
}

ValueId Builder::reduce_extremum(ReduceOp op, ValueId x, uint8_t law) {
  return emit1(OpKind::Reduce, (uint16_t)op, {x},
               plain(Type::scalar(), Elem::F64, static_var_of({x})), 0, law);
}

std::vector<ValueId> Builder::call_kernel(uint32_t site,
                                          const std::vector<ValueId>& ins,
                                          const std::vector<Type>& outs) {
  uint8_t sv = 0;
  for (ValueId v : ins) sv |= m_.type(v).flags & kStaticVar;
  std::vector<ValueId> ys;
  for (Type t : outs) ys.push_back(new_value(plain(t, t.elem, sv)));
  emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins, ys, site, 0,
       m_.sites[site].may_throw ? kMayThrow : 0);
  return ys;
}

std::vector<ValueId> Builder::rng(uint32_t site,
                                  const std::vector<ValueId>& ins,
                                  const std::vector<Type>& outs) {
  std::vector<ValueId> ys;
  for (Type t : outs) ys.push_back(new_value(plain(t, t.elem, 0)));
  emit(OpKind::Rng, (uint16_t)KernelCall::Forward, ins, ys, site, 0,
       kEffect | kMayThrow);
  return ys;
}

void Builder::target_add(ValueId x) {
  emit(OpKind::TargetAdd, 0, {x}, {}, 0, 0, kEffect);
}

void Builder::reject(const std::string& msg, const std::vector<ValueId>& args) {
  emit(OpKind::Reject, 0, args, {}, add_message(msg), 0, kEffect | kMayThrow);
}

void Builder::fatal_error(const std::string& msg,
                          const std::vector<ValueId>& args) {
  emit(OpKind::FatalError, 0, args, {}, add_message(msg), 0,
       kEffect | kMayThrow);
}

void Builder::print(const std::string& msg, const std::vector<ValueId>& args) {
  emit(OpKind::Print, 0, args, {}, add_message(msg), 0, kEffect);
}

std::vector<ValueId> Builder::for_loop(ValueId lo, ValueId hi,
                                       const std::vector<ValueId>& init,
                                       ForBody body) {
  const RegionId parent = region_;
  const RegionId rb{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  const ValueId i = new_value(Type::scalar(Elem::I32));
  std::vector<ValueId> carried;
  for (ValueId v : init) carried.push_back(new_value(m_.type(v)));
  m_.region(rb).args.push_back(i);
  m_.region(rb).args.insert(m_.region(rb).args.end(), carried.begin(),
                            carried.end());
  region_ = rb;
  const std::vector<ValueId> ys = body(i, carried);
  if (ys.size() != init.size())
    throw std::logic_error("StanLIR: for body yields the wrong arity");
  emit(OpKind::Yield, 0, ys, {});
  region_ = parent;
  std::vector<ValueId> ins{lo, hi};
  ins.insert(ins.end(), init.begin(), init.end());
  std::vector<ValueId> outs;
  for (ValueId v : init) outs.push_back(new_value(m_.type(v)));
  emit(OpKind::For, 0, ins, outs, 0, 0, 0, 1, rb);
  return outs;
}

std::vector<ValueId> Builder::while_loop(const std::vector<ValueId>& init,
                                         WhileBefore before, WhileAfter after) {
  const RegionId parent = region_;
  const RegionId rb{(uint32_t)m_.regions.size()};
  const RegionId ra{rb.v + 1};
  m_.regions.emplace_back();
  m_.regions.emplace_back();
  std::vector<ValueId> bargs;
  for (ValueId v : init) bargs.push_back(new_value(m_.type(v)));
  m_.region(rb).args = bargs;
  region_ = rb;
  const auto cf = before(bargs);
  std::vector<ValueId> y{cf.first};
  y.insert(y.end(), cf.second.begin(), cf.second.end());
  emit(OpKind::Yield, 0, y, {});
  std::vector<ValueId> aargs;
  for (ValueId v : cf.second) aargs.push_back(new_value(m_.type(v)));
  m_.region(ra).args = aargs;
  region_ = ra;
  const std::vector<ValueId> ys = after(aargs);
  if (ys.size() != init.size())
    throw std::logic_error("StanLIR: while body yields the wrong arity");
  emit(OpKind::Yield, 0, ys, {});
  region_ = parent;
  std::vector<ValueId> outs;
  for (ValueId v : cf.second) outs.push_back(new_value(m_.type(v)));
  emit(OpKind::While, 0, init, outs, 0, 0, 0, 2, rb);
  return outs;
}

std::vector<ValueId> Builder::if_else(ValueId c, Branch then_branch,
                                      Branch else_branch) {
  const RegionId parent = region_;
  const RegionId rt{(uint32_t)m_.regions.size()};
  const RegionId re{rt.v + 1};
  m_.regions.emplace_back();
  m_.regions.emplace_back();
  region_ = rt;
  const std::vector<ValueId> yt = then_branch();
  emit(OpKind::Yield, 0, yt, {});
  region_ = re;
  const std::vector<ValueId> ye = else_branch();
  emit(OpKind::Yield, 0, ye, {});
  if (yt.size() != ye.size())
    throw std::logic_error("StanLIR: branches yield different arities");
  region_ = parent;
  std::vector<ValueId> outs;
  for (size_t k = 0; k < yt.size(); ++k) {
    Type t = m_.type(yt[k]);
    t.flags = (uint8_t)((t.flags | m_.type(ye[k]).flags) &
                        (kStaticVar | kMatrixLeaf));
    outs.push_back(new_value(t));
  }
  emit(OpKind::If, 0, {c}, outs, 0, 0, 0, 2, rt);
  return outs;
}

}  // namespace ir
}  // namespace stanli
