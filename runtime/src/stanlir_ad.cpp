// StanLIR construction, activity analysis, cleanup passes, compile-time
// structural reverse AD and the SLR1 serializer.
//
// Reverse AD keeps every Fwd value that the Bwd reads in its own slot (see
// Container versions below): the Bwd function never writes a Fwd slot, so it
// can run any number of times after one Fwd (multi-sweep) and reads only what
// the Fwd left in place or on the tape.
//
// The tape. A region inside a loop (at any depth) overwrites its values on
// every trip. At the end of each trip of such a region, before its Yield,
// the Fwd pushes the region's values that some pullback reads (one batch);
// the Bwd pops that batch at the start of the region's reverse. An If inside
// a loop pushes its condition on the bit stack after the branch, and a loop
// pushes its trip count on the trip stack after its last trip, so each stack
// pops in exactly the reverse of the push order. A kernel's scratch and the
// elements an in-place Insert overwrites go on the f64 tape where the op
// runs.
//
// In-place Insert. Insert(x, i, v) writes into x's storage when it is the
// last use of x in x's own region. A pullback that still needs x's old value
// gets it from a Bwd-owned copy that the Bwd rebuilds from the saved
// elements; vals is never written in reverse.
//
// Adjoint cells. Values in one class (a Copy of an active value, an in-place
// Insert of an active container) share a cell. A loop or branch region
// zeroes the cells it owns at the start of each reverse trip; adjoints pass
// between loop trips, and from an If's results into a branch, through a
// read, zero, accumulate transfer, which handles permutations and aliasing.
//
// Container versions. The versions of a container that an Insert, an If
// join or a loop carry produces share storage when no two of them are live
// together and the reverse sweep reads none of them (VersionCoalescer), so
// updates and joins need no copy. Versions that also had a cell of their own
// share one cell; the reverse sweep zeroes it where one version's adjoint
// ends and the next one's begins, and a transfer between versions in one
// cell is skipped.
#include <stanli/message_sink.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>

// dens::density_bwd, whose summed pullback gen_kernel can emit inline.
#include "../kernels/densities_impl.hpp"

#include <algorithm>
#include <functional>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>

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
  t.flags = static_var ? kStaticVar : kNoTypeFlags;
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

namespace {

// The kernel's scratch_size for a call with the site's sizes; the kernel
// reads them from an Op and its slots, so describe the call that way. With
// `unit_seed`, the call carries Op::unit_seed. -1: the kernel refuses.
int64_t site_scratch_len(const Kernel& k, const KernelSite& s, bool unit_seed) {
  if (!k.scratch_size) return 0;
  stanli::Op op;
  op.opcode = s.opcode;
  op.variant = s.variant;
  op.n_in = s.n_in;
  op.out = s.n_in;
  op.idata = s.idata.empty() ? nullptr : s.idata.data();
  op.n_idata = (int64_t)s.idata.size();
  op.udata = s.udata.get();
  op.unit_seed = unit_seed ? 1 : 0;
  std::vector<Slot> slots((size_t)s.n_in + 1);
  for (int j = 0; j < s.n_in; ++j) {
    op.in[j] = j;
    slots[(size_t)j].len = s.in_len[(size_t)j];
  }
  slots.back().len = s.out_len;
  return k.scratch_size(op, slots.data());
}

}  // namespace

bool bind_kernel_site(uint16_t opcode, uint8_t variant,
                      const std::vector<int64_t>& in_len, int64_t out_len,
                      std::vector<int32_t> idata,
                      std::shared_ptr<const void> udata, KernelSite* site) {
  if (in_len.size() > 6) return false;
  const Kernel* k = find_kernel(opcode);
  if (k == nullptr || k->forward == nullptr) return false;
  KernelSite s;
  s.opcode = opcode;
  s.variant = variant;
  s.n_in = (uint8_t)in_len.size();
  s.forward = k->forward;
  s.backward = k->backward;
  s.primal_reads = k->primal_reads;
  if (s.primal_reads == nullptr &&
      has_op_trait(opcode, op_trait::kBackwardValueFree))
    s.primal_read_mask = 0;
  s.idata = std::move(idata);
  s.udata = std::move(udata);
  for (size_t j = 0; j < in_len.size(); ++j) s.in_len[j] = in_len[j];
  s.out_len = out_len;
  s.make_state = k->make_state;
  s.stateful = k->make_state != nullptr;
  s.scratch_len = site_scratch_len(*k, s, false);
  if (s.scratch_len < 0) return false;
  *site = std::move(s);
  return true;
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
  t.flags = flags;
  return t;
}
Type wider(const Module& m, ValueId a, ValueId b) {
  return m.type(a).size() >= m.type(b).size() ? m.type(a) : m.type(b);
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
  const ValueId ab = m_.type(a).size() >= m_.type(b).size() ? a : b;
  const Type t = wider(m_, ab, c);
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
      return emit1(OpKind::Cast, (uint16_t)op, {x}, plain(t, Elem::I32, 0), 0,
                   0, kMayThrow);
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
                                       const ForBody& body) {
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
                                         const WhileBefore& before,
                                         const WhileAfter& after) {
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

std::vector<ValueId> Builder::if_else(ValueId c, const Branch& then_branch,
                                      const Branch& else_branch) {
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
    t.flags = (uint8_t)((t.flags | m_.type(ye[k]).flags) & kStaticVar);
    outs.push_back(new_value(t));
  }
  emit(OpKind::If, 0, {c}, outs, 0, 0, 0, 2, rt);
  return outs;
}

// ---------------------------------------------------------------------------
// Structure of one function

namespace {

bool is_control(OpKind k) {
  return k == OpKind::For || k == OpKind::While || k == OpKind::If;
}
bool is_loop(OpKind k) { return k == OpKind::For || k == OpKind::While; }

struct FnInfo {
  std::vector<OpId> def_op;
  std::vector<RegionId> def_region;
  std::vector<uint32_t> def_pos;
  std::vector<uint8_t> is_arg, defined;
  std::vector<RegionId> region_parent;
  std::vector<uint32_t> region_depth;
  std::vector<uint8_t> region_repeated, in_fn;
  std::vector<RegionId> op_region;
  std::vector<uint32_t> op_pos;
  std::vector<std::vector<std::pair<OpId, int>>> uses;
  std::vector<RegionId> regions;  // pre-order
  std::vector<OpId> ops;          // pre-order
};

void walk(const Module& m, FnInfo& in, RegionId r, RegionId parent,
          uint32_t depth, bool repeated) {
  in.in_fn[r.v] = 1;
  in.region_parent[r.v] = parent;
  in.region_depth[r.v] = depth;
  in.region_repeated[r.v] = repeated ? 1 : 0;
  in.regions.push_back(r);
  for (ValueId a : m.region(r).args) {
    in.def_region[a.v] = r;
    in.def_pos[a.v] = 0;
    in.is_arg[a.v] = 1;
    in.defined[a.v] = 1;
  }
  const std::vector<OpId> ops = m.region(r).ops;
  for (uint32_t pos = 0; pos < ops.size(); ++pos) {
    const OpId oi = ops[pos];
    const Op op = m.op(oi);
    in.ops.push_back(oi);
    in.op_region[oi.v] = r;
    in.op_pos[oi.v] = pos;
    for (int k = 0; k < op.n_in; ++k) in.uses[m.in(op, k).v].push_back({oi, k});
    for (int k = 0; k < op.n_out; ++k) {
      const ValueId y = m.out(op, k);
      in.def_op[y.v] = oi;
      in.def_region[y.v] = r;
      in.def_pos[y.v] = pos;
      in.defined[y.v] = 1;
    }
    for (int k = 0; k < op.n_regions; ++k)
      walk(m, in, op.region_id(k), r, depth + 1, repeated || is_loop(op.kind));
  }
}

FnInfo analyze(const Module& m, uint32_t fn_idx) {
  FnInfo in;
  const size_t nv = m.types.size(), nr = m.regions.size(), no = m.num_ops();
  in.def_op.assign(nv, OpId{});
  in.def_region.assign(nv, RegionId{});
  in.def_pos.assign(nv, 0);
  in.is_arg.assign(nv, 0);
  in.defined.assign(nv, 0);
  in.uses.assign(nv, {});
  in.region_parent.assign(nr, RegionId{});
  in.region_depth.assign(nr, 0);
  in.region_repeated.assign(nr, 0);
  in.in_fn.assign(nr, 0);
  in.op_region.assign(no, RegionId{});
  in.op_pos.assign(no, 0);
  const Function& fn = m.functions[fn_idx];
  for (ValueId p : fn.params) {
    in.def_region[p.v] = fn.body;
    in.is_arg[p.v] = 1;
    in.defined[p.v] = 1;
  }
  walk(m, in, fn.body, RegionId{}, 0, false);
  return in;
}

std::optional<Op> yield_of(const Module& m, const Region& r) {
  if (r.ops.empty()) return std::nullopt;
  const Op last = m.op(r.ops.back());
  if (last.kind == OpKind::Yield) return last;
  return std::nullopt;
}

bool is_f64(const Module& m, ValueId v) { return m.type(v).elem == Elem::F64; }

}  // namespace

// ---------------------------------------------------------------------------
// Activity

void compute_activity(Module& m, uint32_t fn_idx) {
  const FnInfo info = analyze(m, fn_idx);
  const Function& fn = m.functions[fn_idx];
  const size_t nv = m.types.size();
  std::vector<std::vector<uint32_t>> fwd(nv), bwd(nv);
  auto edge = [&](ValueId a, ValueId b) {
    if (!is_f64(m, a) || !is_f64(m, b)) return;
    fwd[a.v].push_back(b.v);
    bwd[b.v].push_back(a.v);
  };
  std::vector<uint32_t> sinks;
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    switch (op.kind) {
      case OpKind::For: {
        const Region& body = m.region(op, 0);
        const std::optional<Op> y = yield_of(m, body);
        for (int k = 0; k < op.n_out; ++k) {
          const ValueId a = body.args[(size_t)k + 1];
          edge(m.in(op, 2 + k), a);
          if (y) edge(m.in(*y, k), a);
          edge(a, m.out(op, k));
        }
        break;
      }
      case OpKind::While: {
        const Region& before = m.region(op, 0);
        const Region& after = m.region(op, 1);
        const std::optional<Op> yb = yield_of(m, before);
        const std::optional<Op> ya = yield_of(m, after);
        for (int k = 0; k < op.n_in; ++k) {
          edge(m.in(op, k), before.args[(size_t)k]);
          if (ya) edge(m.in(*ya, k), before.args[(size_t)k]);
        }
        for (int j = 0; j < op.n_out; ++j) {
          if (!yb) break;
          edge(m.in(*yb, j + 1), after.args[(size_t)j]);
          edge(m.in(*yb, j + 1), m.out(op, j));
        }
        break;
      }
      case OpKind::If:
        for (int b = 0; b < op.n_regions; ++b) {
          const std::optional<Op> y = yield_of(m, m.region(op, b));
          for (int k = 0; y && k < op.n_out; ++k)
            edge(m.in(*y, k), m.out(op, k));
        }
        break;
      case OpKind::TargetAdd:
        sinks.push_back(m.in(op, 0).v);
        break;
      case OpKind::Yield:
        break;
      case OpKind::CallKernel: {
        // A kernel without a pullback cannot pass a derivative on, and
        // activity flows only through the inputs in its adjoint_mask.
        const KernelSite& site = m.sites[op.aux];
        if (site.backward == nullptr) break;
        const uint8_t mask = site.adjoint_mask;
        for (int k = 0; k < op.n_out; ++k)
          for (int j = 0; j < op.n_in; ++j)
            if ((mask >> j) & 1u) edge(m.in(op, j), m.out(op, k));
        // Stan Math runs the pullback of every vari on the tape, one that
        // nothing reads with a zero adjoint, which still turns a
        // non-finite partial into NaN (mdivide_left of a singular matrix
        // in an unused transformed parameter). A kernel call that no op
        // reads stays only for its checks (dead_code), so its pullback
        // runs as Stan's would: its outputs are sinks.
        if (mask != 0)
          for (int k = 0; k < op.n_out; ++k)
            if (info.uses[m.out(op, k).v].empty())
              sinks.push_back(m.out(op, k).v);
        break;
      }
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::Copy:
      case OpKind::CheckIndex:
      case OpKind::DotRun:
        for (int k = 0; k < op.n_out; ++k)
          for (int j = 0; j < op.n_in; ++j) edge(m.in(op, j), m.out(op, k));
        break;
      case OpKind::Count_:
        break;
    }
    // An op that the model computes but never reads (mark_unread_ops):
    // its pullback runs with a zero adjoint, as Stan's does.
    if (op.flags & kKeepUnread)
      for (int k = 0; k < op.n_out; ++k) sinks.push_back(m.out(op, k).v);
  }
  for (ValueId r : fn.results) sinks.push_back(r.v);
  auto flood = [&](std::vector<uint32_t> stack,
                   const std::vector<std::vector<uint32_t>>& adj) {
    std::vector<uint8_t> seen(nv, 0);
    for (uint32_t v : stack) seen[v] = 1;
    while (!stack.empty()) {
      const uint32_t v = stack.back();
      stack.pop_back();
      for (uint32_t w : adj[v])
        if (!seen[w]) {
          seen[w] = 1;
          stack.push_back(w);
        }
    }
    return seen;
  };
  std::vector<uint32_t> roots;
  for (size_t k = 0; k < fn.params.size(); ++k) {
    const ValueId p = fn.params[k];
    const bool param_active =
        fn.param_active.empty() || fn.param_active.at(k) != 0;
    if (param_active && is_f64(m, p)) roots.push_back(p.v);
  }
  std::vector<uint32_t> f64_sinks;
  for (uint32_t s : sinks)
    if (is_f64(m, ValueId{s})) f64_sinks.push_back(s);
  const std::vector<uint8_t> from_param = flood(roots, fwd);
  const std::vector<uint8_t> to_sink = flood(f64_sinks, bwd);
  for (size_t v = 0; v < nv; ++v) {
    if (!info.defined[v]) continue;
    uint8_t& flags = m.types[v].flags;
    flags = (uint8_t)(flags & ~kNeedsAdjoint);
    if (from_param[v] && to_sink[v]) flags |= kNeedsAdjoint;
  }
  // A kernel's pullback reads the adjoint of every output it has: when one
  // output of a multi-output kernel receives an adjoint (the Jacobian of
  // `lower_bound_jacobian`, say) and another does not (its value, unused),
  // the other still gets a cell, which stays zero.
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::CallKernel || op.n_out < 2 ||
        m.sites[op.aux].backward == nullptr)
      continue;
    bool any = false;
    for (int k = 0; k < op.n_out; ++k)
      any = any || m.type(m.out(op, k)).has(kNeedsAdjoint);
    if (!any) continue;
    for (int k = 0; k < op.n_out; ++k) {
      const ValueId y = m.out(op, k);
      if (is_f64(m, y) && from_param[y.v]) m.types[y.v].flags |= kNeedsAdjoint;
    }
  }
}

// ---------------------------------------------------------------------------
// Cleanup

namespace {

bool active(const Module& m, ValueId v) {
  return v.valid() && m.type(v).has(kNeedsAdjoint);
}

void copy_propagate(Module& m, uint32_t fn_idx, const FnInfo& info) {
  std::unordered_map<uint32_t, ValueId> repl;
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Copy && op.n_in == 1 && op.n_out == 1) {
      ValueId src = m.in(op, 0);
      auto it = repl.find(src.v);
      if (it != repl.end()) src = it->second;
      repl[m.out(op, 0).v] = src;
    }
  }
  if (repl.empty()) return;
  auto map = [&](ValueId& v) {
    auto it = repl.find(v.v);
    if (it != repl.end()) v = it->second;
  };
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_in; ++k)
      map(m.operands[op.first_in + (uint32_t)k]);
  }
  for (ValueId& r : m.functions[fn_idx].results) map(r);
}

void dead_code(Module& m, uint32_t fn_idx, const FnInfo& info) {
  const Function& fn = m.functions[fn_idx];
  std::vector<uint8_t> live_op(m.num_ops(), 0), live_val(m.types.size(), 0);
  for (ValueId r : fn.results) live_val[r.v] = 1;
  auto root = [](const Op& op) {
    if (op.flags & (kEffect | kMayThrow)) return true;
    return (op_traits(op.kind).traits & (kTraitSideEffect | kTraitMayThrow)) !=
           0;
  };
  // Whether any non-Yield op in an op's regions is live.
  std::function<bool(const Op&)> nested_live = [&](const Op& op) {
    for (int k = 0; k < op.n_regions; ++k)
      for (OpId oi : m.region(op, k).ops)
        if (m.op(oi).kind != OpKind::Yield && live_op[oi.v]) return true;
    return false;
  };
  bool changed = true;
  while (changed) {
    changed = false;
    // Post-order would converge faster; the fixed point is the same.
    for (OpId oi : info.ops) {
      const Op op = m.op(oi);
      if (live_op[oi.v] || op.kind == OpKind::Yield) continue;
      bool live = root(op);
      for (int k = 0; !live && k < op.n_out; ++k)
        live = live_val[m.out(op, k).v] != 0;
      if (!live && is_control(op.kind)) live = nested_live(op);
      if (!live) continue;
      live_op[oi.v] = 1;
      changed = true;
      for (int k = 0; k < op.n_in; ++k) live_val[m.in(op, k).v] = 1;
      for (int r = 0; r < op.n_regions; ++r) {
        const std::optional<Op> y = yield_of(m, m.region(op, r));
        for (int k = 0; y && k < y->n_in; ++k) live_val[m.in(*y, k).v] = 1;
      }
    }
  }
  for (RegionId r : info.regions) {
    std::vector<OpId>& ops = m.region(r).ops;
    ops.erase(std::remove_if(ops.begin(), ops.end(),
                             [&](OpId oi) {
                               return m.op(oi).kind != OpKind::Yield &&
                                      !live_op[oi.v];
                             }),
              ops.end());
  }
}

void prune_adjoint_writes(Module& m, const FnInfo& info) {
  for (RegionId r : info.regions) {
    std::vector<OpId>& ops = m.region(r).ops;
    ops.erase(std::remove_if(ops.begin(), ops.end(),
                             [&](OpId oi) {
                               const Op op = m.op(oi);
                               if (op.kind == OpKind::AdjZero)
                                 return !active(m, m.in(op, 0));
                               if (op.kind != OpKind::AdjAccum) return false;
                               switch ((AdjMode)op.sub) {
                                 case AdjMode::BinaryRule:
                                   return (op.aux >> 16) == 0;
                                 case AdjMode::TernaryRule:
                                   return (op.aux >> 16) == 0;
                                 default:
                                   return !active(m, m.in(op, 0));
                               }
                             }),
              ops.end());
  }
}

}  // namespace

void run_cleanup_passes(Module& m, uint32_t fn_idx) {
  compute_activity(m, fn_idx);
  copy_propagate(m, fn_idx, analyze(m, fn_idx));
  dead_code(m, fn_idx, analyze(m, fn_idx));
  compute_activity(m, fn_idx);
  prune_adjoint_writes(m, analyze(m, fn_idx));
}

// ---------------------------------------------------------------------------
// Layout

namespace {
uint32_t storage_root(const Module& m, uint32_t v) {
  while (v < m.storage_of.size() && m.storage_of[v] != v) v = m.storage_of[v];
  return v;
}
}  // namespace

void note_strict_env_ignored() {
  static std::atomic<bool> said{false};
  const char* v = std::getenv("STANLI_STRICT");
  if (!v || !*v || std::strcmp(v, "0") == 0 || said.exchange(true)) return;
  emit_diagnostic(
      "stanli: STANLI_STRICT is ignored: the strict numeric tier was "
      "removed, and results are held to the default tier (TESTING.md)");
}

void contract_fma(Module& m) {
  // Moving a multiply to its add is safe because every value has its own
  // storage here: AD and version coalescing, which share storage, run later.
  for (size_t v = 0; v < m.storage_of.size(); ++v)
    if (m.storage_of[v] != v)
      throw std::logic_error("StanLIR: contract_fma after storage sharing");
  // Uses of each value by the ops that regions run, plus function results.
  std::vector<uint32_t> uses(m.types.size(), 0);
  for (const Region& r : m.regions)
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) ++uses[m.in(op, k).v];
    }
  for (const Function& f : m.functions)
    for (ValueId r : f.results) ++uses[r.v];
  const auto real = [&](ValueId v) { return m.type(v).elem == Elem::F64; };
  const auto is_mul = [&](const Op& op) {
    return op.kind == OpKind::Binary && op.sub == (uint16_t)BinaryOp::Mul &&
           op.n_in == 2 && op.n_out == 1;
  };
  std::vector<uint32_t> def_pos(m.types.size(), kNone);
  for (Region& r : m.regions) {
    // The position in r.ops of each multiply that r defines.
    for (uint32_t i = 0; i < r.ops.size(); ++i) {
      const Op op = m.op(r.ops[i]);
      if (is_mul(op)) def_pos[m.out(op).v] = i;
    }
    std::vector<uint8_t> fused(r.ops.size(), 0);
    bool any = false;
    for (uint32_t i = 0; i < r.ops.size(); ++i) {
      const Op add = m.op(r.ops[i]);
      const bool is_add = add.sub == (uint16_t)BinaryOp::Add;
      if (add.kind != OpKind::Binary || add.n_in != 2 || add.n_out != 1 ||
          (!is_add && add.sub != (uint16_t)BinaryOp::Sub) || add.law != 0 ||
          !real(m.out(add)))
        continue;
      // The operand that a single-use multiply of this region defines
      // earlier (the first such for an add, either for a subtract).
      int which = -1;
      for (int k = 0; k < 2 && which < 0; ++k) {
        const ValueId v = m.in(add, k);
        const uint32_t at = def_pos[v.v];
        if (at == kNone || at >= i || fused[at] || uses[v.v] != 1) continue;
        const Op mul = m.op(r.ops[at]);
        if (mul.law == 0 && real(v) && real(m.in(mul, 0)) && real(m.in(mul, 1)))
          which = k;
      }
      if (which < 0) continue;
      const ValueId prod = m.in(add, which);
      const uint32_t at = def_pos[prod.v];
      const Op mul = m.op(r.ops[at]);
      const ValueId a = m.in(mul, 0), b = m.in(mul, 1);
      const ValueId c = m.in(add, 1 - which);
      // a*b - c = fma(a, b, -c) and c - a*b = fma(-a, b, c); aux carries
      // the negations, which are exact.
      uint32_t aux = kFmaContracted;
      if (!is_add) aux |= which == 0 ? kFmaNegAddend : kFmaNegProduct;
      Op fma = add;
      fma.flags |= (mul.flags & kRequiresCompensatedAdjoint);
      fma.kind = OpKind::Ternary;
      fma.sub = (uint16_t)TernaryOp::Fma;
      fma.aux = aux;
      fma.n_in = 3;
      fma.first_in = (uint32_t)m.operands.size();
      m.operands.push_back(a);
      m.operands.push_back(b);
      m.operands.push_back(c);
      m.replace_op(r.ops[i], fma);
      fused[at] = 1;
      any = true;
    }
    // Forget this region's positions and drop the fused multiplies.
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      if (is_mul(op)) def_pos[m.out(op).v] = kNone;
    }
    if (!any) continue;
    uint32_t n = 0;
    for (uint32_t i = 0; i < r.ops.size(); ++i)
      if (!fused[i]) r.ops[n++] = r.ops[i];
    r.ops.resize(n);
  }
}

void layout_values(Module& m) {
  const size_t nv = m.types.size();
  for (size_t v = m.storage_of.size(); v < nv; ++v)
    m.storage_of.push_back((uint32_t)v);
  // Zero-overhead SSA-chained CheckIndex: alias the checked index output to
  // its input's storage slot unless the input is a Const (keeping Const slots
  // non-overlapping for prefill / SlotFacts::consts).
  std::vector<uint8_t> is_const(nv, 0);
  for (const Region& r : m.regions)
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Const && op.n_out == 1)
        is_const[m.out(op, 0).v] = 1;
    }
  for (const Region& r : m.regions)
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::CheckIndex || op.n_in != 1 || op.n_out != 1)
        continue;
      const ValueId in = m.in(op, 0), out = m.out(op, 0);
      if (m.storage_of[out.v] != out.v || is_const[in.v] ||
          m.types[out.v].size() != m.types[in.v].size())
        continue;
      const uint32_t root = storage_root(m, in.v);
      if (root != out.v && !is_const[root]) m.storage_of[out.v] = root;
    }
  m.val_offset.assign(nv, -1);
  // A container starts on a 16-byte boundary, as an Eigen allocation does:
  // an Eigen reduction over an unaligned Map peels scalars up to the first
  // aligned packet, so its grouping, and thus its rounding, would depend on
  // where the value sits (the storage itself is malloc'ed, 16-byte aligned).
  constexpr int64_t kAlign = 2;
  int64_t n = 0;
  for (size_t v = 0; v < nv; ++v)
    if (storage_root(m, (uint32_t)v) == v) {
      const int64_t size = m.types[v].size();
      if (size >= kAlign) n = (n + kAlign - 1) / kAlign * kAlign;
      m.val_offset[v] = n;
      n += size;
    }
  for (size_t v = 0; v < nv; ++v)
    m.val_offset[v] = m.val_offset[storage_root(m, (uint32_t)v)];
  m.n_vals = n;
}

std::vector<AdjRange> touched_adjoint_ranges(const Module& m, uint32_t fn,
                                             const std::vector<ValueId>& also) {
  const Function& f = m.functions[fn];
  std::vector<AdjRange> cells;
  const auto add = [&](ValueId v) {
    if (v.v >= f.val_to_adj_cell.size()) return;
    const uint32_t c = f.val_to_adj_cell[v.v];
    if (c == kNone) return;
    const int64_t begin = f.adj_cell_offset[c];
    const int64_t len = m.type(v).size();
    if (len > 0) cells.push_back({begin, begin + len});
  };
  for (ValueId v : f.params) add(v);
  for (ValueId v : f.results) add(v);
  for (ValueId v : also) add(v);
  std::vector<RegionId> todo;
  if (f.body.valid()) todo.push_back(f.body);
  while (!todo.empty()) {
    const Region& r = m.region(todo.back());
    todo.pop_back();
    for (ValueId a : r.args) add(a);
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) add(m.in(op, k));
      for (int k = 0; k < op.n_out; ++k) add(m.out(op, k));
      for (int k = 0; k < op.n_regions; ++k) todo.push_back(op.region_id(k));
    }
  }
  std::sort(cells.begin(), cells.end(),
            [](const AdjRange& a, const AdjRange& b) {
              return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
            });
  std::vector<AdjRange> merged;
  for (const AdjRange& c : cells) {
    if (!merged.empty() && c.begin <= merged.back().end)
      merged.back().end = std::max(merged.back().end, c.end);
    else
      merged.push_back(c);
  }
  return merged;
}

// ---------------------------------------------------------------------------
// Version coalescing
//
// An Insert, an If's join and a carried value of a For or a While each make
// a new SSA version of a container. When the old version is dead once the
// new one is defined, the two can live in one storage, and the
// interpreter's copy of the whole container (an out-of-place Insert, a
// branch result, a carried value) disappears. Two values may share storage when
// neither is live where the other is defined. The same versions may also share
// one adjoint cell, if every op that reads one member of a cell class and
// defines another is an Insert of the member (whose pullback then zeroes the
// overwritten element), so that each adjoint is the cell's content at the
// point of its version.

namespace {

// Whether `op` is a Forward CallKernel for plain OP_ADD or OP_SUB whose output
// matches input 0's container size, so output and input 0 may share value
// storage (`a = a +/- b` in place) and adjoint cell (`dA` is `dOut` in place,
// leaving only `dB +/-= dOut`).
bool is_inplace_linear_kernel(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel ||
      op.sub != (uint16_t)KernelCall::Forward || op.n_in != 2 ||
      op.n_out != 1 || op.aux >= m.sites.size())
    return false;
  const KernelSite& s = m.sites[op.aux];
  if ((s.opcode != OP_ADD && s.opcode != OP_SUB) || s.variant != 0 ||
      s.dyn_lengths != 0 || s.stateful || s.scratch_len != 0 ||
      s.forward == nullptr || s.backward == nullptr ||
      (s.adjoint_mask & 1u) == 0)
    return false;
  const Kernel* k = find_kernel(s.opcode);
  if (k == nullptr || k->forward != s.forward || k->backward != s.backward)
    return false;
  const ValueId x = m.in(op, 0), z = m.in(op, 1), y = m.out(op, 0);
  if (x == z) return false;
  const int64_t sz = m.type(y).size();
  return sz >= 2 && m.type(x).size() == sz;
}

bool is_inplace_linear_op(const Module& m, const Op& op) {
  if (is_inplace_linear_kernel(m, op)) return true;
  if (op.kind == OpKind::Binary &&
      ((BinaryOp)op.sub == BinaryOp::Add ||
       (BinaryOp)op.sub == BinaryOp::Sub) &&
      op.n_in == 2 && op.n_out == 1) {
    const ValueId x = m.in(op, 0), z = m.in(op, 1), y = m.out(op, 0);
    if (x == z) return false;
    const int64_t sz = m.type(y).size();
    return sz >= 2 && m.type(x).size() == sz;
  }
  return false;
}

class VersionCoalescer {
 public:
  VersionCoalescer(const Module& m, uint32_t fn_idx, const FnInfo& info,
                   const std::vector<uint8_t>& excluded)
      : m_(m), info_(info), body_(m.functions[fn_idx].body) {
    const Function& fn = m.functions[fn_idx];
    std::vector<uint8_t> pinned(m.types.size(), 0);
    for (ValueId p : fn.params) pinned[p.v] = 1;
    for (ValueId r : fn.results) pinned[r.v] = 1;
    // Values that other values already share (an in-place Insert).
    for (size_t v = 0; v < m.storage_of.size(); ++v)
      if (m.storage_of[v] != v) {
        pinned[v] = 1;
        pinned[m.storage_of[v]] = 1;
      }
    kidx_.assign(m.types.size(), -1);
    for (RegionId r : info.regions) {
      for (ValueId a : m.region(r).args) consider(a, pinned, excluded);
      for (OpId oi : m.region(r).ops) {
        const Op op = m.op(oi);
        if (op.kind == OpKind::Const || op.kind == OpKind::Arg) continue;
        for (int k = 0; k < op.n_out; ++k)
          consider(m.out(op, k), pinned, excluded);
      }
    }
    words_ = (vals_.size() + 63) / 64;
    live_at_def_.assign(vals_.size(), {});
  }

  bool empty() const { return vals_.empty(); }

  // Finds the classes; `cell_ok[v]` allows v in a shared adjoint cell.
  void run(const std::vector<uint8_t>* cell_ok) {
    free_values();
    live_region(body_, Bits(words_, 0));
    for (auto& l : live_at_def_) std::sort(l.begin(), l.end());
    // The inverse: the definitions at which each candidate is live.
    live_over_.assign(vals_.size(), {});
    for (size_t i = 0; i < vals_.size(); ++i)
      for (int j : live_at_def_[i]) live_over_[(size_t)j].push_back((int)i);
    sroot_.resize(vals_.size());
    croot_.resize(vals_.size());
    for (size_t i = 0; i < vals_.size(); ++i) sroot_[i] = croot_[i] = (int)i;
    copy_groups();
    // Inserts and in-place linear updates (OP_ADD/OP_SUB, Binary Add/Sub)
    // first: they are the copies inside a trip.
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Insert) {
        const ValueId x = m_.in(op, 0);
        bool once = true;
        for (int k = 1; k < op.n_in; ++k) once = once && m_.in(op, k).v != x.v;
        if (once) merge(x, m_.out(op), true, cell_ok);
      } else if (is_inplace_linear_op(m_, op)) {
        merge(m_.in(op, 0), m_.out(op), true, cell_ok);
      }
    }
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      if (op.kind == OpKind::If) {
        for (int b = 0; b < 2; ++b) {
          const std::optional<Op> y = yield_of(m_, m_.region(op, b));
          for (int k = 0; y && k < op.n_out; ++k)
            merge(m_.in(*y, k), m_.out(op, k), true, cell_ok);
        }
      } else if (op.kind == OpKind::For) {
        const Region& body = m_.region(op, 0);
        const std::optional<Op> y = yield_of(m_, body);
        for (int k = 0; y && k < op.n_out; ++k) {
          const ValueId a = body.args[(size_t)k + 1];
          merge(m_.in(*y, k), a, true, cell_ok);
          merge(m_.in(*y, k), m_.out(op, k), true, cell_ok);
          merge(m_.in(op, 2 + k), a, true, cell_ok);
        }
      } else if (op.kind == OpKind::While) {
        // The before region's arguments take the initial values and the
        // after region's Yield; the before region's Yield forwards
        // (condition, values...) to the after region's arguments and, on
        // exit, to the results. The two counts may differ.
        const Region& before = m_.region(op, 0);
        const Region& after = m_.region(op, 1);
        const std::optional<Op> yb = yield_of(m_, before);
        const std::optional<Op> ya = yield_of(m_, after);
        for (int j = 0; yb && j < op.n_out && j + 1 < yb->n_in; ++j) {
          const ValueId f = m_.in(*yb, j + 1);
          if ((size_t)j < after.args.size())
            merge(f, after.args[(size_t)j], true, cell_ok);
          merge(f, m_.out(op, j), true, cell_ok);
        }
        for (int k = 0; k < op.n_in && (size_t)k < before.args.size(); ++k) {
          const ValueId a = before.args[(size_t)k];
          if (ya && k < ya->n_in) merge(m_.in(*ya, k), a, true, cell_ok);
          merge(m_.in(op, k), a, true, cell_ok);
        }
      }
    }
  }

  // Sets Module::storage_of for the storage classes.
  void apply_storage(Module& m) const {
    for (size_t v = m.storage_of.size(); v < m.types.size(); ++v)
      m.storage_of.push_back((uint32_t)v);
    for (size_t i = 0; i < vals_.size(); ++i) {
      const int r = find(sroot_, (int)i);
      if (r != (int)i) m.storage_of[vals_[i]] = vals_[(size_t)r];
    }
  }
  // Calls unite(a, b) for the members of each shared adjoint cell.
  template <class F>
  void cells(F&& unite) const {
    for (size_t i = 0; i < vals_.size(); ++i) {
      const int r = find(croot_, (int)i);
      if (r != (int)i) unite(ValueId{vals_[i]}, ValueId{vals_[(size_t)r]});
    }
  }

 private:
  using Bits = std::vector<uint64_t>;

  void consider(ValueId v, const std::vector<uint8_t>& pinned,
                const std::vector<uint8_t>& excluded) {
    if (m_.type(v).size() < 2 || pinned[v.v] ||
        (v.v < excluded.size() && excluded[v.v]) || kidx_[v.v] >= 0)
      return;
    kidx_[v.v] = (int32_t)vals_.size();
    vals_.push_back(v.v);
  }
  int k(ValueId v) const { return v.v < kidx_.size() ? kidx_[v.v] : -1; }
  static void set(Bits& b, int i) { b[(size_t)i >> 6] |= 1ull << (i & 63); }
  static void reset(Bits& b, int i) {
    b[(size_t)i >> 6] &= ~(1ull << (i & 63));
  }
  static void unite(Bits& a, const Bits& b) {
    for (size_t w = 0; w < a.size(); ++w) a[w] |= b[w];
  }
  void use(Bits& b, ValueId v) const {
    const int i = k(v);
    if (i >= 0) set(b, i);
  }
  void kill(Bits& b, ValueId v) const {
    const int i = k(v);
    if (i >= 0) reset(b, i);
  }
  // The values live where v is defined, but v.
  void define(ValueId v, const Bits& live) {
    const int i = k(v);
    if (i < 0) return;
    std::vector<int>& l = live_at_def_[(size_t)i];
    l.clear();
    for (size_t w = 0; w < live.size(); ++w)
      for (uint64_t bits = live[w]; bits; bits &= bits - 1) {
        const int j = (int)(w * 64 + (size_t)__builtin_ctzll(bits));
        if (j != i) l.push_back(j);
      }
  }

  // Per loop op: the candidates that its regions use and that are defined
  // outside it; they stay live through every trip.
  void free_values() {
    std::vector<OpId> owner(m_.regions.size());
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      for (int r = 0; r < op.n_regions; ++r) owner[op.region_id(r).v] = oi;
    }
    for (size_t i = 0; i < vals_.size(); ++i) {
      const uint32_t v = vals_[i];
      const RegionId home = info_.def_region[v];
      for (const auto& u : info_.uses[v]) {
        RegionId r = info_.op_region[u.first.v];
        while (r.valid() && r != home) {
          const OpId o = owner[r.v];
          if (!o.valid()) break;
          if (is_loop(m_.op(o).kind)) {
            Bits& b = loop_free_[o.v];
            if (b.empty()) b.assign(words_, 0);
            set(b, (int)i);
          }
          r = info_.op_region[o.v];
        }
      }
    }
  }
  Bits loop_free(OpId oi) const {
    auto it = loop_free_.find(oi.v);
    return it == loop_free_.end() ? Bits(words_, 0) : it->second;
  }

  // Backward liveness of the candidates: returns the live set at the
  // region's start, given the live set at its end.
  Bits live_region(RegionId r, Bits live) {
    const std::vector<OpId>& ops = m_.region(r).ops;
    for (size_t p = ops.size(); p-- > 0;) {
      const OpId oi = ops[p];
      const Op op = m_.op(oi);
      for (int j = 0; j < op.n_out; ++j) define(m_.out(op, j), live);
      for (int j = 0; j < op.n_out; ++j) kill(live, m_.out(op, j));
      switch (op.kind) {
        case OpKind::If: {
          const Bits base = live;
          for (int b = 0; b < 2; ++b)
            unite(live, live_region(op.region_id(b), base));
          break;
        }
        case OpKind::For: {
          const RegionId body = op.region_id(0);
          Bits out = live;
          unite(out, loop_free(oi));
          Bits in = live_region(body, out);
          for (ValueId a : m_.region(body).args) define(a, in);
          for (ValueId a : m_.region(body).args) kill(in, a);
          unite(live, in);
          break;
        }
        case OpKind::While: {
          Bits out = live;
          unite(out, loop_free(oi));
          for (int b = 0; b < 2; ++b) {
            const RegionId reg = op.region_id(b);
            Bits in = live_region(reg, out);
            for (ValueId a : m_.region(reg).args) define(a, in);
            for (ValueId a : m_.region(reg).args) kill(in, a);
            unite(live, in);
          }
          break;
        }
        case OpKind::Const:
        case OpKind::Arg:
        case OpKind::Unary:
        case OpKind::Binary:
        case OpKind::Ternary:
        case OpKind::Cmp:
        case OpKind::Select:
        case OpKind::Cast:
        case OpKind::Extract:
        case OpKind::Insert:
        case OpKind::Gather:
        case OpKind::ScatterAdd:
        case OpKind::Broadcast:
        case OpKind::Reshape:
        case OpKind::Concat:
        case OpKind::Reduce:
        case OpKind::CallKernel:
        case OpKind::Yield:
        case OpKind::TargetAdd:
        case OpKind::Reject:
        case OpKind::FatalError:
        case OpKind::Print:
        case OpKind::Rng:
        case OpKind::TapePushF64:
        case OpKind::TapePopF64:
        case OpKind::TapePushBit:
        case OpKind::TapePopBit:
        case OpKind::TapePushTrip:
        case OpKind::TapePopTrip:
        case OpKind::TapeReadF64:
        case OpKind::TapeReadBit:
        case OpKind::TapeReadTrip:
        case OpKind::AdjAccum:
        case OpKind::AdjZero:
        case OpKind::AdjRead:
        case OpKind::Copy:
        case OpKind::CheckIndex:
        case OpKind::DotRun:
        case OpKind::Count_:
          break;
      }
      for (int j = 0; j < op.n_in; ++j) use(live, m_.in(op, j));
    }
    return live;
  }

  static int find(std::vector<int>& root, int i) {
    while (root[(size_t)i] != i) {
      root[(size_t)i] = root[(size_t)root[(size_t)i]];
      i = root[(size_t)i];
    }
    return i;
  }
  static int find(const std::vector<int>& root, int i) {
    while (root[(size_t)i] != i) i = root[(size_t)i];
    return i;
  }
  // A root without an entry is a class of one.
  static std::vector<int> class_of(const std::map<int, std::vector<int>>& cls,
                                   int r) {
    auto it = cls.find(r);
    return it == cls.end() ? std::vector<int>{r} : it->second;
  }

  // The interpreter copies the values of an If join, a loop's initial
  // values and a loop's results one at a time. A destination may share
  // storage with the source at its own position only: otherwise one copy
  // could overwrite a source that a later copy reads.
  void copy_groups() {
    auto add = [&](const ValueId* src, const ValueId* dst, size_t n) {
      Group g;
      for (size_t i = 0; i < n; ++i) g.push_back({k(src[i]), k(dst[i])});
      const int id = (int)groups_.size();
      for (const auto& [a, b] : g) {
        if (a >= 0) group_of_[a].push_back(id);
        if (b >= 0) group_of_[b].push_back(id);
      }
      groups_.push_back(std::move(g));
    };
    group_of_.assign(vals_.size(), {});
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      const ValueId* outs = &m_.operands[op.first_out];
      if (op.kind == OpKind::If) {
        for (int b = 0; b < 2; ++b) {
          const std::optional<Op> y = yield_of(m_, m_.region(op, b));
          if (y && y->n_in == op.n_out)
            add(&m_.operands[y->first_in], outs, (size_t)op.n_out);
        }
      } else if (op.kind == OpKind::For) {
        const Region& body = m_.region(op, 0);
        const size_t n = body.args.size() - 1;
        add(&m_.operands[op.first_in + 2], body.args.data() + 1, n);
        add(body.args.data() + 1, outs, n);
      } else if (op.kind == OpKind::While) {
        const Region& before = m_.region(op, 0);
        const Region& after = m_.region(op, 1);
        add(&m_.operands[op.first_in], before.args.data(), before.args.size());
        const std::optional<Op> y = yield_of(m_, before);
        if (y && y->n_in >= 1) {
          const ValueId* fwd = &m_.operands[y->first_in + 1];
          add(fwd, outs, std::min<size_t>((size_t)y->n_in - 1, op.n_out));
          add(fwd, after.args.data(),
              std::min<size_t>((size_t)y->n_in - 1, after.args.size()));
        }
      }
    }
  }
  // Whether a candidate of `small` interferes with one of the class whose
  // root is `large` (interfere() over every pair, from the small side).
  bool interferes(const std::vector<int>& small, int large) {
    for (int j : small) {
      for (int i : live_at_def_[(size_t)j])
        if (find(sroot_, i) == large) return true;
      for (int i : live_over_[(size_t)j])
        if (find(sroot_, i) == large) return true;
    }
    return false;
  }
  // flows_ok of the union of two classes that each pass it, from the small
  // side: a new violation reads a member of one and defines one of the
  // other.
  bool flows_ok_join(std::vector<int>& root, const std::vector<int>& small,
                     int small_root, int large_root) {
    const auto in_union = [&](ValueId v) {
      const int i = k(v);
      if (i < 0) return false;
      const int r = find(root, i);
      return r == small_root || r == large_root;
    };
    const auto allowed = [&](const Op& op, int pos) {
      return ((op.kind == OpKind::Insert || is_inplace_linear_op(m_, op)) &&
              pos == 0) ||
             (op.kind == OpKind::For && pos >= 2) || op.kind == OpKind::While;
    };
    for (int j : small) {
      const uint32_t v = vals_[(size_t)j];
      // An op that reads this member and defines a member of the union.
      for (const auto& u : info_.uses[v]) {
        const Op op = m_.op(u.first);
        if (op.kind == OpKind::Yield || allowed(op, u.second)) continue;
        for (int o = 0; o < op.n_out; ++o)
          if (in_union(m_.out(op, o))) return false;
      }
      // The op that defines this member, reading a member of the union.
      if (info_.is_arg[v] || !info_.def_op[v].valid()) continue;
      const Op op = m_.op(info_.def_op[v]);
      if (op.kind == OpKind::Yield) continue;
      for (int p = 0; p < op.n_in; ++p)
        if (!allowed(op, p) && in_union(m_.in(op, p))) return false;
    }
    return true;
  }
  // copies_ok of the union of two classes that each pass it: a new
  // violation lies in a copy group of a member of the small one.
  bool copies_ok_join(const std::vector<int>& small, int small_root,
                      int large_root) {
    const auto in_union = [&](int i) {
      if (i < 0) return false;
      const int r = find(sroot_, i);
      return r == small_root || r == large_root;
    };
    std::set<int> seen;
    for (int i : small)
      for (int g : group_of_[(size_t)i]) {
        if (!seen.insert(g).second) continue;
        const Group& pairs = groups_[(size_t)g];
        for (size_t d = 0; d < pairs.size(); ++d) {
          if (!in_union(pairs[d].second)) continue;
          for (size_t j = 0; j < pairs.size(); ++j) {
            const int src = pairs[j].first;
            if (j != d && in_union(src) && src != pairs[d].first) return false;
          }
        }
      }
    return true;
  }
  // Joins the classes of roots a and b under the smaller root; the member
  // list of the larger class moves, the smaller one's is appended.
  static void join(std::vector<int>& root,
                   std::map<int, std::vector<int>>& classes, int a, int b) {
    std::vector<int> ca = class_of(classes, a);
    std::vector<int> cb = class_of(classes, b);
    if (ca.size() < cb.size()) std::swap(ca, cb);
    ca.insert(ca.end(), cb.begin(), cb.end());
    classes.erase(a);
    classes.erase(b);
    const int r = std::min(a, b);
    root[(size_t)a] = root[(size_t)b] = r;
    classes[r] = std::move(ca);
  }
  // The member list of a class without copying a large one.
  static const std::vector<int>& members(
      const std::map<int, std::vector<int>>& classes, int r,
      std::vector<int>* single) {
    auto it = classes.find(r);
    if (it != classes.end()) return it->second;
    *single = {r};
    return *single;
  }

  void merge(ValueId x, ValueId y, bool cell,
             const std::vector<uint8_t>* cell_ok) {
    const int a = k(x), b = k(y);
    if (a < 0 || b < 0 || m_.type(x).size() != m_.type(y).size()) return;
    const int ra = find(sroot_, a), rb = find(sroot_, b);
    if (ra != rb) {
      std::vector<int> one_a, one_b;
      const std::vector<int>& ca = members(sclasses_, ra, &one_a);
      const std::vector<int>& cb = members(sclasses_, rb, &one_b);
      const bool a_small = ca.size() <= cb.size();
      const std::vector<int>& small = a_small ? ca : cb;
      const int small_root = a_small ? ra : rb;
      const int large_root = a_small ? rb : ra;
      if (interferes(small, large_root)) return;
      if (!flows_ok_join(sroot_, small, small_root, large_root) ||
          !copies_ok_join(small, small_root, large_root))
        return;
      join(sroot_, sclasses_, ra, rb);
    }
    if (!cell || !cell_ok || !(*cell_ok)[x.v] || !(*cell_ok)[y.v]) return;
    const int ca_r = find(croot_, a), cb_r = find(croot_, b);
    if (ca_r == cb_r) return;
    std::vector<int> one_a, one_b;
    const std::vector<int>& ca = members(cclasses_, ca_r, &one_a);
    const std::vector<int>& cb = members(cclasses_, cb_r, &one_b);
    const bool a_small = ca.size() <= cb.size();
    if (!flows_ok_join(croot_, a_small ? ca : cb, a_small ? ca_r : cb_r,
                       a_small ? cb_r : ca_r))
      return;
    join(croot_, cclasses_, ca_r, cb_r);
  }

  const Module& m_;
  const FnInfo& info_;
  RegionId body_;
  std::vector<int32_t> kidx_;
  std::vector<uint32_t> vals_;
  size_t words_ = 0;
  std::vector<std::vector<int>> live_at_def_, live_over_;
  std::unordered_map<uint32_t, Bits> loop_free_;
  std::vector<int> sroot_, croot_;
  std::map<int, std::vector<int>> sclasses_, cclasses_;
  // Copy groups: (source, destination) candidate indices, -1 for others.
  using Group = std::vector<std::pair<int, int>>;
  std::vector<Group> groups_;
  std::vector<std::vector<int>> group_of_;
};

}  // namespace

void coalesce_versions(Module& m, uint32_t fn_idx) {
  const FnInfo info = analyze(m, fn_idx);
  VersionCoalescer c(m, fn_idx, info, {});
  if (c.empty()) return;
  c.run(nullptr);
  c.apply_storage(m);
}

// ---------------------------------------------------------------------------
// Reverse AD

namespace {

using ValueMap = std::unordered_map<uint32_t, ValueId>;

// The fewest terms (per element of the cell) whose sum folds compensated
// (kCompensated). Measured on the UDF density pilots against 80-digit
// values, a sequential sum is off by up to 12 ULP at 64 terms, 27 at 128
// and 210 at 1000; a compensated one stays within 4. The line sits where
// the LDA loop (400 terms per element, 4110 ULP sequential) and the pilots
// (1000) fold, and where the cost of folding a sum stays under 1%.
// kFoldMinTerms (stanlir.hpp) is 256.

// A For loop's trip count, or a bound on it, from what preparation knows:
// constant and data bounds, and a bound that reads an element of a
// constant or data array (`for (i in 1:J[n])`: at most max(J) trips).
// -1 when neither is known.
int64_t static_trips(const Module& m, const std::vector<OpId>& def_op,
                     const Op& loop) {
  if (loop.kind != OpKind::For || loop.n_in < 2) return -1;
  // The smallest (want_max false) or largest value that v can take.
  std::function<bool(ValueId, bool, double*)> range;
  range = [&](ValueId v, bool want_max, double* x) {
    if (v.v >= def_op.size() || !def_op[v.v].valid()) return false;
    const Op d = m.op(def_op[v.v]);
    const auto values = [&](const double* p, int64_t n) {
      if (!p || n < 1) return false;
      double r = p[0];
      for (int64_t k = 1; k < n; ++k)
        r = want_max ? std::max(r, p[k]) : std::min(r, p[k]);
      *x = r;
      return true;
    };
    const int64_t n = m.type(v).size();
    switch (d.kind) {
      case OpKind::Const:
        return d.aux + n <= m.pool.size() && values(m.pool.data() + d.aux, n);
      case OpKind::Arg:
        return d.aux + n <= m.data_pool.size() &&
               values(m.data_pool.data() + d.aux, n);
      case OpKind::Cast:
        return d.sub != (uint16_t)CastOp::ToI1 &&
               range(m.in(d, 0), want_max, x);
      case OpKind::Extract: {
        // Any element of the array.
        const ValueId a = m.in(d, 0);
        if (a.v >= def_op.size() || !def_op[a.v].valid()) return false;
        const Op da = m.op(def_op[a.v]);
        const int64_t na = m.type(a).size();
        if (da.kind == OpKind::Const)
          return da.aux + na <= m.pool.size() &&
                 values(m.pool.data() + da.aux, na);
        if (da.kind == OpKind::Arg)
          return da.aux + na <= m.data_pool.size() &&
                 values(m.data_pool.data() + da.aux, na);
        return false;
      }
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Copy:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::DotRun:
      case OpKind::CallKernel:
      case OpKind::Rng:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::For:
      case OpKind::While:
      case OpKind::If:
      case OpKind::Yield:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapeReadF64:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadTrip:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapeReadBit:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::AdjAccum:
      case OpKind::CheckIndex:
      case OpKind::Count_:
        return false;
    }
    return false;
  };
  double lo, hi;
  if (!range(m.in(loop, 0), false, &lo) || !range(m.in(loop, 1), true, &hi))
    return -1;
  return std::max<int64_t>(0, (int64_t)hi - (int64_t)lo + 1);
}

bool is_density_pullback(const Module& m, const Op& op);
bool summed_density_pullback(const Module& m, const Op& op);

class ReverseAd {
 public:
  ReverseAd(Module& m, uint32_t fn_idx, AdOptions opt)
      : m_(m), fn_idx_(fn_idx), opt_(opt), b_(m) {}

  AdResult run();

 private:
  // --- analysis
  void plan_in_place();
  void plan_cells();
  void plan_versions();
  void plan_unit_seeds();
  void assign_cells();
  void release_defs(OpId oi);
  void release(ValueId v) {
    flush_recip_cell(v);
    if (versioned_[v.v]) b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
  }
  bool is_callback() const {
    return m_.functions[fn_idx_].role == FunctionRole::Callback;
  }
  bool is_scalar_one(ValueId v) const;
  bool is_param_scalar(ValueId v) const;
  void plan_reciprocals();
  void plan_reciprocals_region(
      RegionId r, const std::unordered_map<uint32_t, ValueId>& ancestor_inv);
  ValueId get_bwd_recip(OpId oi, ValueId denom, ValueId y, ValueMap& map);
  void add_recip_coeff(ValueId x, ValueId r, ValueId coeff);
  void flush_recip(ValueId x);
  void flush_recip_cell(ValueId v);
  void flush_all_recips();
  bool pullback(const Op& op) const;
  void mark_reads(OpId oi);
  bool remat_op(OpId oi) const;
  bool plan_remat();
  bool has_reverse(OpId oi) const;
  void plan_fused_loops();
  void plan_saves();
  bool plan_rev(OpId oi);
  // Adjoints as values: a scalar that one straight-line region defines and
  // uses up gets its adjoint as an SSA value of the Bwd, the sum of its
  // uses' contributions in reverse op order, with no cell to zero, add to
  // and read back.
  void plan_values();
  bool value_rule(OpId oi, int k) const;
  void contribute(ValueId x, ValueId c) {
    auto it = adjv_.find(x.v);
    if (it == adjv_.end())
      adjv_[x.v] = c;
    else
      it->second = b_.binary(BinaryOp::Add, it->second, c);
  }
  // The adjoint of y: its cell, or the sum of its contributions (0 when
  // nothing used it).
  ValueId seed_of(ValueId y) {
    flush_recip_cell(y);
    if (!va_[y.v]) return adj_read(y);
    auto it = adjv_.find(y.v);
    return it != adjv_.end() ? it->second : b_.constant(0.0);
  }
  bool va(ValueId v) const { return va_[v.v] != 0; }
  uint32_t cell_class(ValueId v) const {
    uint32_t r = v.v;
    while (uf_[r] != r) r = uf_[r];
    return r;
  }
  bool same_cell(ValueId a, ValueId b) const {
    return active(m_, a) && active(m_, b) && cell_class(a) == cell_class(b);
  }
  ValueId final_version(ValueId v) const {
    while (overwriter_[v.v].valid()) v = m_.out(m_.op(overwriter_[v.v]));
    return v;
  }
  bool reads(const Op& op, uint8_t mask) const;

  // --- Fwd
  void clone_into(RegionId src, RegionId dst, bool emit_yield = true);
  void emit_fused_for(OpId oi, RegionId dst);

  // --- Bwd
  struct Transfer {
    ValueId src, dst;
  };
  void gen_region(RegionId r, const std::vector<Transfer>& transfers,
                  ValueMap map, bool skip_owned_zero = false);
  void gen_op(OpId oi, ValueMap& map);
  void gen_for(OpId oi, ValueMap& map);
  void gen_while(OpId oi, ValueMap& map);
  void gen_if(OpId oi, ValueMap& map);
  void gen_kernel(const Op& op, ValueMap& map);
  ValueId pv(const ValueMap& map, ValueId v) const {
    auto it = map.find(v.v);
    return it == map.end() ? v : it->second;
  }
  ValueId fresh(ValueId like) {
    Type t = m_.type(like);
    t.flags = 0;
    return b_.new_value(t);
  }
  ValueId adj_read(ValueId v) {
    flush_recip_cell(v);
    settle(v);
    return b_.emit1(OpKind::AdjRead, 0, {v}, [&] {
      Type t = m_.type(v);
      t.flags = 0;
      return t;
    }());
  }
  void accum(AdjMode mode, const std::vector<ValueId>& ins, uint32_t aux = 0,
             uint8_t law = 0) {
    uint8_t flags = kEffect;
    if (mode == AdjMode::InsertPull) {
      flush_recip_cell(ins[1]);
      settle(ins[1]);  // it reads that cell
    }
    if (mode != AdjMode::Assign)
      for (int k = 0; k < 3 && k < (int)ins.size(); ++k)
        if (adj_writes(mode, aux, law, k) &&
            (fold(ins[(size_t)k]) || many(mode, ins, k)))
          flags |= kCompensated;
    b_.emit(OpKind::AdjAccum, (uint16_t)mode, ins, {}, aux, law, flags);
  }
  // The value of v's cell's compensation cell, made on first use; kNone
  // when v has no cell.
  ValueId comp_value(ValueId v);
  // An adjoint op outside every loop that adds at least kFoldMinTerms terms
  // to one element (a vectorized loop's sum into a scalar's cell: a
  // broadcast operand's rule, a scatter, a sum): it folds them
  // compensated, and the compensation reaches the cell when the cell is
  // next read (settle), before a loop, or at the end of the Bwd.
  bool many(AdjMode mode, const std::vector<ValueId>& ins, int k);
  std::vector<std::pair<ValueId, ValueId>> pending_;  // (cell value, comp)
  void settle(ValueId v);
  void settle_all() {
    for (const auto& p : pending_) flush_comp(p.first, p.second);
    pending_.clear();
  }
  void flush_comp(ValueId cell_v, ValueId comp) {
    const ValueId c = b_.emit1(OpKind::AdjRead, 0, {comp}, [&] {
      Type t = m_.type(comp);
      t.flags = 0;
      return t;
    }());
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole, {cell_v, c}, {}, 0, 0,
            kEffect);
    b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  }
  // Folds across loop trips (kCompensated): an addition, inside the reverse
  // of a loop, to the cell of a value from outside the loop, whose cell no
  // value inside the loop shares. Such a cell gets a compensation cell,
  // zeroed before and added to the cell after the outermost loop of the
  // nest that the value is outside of.
  bool inside(RegionId r, RegionId body) const {
    while (r.valid()) {
      if (r == body) return true;
      r = info_.region_parent[r.v];
    }
    return false;
  }
  bool fold(ValueId v);
  struct OpenLoop {
    RegionId body;
    int64_t trips;                      // known at preparation, or -1
    std::vector<uint32_t> flush, zero;  // adjoint cells
  };
  std::vector<OpenLoop> loops_;  // the loops whose reverse is being emitted
  std::map<uint32_t, ValueId> comp_value_;  // cell -> a value of its comp cell
  std::vector<std::vector<uint32_t>> members_;  // cell -> values
  OpKind pop_kind(OpKind pop, OpKind read) const {
    return opt_.multi_sweep ? read : pop;
  }

  Module& m_;
  uint32_t fn_idx_;
  AdOptions opt_;
  Builder b_;
  FnInfo info_;
  std::vector<OpId> overwriter_;  // value -> in-place Insert
  std::vector<uint8_t> in_place_, save_old_, scratch_push_, push_flag_;
  std::vector<uint8_t> pb_, rev_, needed_;
  // Independent For loops fused into a single Fwd+Bwd loop
  // (FunctionRole::FwdBwd).
  std::vector<uint8_t> fused_for_, fused_body_, tape_repeated_, fused_outer_;
  // Rematerialization: values the Bwd recomputes instead of saving, and Ifs
  // whose condition it recomputes instead of pushing a bit.
  std::vector<uint8_t> remat_, if_remat_;
  std::vector<uint32_t> uf_;
  std::vector<uint8_t> versioned_;           // in a cell class of plan_versions
  std::vector<std::vector<ValueId>> saves_;  // per region
  std::vector<std::vector<ValueId>> owned_;  // per region: one per class
  std::vector<uint32_t> class_id_;           // per value
  std::vector<uint8_t> va_;                  // adjoint as a value
  ValueMap adjv_;  // value -> its adjoint so far in the Bwd being emitted
  // Cross-forward/reverse reciprocal CSE (non-Callback only).
  std::vector<ValueId> op_recip_;
  std::unordered_map<uint32_t, uint32_t> inplace_linear_site_;
  std::unordered_map<uint32_t, uint32_t> region_div_count_;
  std::unordered_map<uint32_t, ValueId> bwd_recip_;
  struct PendingRecip {
    ValueId r;
    ValueId coeff;
  };
  // Deferred scalar contributions of the form coeff * r (r = 1/x) in the
  // current region, factored as (sum_i coeff_i) * r on flush to avoid
  // (+inf)+(-inf)=NaN cancellation and redundant multiplications.
  std::unordered_map<uint32_t, PendingRecip> pending_recip_;
  RegionId cur_bwd_region_;
};

ValueId ReverseAd::comp_value(ValueId v) {
  Function& fn = m_.functions[fn_idx_];
  if (v.v >= fn.val_to_adj_cell.size() || fn.val_to_adj_cell[v.v] == kNone ||
      !active(m_, v) || (v.v < va_.size() && va_[v.v]))
    return ValueId{kNone};
  const uint32_t cell = fn.val_to_adj_cell[v.v];
  auto it = comp_value_.find(cell);
  if (it == comp_value_.end()) {
    // A cell beside it, of its size.
    Type t = m_.type(v);
    t.flags = 0;
    const ValueId c = b_.new_value(t);
    const uint32_t ci = (uint32_t)fn.adj_cell_offset.size();
    fn.adj_cell_offset.push_back(fn.n_adj);
    fn.n_adj += m_.types[c.v].size();
    fn.n_adj_cells = (uint32_t)fn.adj_cell_offset.size();
    fn.val_to_adj_cell.resize(m_.types.size(), kNone);
    fn.val_to_adj_cell[c.v] = ci;
    fn.comp_cell.resize(fn.n_adj_cells, kNone);
    fn.comp_cell[cell] = ci;
    it = comp_value_.emplace(cell, c).first;
  }
  return it->second;
}

bool ReverseAd::many(AdjMode mode, const std::vector<ValueId>& ins, int k) {
  if (!loops_.empty() || m_.functions[fn_idx_].role == FunctionRole::Callback)
    return false;
  int seed = -1;
  switch (mode) {
    case AdjMode::Whole:
      seed = 1;
      break;
    case AdjMode::Scatter:
      seed = 1;
      break;
    case AdjMode::GatherFrom:
    case AdjMode::SelectRoute:
      seed = 2;
      break;
    case AdjMode::UnaryRule:
      seed = 3;
      break;
    case AdjMode::BinaryRule:
      seed = 5;
      break;
    case AdjMode::TernaryRule:
      seed = 7;
      break;
    default:
      return false;
  }
  const ValueId dst = ins[(size_t)k];
  const int64_t terms = m_.type(ins[(size_t)seed]).size();
  if (terms < kFoldMinTerms) return false;
  // One element gets every term (a scatter's targets are its own business
  // unless the cell has one element).
  if (m_.type(dst).size() != 1) return false;
  const ValueId comp = comp_value(dst);
  if (comp.v == kNone) return false;
  for (const auto& p : pending_)
    if (p.second.v == comp.v) return true;
  b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  pending_.push_back({dst, comp});
  return true;
}

void ReverseAd::settle(ValueId v) {
  const Function& fn = m_.functions[fn_idx_];
  if (v.v >= fn.val_to_adj_cell.size() || fn.val_to_adj_cell[v.v] == kNone)
    return;
  const uint32_t cell = fn.val_to_adj_cell[v.v];
  for (size_t k = 0; k < pending_.size(); ++k) {
    const ValueId cv = pending_[k].first;
    if (fn.val_to_adj_cell[cv.v] != cell) continue;
    flush_comp(cv, pending_[k].second);
    pending_.erase(pending_.begin() + (ptrdiff_t)k);
    return;
  }
}

bool ReverseAd::fold(ValueId v) {
  if (loops_.empty() || v.v >= info_.defined.size() || !info_.defined[v.v] ||
      !active(m_, v) || va_[v.v])
    return false;
  Function& fn = m_.functions[fn_idx_];
  if (v.v >= fn.val_to_adj_cell.size() || fn.val_to_adj_cell[v.v] == kNone)
    return false;
  const uint32_t cell = fn.val_to_adj_cell[v.v];
  OpenLoop& inner = loops_.back();
  for (uint32_t u : members_[cell])
    if (inside(info_.def_region[u], inner.body)) return false;
  // The terms: one per trip of each loop of the nest that v is outside of.
  // Fewer than kFoldMinTerms, all known at preparation, stay sequential.
  int64_t terms = 1;
  bool outside = false;
  for (const OpenLoop& l : loops_) {
    outside = outside || !inside(info_.def_region[v.v], l.body);
    if (!outside) continue;
    if (l.trips < 0 || terms < 0) {
      terms = -1;
    } else {
      terms =
          std::min<int64_t>(terms * std::max<int64_t>(l.trips, 0), INT32_MAX);
    }
  }
  const bool req_comp =
      fn.role != FunctionRole::Callback && info_.def_op[v.v].valid() &&
      (m_.op(info_.def_op[v.v]).flags & kRequiresCompensatedAdjoint) != 0;
  if (!req_comp &&
      !folds_compensated(fn.role, terms, m_.type(v).size(),
                         inside(info_.def_region[v.v], loops_.front().body)))
    return false;
  comp_value(v);
  const auto note = [](std::vector<uint32_t>& cells, uint32_t c) {
    if (std::find(cells.begin(), cells.end(), c) == cells.end())
      cells.push_back(c);
  };
  // Zeroed before, and added to the cell after, the outermost open loop
  // that v is outside of: the fold runs across every trip of the nest.
  for (OpenLoop& l : loops_)
    if (!inside(info_.def_region[v.v], l.body)) {
      note(l.zero, cell);
      note(l.flush, cell);
      break;
    }
  return true;
}

bool ReverseAd::reads(const Op& op, uint8_t mask) const {
  switch (op.kind) {
    case OpKind::Unary:
      return (unary_reads((UnaryOp)op.sub) & mask) != 0;
    case OpKind::Binary:
      return (binary_reads((BinaryOp)op.sub) & mask) != 0;
    case OpKind::Ternary:
      return (mask & (kReadsA | kReadsB)) != 0;
    case OpKind::Reduce:
      return (reduce_reads((ReduceOp)op.sub) & mask) != 0;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::DotRun:
    case OpKind::CallKernel:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      return false;
  }
  return false;
}

void ReverseAd::plan_in_place() {
  const Function& fn = m_.functions[fn_idx_];
  std::set<uint32_t> pinned;
  for (ValueId p : fn.params) pinned.insert(p.v);
  for (ValueId r : fn.results) pinned.insert(r.v);
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind != OpKind::Insert) continue;
    const ValueId x = m_.in(op, 0), y = m_.out(op);
    const RegionId r = info_.op_region[oi.v];
    if (pinned.count(x.v) || info_.def_region[x.v] != r ||
        overwriter_[x.v].valid() || m_.type(x).size() != m_.type(y).size())
      continue;
    if (info_.def_op[x.v].valid()) {
      const OpKind k = m_.op(info_.def_op[x.v]).kind;
      if (k == OpKind::Const || k == OpKind::Arg) continue;
    }
    bool ok = true;
    for (const auto& u : info_.uses[x.v]) {
      if (u.first == oi) {
        ok = ok && u.second == 0;
      } else {
        ok = ok && info_.op_region[u.first.v] == r &&
             info_.op_pos[u.first.v] < info_.op_pos[oi.v];
      }
    }
    if (!ok) continue;
    overwriter_[x.v] = oi;
    in_place_[oi.v] = 1;
    m_.storage_of[y.v] = storage_root(m_, x.v);
  }
}

void ReverseAd::plan_cells() {
  uf_.resize(m_.types.size());
  for (size_t v = 0; v < uf_.size(); ++v) uf_[v] = (uint32_t)v;
  auto unite = [&](ValueId a, ValueId b) {
    if (!active(m_, a) || !active(m_, b)) return;
    const uint32_t ra = cell_class(a), rb = cell_class(b);
    if (ra != rb) uf_[std::max(ra, rb)] = std::min(ra, rb);
  };
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind == OpKind::Copy) unite(m_.in(op, 0), m_.out(op));
    if (op.kind == OpKind::Insert && in_place_[oi.v])
      unite(m_.in(op, 0), m_.out(op));
  }
}

// Container versions that the reverse sweep never reads share storage, and
// those with a cell of their own may share one cell (VersionCoalescer).
void ReverseAd::plan_versions() {
  // An in-place Insert that saves nothing is a version like any other:
  // VersionCoalescer plans it again together with the branch and loop
  // versions around it. The Inserts that save the old element keep their
  // storage, and their values stay out of the coalescing.
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (!in_place_[oi.v]) continue;
    m_.storage_of[m_.out(op).v] = m_.out(op).v;
    if (!save_old_[oi.v]) {
      in_place_[oi.v] = 0;
      overwriter_[m_.in(op, 0).v] = OpId{};
    }
  }
  for (OpId oi : info_.ops)
    if (in_place_[oi.v]) {
      const Op op = m_.op(oi);
      m_.storage_of[m_.out(op).v] = storage_root(m_, m_.in(op, 0).v);
    }
  plan_cells();
  std::vector<uint8_t> excluded(needed_.begin(), needed_.end());
  for (size_t v = 0; v < excluded.size(); ++v) excluded[v] |= remat_[v];
  std::vector<uint32_t> class_size(uf_.size(), 0);
  for (size_t v = 0; v < uf_.size(); ++v)
    ++class_size[cell_class(ValueId{(uint32_t)v})];
  std::vector<uint8_t> cell_ok(m_.types.size(), 0);
  for (size_t v = 0; v < uf_.size(); ++v) {
    const ValueId x{(uint32_t)v};
    cell_ok[v] = active(m_, x) && class_size[cell_class(x)] == 1 && !va_[v] &&
                 !fused_outer_[v];
  }
  VersionCoalescer c(m_, fn_idx_, info_, excluded);
  if (c.empty()) return;
  c.run(&cell_ok);
  c.apply_storage(m_);
  c.cells([&](ValueId a, ValueId b) {
    const uint32_t ra = cell_class(a), rb = cell_class(b);
    if (ra != rb) uf_[std::max(ra, rb)] = std::min(ra, rb);
    versioned_[a.v] = versioned_[b.v] = 1;
  });
}

// A kernel call whose scalar output's adjoint is the sweep's seed may take
// its gradient in the forward (KernelSite::unit_seed, matrix_fns.cpp). That
// holds for an output whose one use is a TargetAdd, or a plain scalar Add
// whose own output holds, in the region that defines it: a TargetAdd adds
// the seed to the adjoint once, an Add passes it on unchanged, and a use in
// another region could run more than once per definition. Each site gets
// the mark only when every call of it qualifies. The kernel checks the
// adjoint again and replays its tape when it is not exactly 1, so the mark
// changes only where the gradient is computed, never its value.
void ReverseAd::plan_unit_seeds() {
  const Function& fn = m_.functions[fn_idx_];
  if (opt_.multi_sweep || fn.role != FunctionRole::LogProb) return;
  const size_t nv = m_.types.size();
  std::vector<uint8_t> result(nv, 0), unit(nv, 0);
  for (ValueId r : fn.results) result[r.v] = 1;
  const auto scalar = [&](ValueId v) {
    return m_.type(v).elem == Elem::F64 && m_.type(v).size() == 1;
  };
  // Uses follow definitions in the pre-order, so walking it backwards
  // settles an Add's output before the values that it adds.
  for (size_t p = info_.ops.size(); p-- > 0;) {
    const Op op = m_.op(info_.ops[p]);
    if (op.n_out != 1) continue;
    const ValueId y = m_.out(op);
    if (!active(m_, y) || !scalar(y) || result[y.v] ||
        info_.uses[y.v].size() != 1)
      continue;
    const OpId user = info_.uses[y.v][0].first;
    if (info_.op_region[user.v] != info_.def_region[y.v]) continue;
    const Op u = m_.op(user);
    if (u.kind == OpKind::TargetAdd) {
      unit[y.v] = u.n_in == 1;
    } else if (u.kind == OpKind::Binary && (BinaryOp)u.sub == BinaryOp::Add &&
               u.law == 0 && u.n_in == 2 && u.n_out == 1) {
      const ValueId a = m_.in(u, 0), b = m_.in(u, 1);
      unit[y.v] = a != b && scalar(a) && scalar(b) && unit[m_.out(u).v];
    }
  }
  std::vector<uint32_t> calls(m_.sites.size(), 0), marked(m_.sites.size(), 0);
  for (size_t oi = 0; oi < m_.num_ops(); ++oi) {
    const Op op = m_.op(OpId{(uint32_t)oi});
    if (op.kind == OpKind::CallKernel && op.aux < calls.size()) ++calls[op.aux];
  }
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind == OpKind::CallKernel &&
        op.sub == (uint16_t)KernelCall::Forward && op.n_out == 1 &&
        unit[m_.out(op).v])
      ++marked[op.aux];
  }
  for (size_t si = 0; si < m_.sites.size(); ++si) {
    if (marked[si] == 0 || marked[si] != calls[si]) continue;
    KernelSite& s = m_.sites[si];
    if (s.unit_seed || s.dyn_lengths != 0 || s.udata || s.rematerializable ||
        s.stateful || s.n_in > 6)
      continue;
    const Kernel* k = find_kernel(s.opcode);
    if (k == nullptr || k->forward != s.forward) continue;
    // A kernel without the fast path asks for no more scratch.
    const int64_t len = site_scratch_len(*k, s, true);
    if (len <= s.scratch_len) continue;
    s.unit_seed = true;
    s.scratch_len = len;
  }
}

// A version class's cell holds the adjoint of the member that is live at
// the matching point of the forward. Where the reverse sweep passes the
// definition of a member that does not continue another member in place,
// the cell goes back to zero before the earlier members accumulate.
void ReverseAd::release_defs(OpId oi) {
  const Op op = m_.op(oi);
  if (is_control(op.kind) || op.kind == OpKind::Yield) return;
  for (int k = 0; k < op.n_out; ++k) {
    const ValueId y = m_.out(op, k);
    if (!versioned_[y.v]) continue;
    if ((op.kind == OpKind::Insert || is_inplace_linear_op(m_, op)) &&
        same_cell(m_.in(op, 0), y))
      continue;
    b_.emit(OpKind::AdjZero, 0, {y}, {}, 0, 0, kEffect);
  }
}

// See ReverseAd::va_. The uses must all sit in the defining region, as
// ordinary ops whose contribution to the operand has a rule in plain ops
// (value_rule) or as its Yield; a value in a cell class of several values,
// a container, a kernel output, a result or a region argument keeps its
// cell.
void ReverseAd::plan_values() {
  const Function& fn = m_.functions[fn_idx_];
  va_.assign(m_.types.size(), 0);
  std::vector<uint8_t> pinned(m_.types.size(), 0);
  for (ValueId r : fn.results) pinned[r.v] = 1;
  for (ValueId p : fn.params) pinned[p.v] = 1;
  std::vector<uint32_t> class_size(uf_.size(), 0);
  for (size_t v = 0; v < uf_.size(); ++v)
    ++class_size[cell_class(ValueId{(uint32_t)v})];
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.n_out != 1 || op.n_regions != 0 || op.kind == OpKind::CallKernel)
      continue;
    const ValueId v = m_.out(op);
    const Type& t = m_.type(v);
    // A true scalar: a one-element container keeps its cell, which Insert
    // and the other container rules address.
    if (!active(m_, v) || t.elem != Elem::F64 || t.rank != 0 || pinned[v.v] ||
        class_size[cell_class(v)] != 1 || overwriter_[v.v].valid())
      continue;
    const RegionId r = info_.def_region[v.v];
    bool ok = true;
    for (const auto& u : info_.uses[v.v])
      ok = ok && info_.op_region[u.first.v] == r &&
           value_rule(u.first, u.second);
    va_[v.v] = ok;
  }
}

// Whether op `oi`'s contribution to the adjoint of operand k has a rule in
// plain ops (gen_op), or there is none.
bool ReverseAd::value_rule(OpId oi, int k) const {
  const Op op = m_.op(oi);
  // A yielded value takes the adjoint of the region argument or result that
  // it becomes (gen_region's transfers).
  if (op.kind == OpKind::Yield) return true;
  if (is_control(op.kind)) return false;
  if (!pb_[oi.v]) return true;
  // A scalar operand of an elementwise op over a container gets the sum of
  // the elements' contributions; the rules here are scalar.
  if (op.n_out != 1 || m_.type(m_.out(op)).rank != 0) return false;
  switch (op.kind) {
    case OpKind::Unary:
      switch ((UnaryOp)op.sub) {
        case UnaryOp::Neg:
        case UnaryOp::Exp:
        case UnaryOp::Log:
        case UnaryOp::Log1p:
        case UnaryOp::Square:
          return true;
        case UnaryOp::Inv:
          return !is_callback();
        default:
          return false;
      }
    case OpKind::Binary:
      switch ((BinaryOp)op.sub) {
        case BinaryOp::Add:
        case BinaryOp::Sub:
        case BinaryOp::Mul:
          return true;
        case BinaryOp::Div:
          return !is_callback() || k == 0 || op.law == kDivSafeGrouping;
        default:
          return false;
      }
    case OpKind::Ternary:
      return op.sub == (uint16_t)TernaryOp::Fma;
    case OpKind::Select:
      return k == 1 || k == 2;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::DotRun:
    case OpKind::CallKernel:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      return false;
  }
  return false;
}

void ReverseAd::assign_cells() {
  Function& fn = m_.functions[fn_idx_];
  class_id_.assign(m_.types.size(), kNone);
  fn.val_to_adj_cell.assign(m_.types.size(), kNone);
  fn.adj_cell_offset.clear();
  auto lca = [&](RegionId a, RegionId b) {
    while (a != b) {
      if (info_.region_depth[a.v] > info_.region_depth[b.v])
        a = info_.region_parent[a.v];
      else if (info_.region_depth[b.v] > info_.region_depth[a.v])
        b = info_.region_parent[b.v];
      else {
        a = info_.region_parent[a.v];
        b = info_.region_parent[b.v];
      }
    }
    return a;
  };
  // Compute each cell class's LCA owning region across all its values.
  std::vector<uint32_t> roots;
  std::map<uint32_t, RegionId> class_owner;  // root -> owning region
  for (size_t v = 0; v < m_.types.size(); ++v) {
    if (!info_.defined[v] || !active(m_, ValueId{(uint32_t)v}) || va_[v])
      continue;
    const uint32_t root = cell_class(ValueId{(uint32_t)v});
    const RegionId r = info_.def_region[v];
    auto it = class_owner.find(root);
    if (it == class_owner.end()) {
      roots.push_back(root);
      class_owner[root] = r;
    } else {
      it->second = lca(it->second, r);
    }
  }
  // Place top-level cells (owned by fn.body) first in [0, fn.n_adj_entry) so
  // run_backward zeroes them in one contiguous pass; region-owned cells sit
  // after and are zeroed lazily by AdjZero when their owning region runs.
  int64_t offset = 0;
  auto assign_root = [&](uint32_t root) {
    class_id_[root] = (uint32_t)fn.adj_cell_offset.size();
    fn.adj_cell_offset.push_back(offset);
    offset += m_.types[root].size();
  };
  for (uint32_t root : roots)
    if (class_owner[root] == fn.body) assign_root(root);
  fn.n_adj_entry = offset;
  for (uint32_t root : roots)
    if (class_owner[root] != fn.body) assign_root(root);
  for (size_t v = 0; v < m_.types.size(); ++v) {
    if (!info_.defined[v] || !active(m_, ValueId{(uint32_t)v}) || va_[v])
      continue;
    fn.val_to_adj_cell[v] = class_id_[cell_class(ValueId{(uint32_t)v})];
  }
  fn.n_adj_cells = (uint32_t)fn.adj_cell_offset.size();
  fn.n_adj = offset;
  fn.comp_cell.clear();
  members_.assign(fn.n_adj_cells, {});
  for (size_t v = 0; v < fn.val_to_adj_cell.size(); ++v)
    if (fn.val_to_adj_cell[v] != kNone)
      members_[fn.val_to_adj_cell[v]].push_back((uint32_t)v);
  owned_.assign(m_.regions.size(), {});
  for (const auto& co : class_owner)
    owned_[co.second.v].push_back(ValueId{co.first});
}

bool ReverseAd::pullback(const Op& op) const {
  auto act_in = [&](int k) { return active(m_, m_.in(op, k)); };
  const bool out_act = op.n_out > 0 && active(m_, m_.out(op));
  switch (op.kind) {
    case OpKind::Unary:
      return out_act && act_in(0) && unary_has_pullback((UnaryOp)op.sub);
    case OpKind::Binary:
      return out_act && (act_in(0) || act_in(1));
    case OpKind::Ternary:
      return out_act && (act_in(0) || act_in(1) || act_in(2));
    case OpKind::Select:
      return out_act && (act_in(1) || act_in(2));
    case OpKind::Cast:
      return out_act && act_in(0);
    case OpKind::Copy:
      return out_act && act_in(0) && !same_cell(m_.in(op, 0), m_.out(op));
    case OpKind::Extract:
    case OpKind::Gather:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Reduce:
      return out_act && act_in(0);
    case OpKind::Insert:
    case OpKind::ScatterAdd:
    case OpKind::Concat:
      return out_act;
    case OpKind::CallKernel: {
      if (op.sub != (uint16_t)KernelCall::Forward) return false;
      const KernelSite& s = m_.sites[op.aux];
      bool any_out = false, any_in = false;
      for (int k = 0; k < op.n_out; ++k) any_out |= active(m_, m_.out(op, k));
      for (int k = 0; k < op.n_in; ++k) any_in |= act_in(k);
      return s.backward != nullptr && any_out && any_in;
    }
    case OpKind::TargetAdd:
      return act_in(0);
    case OpKind::DotRun:
      return out_act && (act_in(0) || act_in(2));
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Rng:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      return false;
  }
  return false;
}

bool ReverseAd::is_scalar_one(ValueId v) const {
  if (!v.valid() || v.v >= info_.def_op.size()) return false;
  const OpId def = info_.def_op[v.v];
  if (!def.valid()) return false;
  const Op op = m_.op(def);
  if (op.kind != OpKind::Const) return false;
  const Type& t = m_.type(v);
  return t.elem == Elem::F64 && t.size() == 1 && m_.pool[op.aux] == 1.0;
}

bool ReverseAd::is_param_scalar(ValueId v) const {
  if (!v.valid() || m_.type(v).size() != 1 || m_.type(v).elem != Elem::F64)
    return false;
  const Function& fn = m_.functions[fn_idx_];
  for (ValueId p : fn.params)
    if (p == v) return true;
  if (v.v >= info_.def_op.size()) return false;
  const OpId d = info_.def_op[v.v];
  if (!d.valid()) return false;
  const Op op = m_.op(d);
  if (op.kind != OpKind::Extract || op.n_in != 2) return false;
  const ValueId src = m_.in(op, 0), idx = m_.in(op, 1);
  bool from_param = false;
  for (ValueId p : fn.params)
    if (p == src) from_param = true;
  if (!from_param) return false;
  const OpId id = idx.v < info_.def_op.size() ? info_.def_op[idx.v] : OpId{};
  return id.valid() && m_.op(id).kind == OpKind::Const;
}

void ReverseAd::plan_reciprocals() {
  op_recip_.assign(m_.num_ops(), ValueId{});
  if (is_callback()) return;
  const Function& fn = m_.functions[fn_idx_];
  std::unordered_map<uint32_t, ValueId> empty;
  plan_reciprocals_region(fn.body, empty);
}

void ReverseAd::plan_reciprocals_region(
    RegionId r, const std::unordered_map<uint32_t, ValueId>& ancestor_inv) {
  auto recip_of = [&](OpId oi) -> std::pair<ValueId, ValueId> {
    const Op op = m_.op(oi);
    if (op.n_out != 1) return {ValueId{}, ValueId{}};
    const ValueId y = m_.out(op);
    if (overwriter_[y.v].valid()) return {ValueId{}, ValueId{}};
    if (m_.type(y).elem != Elem::F64) return {ValueId{}, ValueId{}};
    if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Inv) {
      const ValueId x = m_.in(op, 0);
      if (m_.type(x).elem == Elem::F64) return {x, y};
    } else if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Div &&
               is_scalar_one(m_.in(op, 0))) {
      const ValueId x = m_.in(op, 1);
      if (m_.type(x).elem == Elem::F64) return {x, y};
    }
    return {ValueId{}, ValueId{}};
  };

  // A reciprocal defined in an ancestor before the enclosing control op, or
  // anywhere in this region (Fwd runs the full region and saves needed values
  // at region exit before Bwd runs in reverse), is available throughout this
  // region's reverse sweep. Prefer ancestor entries to avoid extra tape saves.
  std::unordered_map<uint32_t, ValueId> region_inv = ancestor_inv;
  const std::vector<OpId>& ops = m_.region(r).ops;
  for (OpId oi : ops) {
    auto [x, y] = recip_of(oi);
    if (x.valid()) region_inv.emplace(x.v, y);
  }

  auto compatible = [&](ValueId rv, ValueId denom) {
    const int64_t sr = m_.type(rv).size(), sd = m_.type(denom).size();
    return sr == sd || sr == 1;
  };

  std::unordered_map<uint32_t, ValueId> before_ctrl = ancestor_inv;
  for (OpId oi : ops) {
    const Op op = m_.op(oi);
    auto [rx, ry] = recip_of(oi);
    if (rx.valid()) before_ctrl.emplace(rx.v, ry);
    if (pb_[oi.v]) {
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Inv) {
        op_recip_[oi.v] = m_.out(op);
      } else if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log) {
        const ValueId x = m_.in(op, 0);
        auto it = region_inv.find(x.v);
        if (it != region_inv.end() && compatible(it->second, x))
          op_recip_[oi.v] = it->second;
      } else if (op.kind == OpKind::Binary &&
                 (BinaryOp)op.sub == BinaryOp::Div) {
        const ValueId b = m_.in(op, 1);
        auto it = region_inv.find(b.v);
        if (it != region_inv.end() && compatible(it->second, b))
          op_recip_[oi.v] = it->second;
      }
    }
    if (is_control(op.kind)) {
      for (int k = 0; k < op.n_regions; ++k)
        plan_reciprocals_region(op.region_id(k), before_ctrl);
    }
  }
}

void ReverseAd::mark_reads(OpId oi) {
  const Op op = m_.op(oi);
  auto need = [&](ValueId v) { needed_[v.v] = 1; };
  if (!is_callback()) {
    const ValueId r = op_recip_[oi.v];
    if (op.kind == OpKind::Unary) {
      if (r.valid()) {
        need(r);
        return;
      }
    } else if (op.kind == OpKind::Binary && (BinaryOp)op.sub == BinaryOp::Div) {
      need(r.valid() ? r : m_.in(op, 1));
      if (active(m_, m_.in(op, 1))) need(m_.out(op));
      return;
    }
  }
  switch (op.kind) {
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Reduce:
      for (int k = 0; k < op.n_in; ++k)
        if (reads(op, k == 0 ? kReadsA : kReadsB)) need(m_.in(op, k));
      if (reads(op, kReadsY)) need(m_.out(op));
      break;
    case OpKind::Select:
      need(m_.in(op, 0));
      break;
    case OpKind::Extract:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
      for (int k = 1; k < op.n_in; ++k)
        if (op.kind != OpKind::ScatterAdd || k == 1) need(m_.in(op, k));
      break;
    case OpKind::Insert:
      for (int k = 1; k + 1 < op.n_in; ++k) need(m_.in(op, k));
      break;
    case OpKind::DotRun:
      // The starts, and each side whose other side takes an adjoint.
      need(m_.in(op, 1));
      need(m_.in(op, 3));
      if (active(m_, m_.in(op, 2))) need(m_.in(op, 0));
      if (active(m_, m_.in(op, 0))) need(m_.in(op, 2));
      break;
    case OpKind::CallKernel: {
      const KernelSite& s = m_.sites[op.aux];
      const BackwardPrimalReads r = kernel_primal_reads(m_, op, s);
      for (int k = 0; k < op.n_in; ++k)
        if (r.input_mask & (1u << k)) need(m_.in(op, k));
      for (int k = 0; k < op.n_out; ++k)
        if (r.output_mask & (1u << k)) need(m_.out(op, k));
      break;
    }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      break;
  }
}

// Whether the Bwd may recompute op `oi` from its operands instead of saving
// its result: a read of an immutable table (an Arg or Const outside every
// loop) or exact integer index arithmetic. Neither can fail in the Bwd,
// since the Fwd computed the same op from the same operands.
bool ReverseAd::remat_op(OpId oi) const {
  const Op op = m_.op(oi);
  if (op.n_out != 1 || op.n_regions != 0) return false;
  switch (op.kind) {
    case OpKind::Extract:
    case OpKind::Gather: {
      const ValueId x = m_.in(op, 0);
      const OpId d = info_.def_op[x.v];
      if (!d.valid() || tape_repeated_[info_.def_region[x.v].v]) return false;
      const OpKind k = m_.op(d).kind;
      return k == OpKind::Arg || k == OpKind::Const;
    }
    case OpKind::Binary:
      switch ((BinaryOp)op.sub) {
        case BinaryOp::IAdd:
        case BinaryOp::ISub:
        case BinaryOp::IMul:
          return true;
        default:
          return false;
      }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::CheckIndex:
      return true;
    case OpKind::CallKernel:
      return op.sub == (uint16_t)KernelCall::Forward &&
             m_.sites[op.aux].rematerializable &&
             m_.sites[op.aux].backward == nullptr;
    case OpKind::Unary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Insert:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::DotRun:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::Count_:
      return false;
  }
  return false;
}

// Marks needed values with a rematerializable definition inside a loop, and
// marks their operands needed in turn. Returns whether anything changed.
bool ReverseAd::plan_remat() {
  bool any = false, changed = true;
  while (changed) {
    changed = false;
    for (OpId oi : info_.ops) {
      const Op op = m_.op(oi);
      if (op.n_out != 1) continue;
      const ValueId y = m_.out(op);
      if (!needed_[y.v] || remat_[y.v] ||
          !tape_repeated_[info_.op_region[oi.v].v] || !remat_op(oi))
        continue;
      remat_[y.v] = 1;
      for (int k = 0; k < op.n_in; ++k) needed_[m_.in(op, k).v] = 1;
      changed = any = true;
    }
  }
  return any;
}

// Whether control op `oi` takes part in the reverse sweep for a reason that
// plan_saves cannot change: a pullback inside it, or an active result or
// region argument. plan_rev may add an op only through an overwritten
// container that it saves.
bool ReverseAd::has_reverse(OpId oi) const {
  const Op op = m_.op(oi);
  if (pb_[oi.v]) return true;
  if (!is_control(op.kind)) return false;
  for (int k = 0; k < op.n_out; ++k)
    if (active(m_, m_.out(op, k))) return true;
  for (int r = 0; r < op.n_regions; ++r) {
    for (ValueId a : m_.region(op, r).args)
      if (active(m_, a)) return true;
    for (OpId inner : m_.region(op, r).ops)
      if (has_reverse(inner)) return true;
  }
  return false;
}

// Identifies independent forward For loops (n_out == 0, 1 induction arg, no
// stateful or throwing-backward kernels, outer active reads safely isolated)
// that can execute Fwd and Bwd together inside one loop in
// FunctionRole::FwdBwd.
void ReverseAd::plan_fused_loops() {
  const size_t nv = m_.types.size(), nr = m_.regions.size(), no = m_.num_ops();
  fused_for_.assign(no, 0);
  fused_body_.assign(nr, 0);
  tape_repeated_ = info_.region_repeated;
  fused_outer_.assign(nv, 0);
  const Function& fn = m_.functions[fn_idx_];
  if (!opt_.joint || opt_.multi_sweep || fn.role != FunctionRole::LogProb)
    return;

  std::vector<uint32_t> enter_ord(no, 0), exit_ord(no, 0);
  std::vector<uint32_t> val_ord(nv, 0);
  uint32_t tick = 1;
  std::function<void(RegionId)> number = [&](RegionId r) {
    for (ValueId a : m_.region(r).args) val_ord[a.v] = tick;
    for (OpId oi : m_.region(r).ops) {
      enter_ord[oi.v] = tick++;
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_regions; ++k) number(op.region_id(k));
      const uint32_t def_t = op.n_regions > 0 ? tick++ : enter_ord[oi.v];
      for (int k = 0; k < op.n_out; ++k) val_ord[m_.out(op, k).v] = def_t;
      exit_ord[oi.v] = tick;
    }
  };
  number(fn.body);

  auto lca = [&](RegionId a, RegionId b) {
    while (a != b) {
      if (info_.region_depth[a.v] > info_.region_depth[b.v])
        a = info_.region_parent[a.v];
      else if (info_.region_depth[b.v] > info_.region_depth[a.v])
        b = info_.region_parent[b.v];
      else {
        a = info_.region_parent[a.v];
        b = info_.region_parent[b.v];
      }
    }
    return a;
  };
  std::vector<RegionId> class_owner(nv);
  std::vector<uint32_t> class_max_ord(nv, 0);
  for (size_t v = 0; v < nv; ++v) {
    if (!info_.defined[v] || !active(m_, ValueId{(uint32_t)v}) || va_[v])
      continue;
    const uint32_t root = cell_class(ValueId{(uint32_t)v});
    if (!class_owner[root].valid())
      class_owner[root] = info_.def_region[v];
    else
      class_owner[root] = lca(class_owner[root], info_.def_region[v]);
    class_max_ord[root] = std::max(class_max_ord[root], val_ord[v]);
  }

  std::function<void(RegionId, bool)> plan_region = [&](RegionId r,
                                                        bool in_non_fused) {
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      if (!in_non_fused && op.kind == OpKind::For && !(op.law & kForReverse) &&
          op.n_out == 0 && op.n_regions == 1 &&
          m_.region(op, 0).args.size() == 1 && has_reverse(oi)) {
        const RegionId body = op.region_id(0);
        bool ok = true;
        std::vector<ValueId> outer_reads;
        std::function<void(RegionId)> check_body = [&](RegionId br) {
          for (OpId boi : m_.region(br).ops) {
            if (!ok) return;
            const Op bop = m_.op(boi);
            if (bop.kind == OpKind::Rng) {
              ok = false;
              return;
            }
            if (bop.kind == OpKind::CallKernel) {
              const KernelSite& s = m_.sites[bop.aux];
              if (s.stateful || s.make_state) {
                ok = false;
                return;
              }
              if (pb_[boi.v] && !is_density_pullback(m_, bop) && s.may_throw) {
                ok = false;
                return;
              }
            }
            for (int k = 0; k < bop.n_in; ++k) {
              const ValueId v = m_.in(bop, k);
              if (!active(m_, v) || inside(info_.def_region[v.v], body))
                continue;
              if (va_[v.v]) {
                ok = false;
                return;
              }
              const uint32_t root = cell_class(v);
              const RegionId owner = class_owner[root];
              if (!owner.valid() ||
                  (owner != fn.body && !fused_body_[owner.v]) ||
                  class_max_ord[root] >= enter_ord[oi.v]) {
                ok = false;
                return;
              }
              outer_reads.push_back(v);
            }
            for (int k = 0; k < bop.n_regions; ++k)
              check_body(bop.region_id(k));
          }
        };
        check_body(body);
        if (ok) {
          fused_for_[oi.v] = 1;
          fused_body_[body.v] = 1;
          for (ValueId v : outer_reads) fused_outer_[v.v] = 1;
          plan_region(body, false);
          continue;
        }
      }
      const bool next_non_fused = in_non_fused || is_loop(op.kind);
      for (int k = 0; k < op.n_regions; ++k)
        plan_region(op.region_id(k), next_non_fused);
    }
  };
  plan_region(fn.body, false);

  tape_repeated_.assign(nr, 0);
  std::function<void(RegionId, bool)> mark_rep = [&](RegionId r, bool rep) {
    tape_repeated_[r.v] = rep ? 1 : 0;
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      const bool child_rep = rep || (is_loop(op.kind) && !fused_for_[oi.v]);
      for (int k = 0; k < op.n_regions; ++k)
        mark_rep(op.region_id(k), child_rep);
    }
  };
  mark_rep(fn.body, false);
}

// Which values each looping region saves, and which in-place Inserts save
// the elements they overwrite.
void ReverseAd::plan_saves() {
  for (OpId oi : info_.ops)
    if (pb_[oi.v]) mark_reads(oi);
  // A branch inside a loop whose condition is a rematerializable read
  // recomputes it in the Bwd rather than pushing a bit. Only a branch with
  // a reverse sweep needs its condition: the Fwd pushes every needed value
  // of a loop body, and the Bwd pops them only in a reversed loop. A branch
  // that plan_rev adds later keeps its pushed bit.
  for (OpId oi : info_.ops) {
    const Op op = m_.op(oi);
    if (op.kind != OpKind::If || !tape_repeated_[info_.op_region[oi.v].v] ||
        !has_reverse(oi))
      continue;
    const ValueId c = m_.in(op, 0);
    const OpId d = info_.def_op[c.v];
    if (!d.valid()) continue;
    if (!tape_repeated_[info_.def_region[c.v].v]) {
      if_remat_[oi.v] = 1;  // defined once, outside every tape-repeated loop
    } else if (remat_op(d)) {
      if_remat_[oi.v] = 1;
      needed_[c.v] = 1;
    }
  }
  // An overwritten container that some pullback reads is rebuilt in reverse
  // from its successor, which must then be available too.
  bool changed = true;
  while (changed) {
    changed = plan_remat();
    for (OpId oi : info_.ops) {
      if (!in_place_[oi.v] || save_old_[oi.v]) continue;
      const Op op = m_.op(oi);
      if (!needed_[m_.in(op, 0).v]) continue;
      save_old_[oi.v] = 1;
      for (int k = 1; k + 1 < op.n_in; ++k) needed_[m_.in(op, k).v] = 1;
      needed_[m_.out(op).v] = 1;
      changed = true;
    }
  }
  saves_.assign(m_.regions.size(), {});
  for (RegionId r : info_.regions) {
    if (!tape_repeated_[r.v]) continue;
    std::set<uint32_t> seen;
    auto add = [&](ValueId v) {
      if (!needed_[v.v] || remat_[v.v]) return;
      const ValueId f = final_version(v);
      if (seen.insert(f.v).second) saves_[r.v].push_back(f);
    };
    for (ValueId a : m_.region(r).args) add(a);
    for (OpId oi : m_.region(r).ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_out; ++k) add(m_.out(op, k));
    }
  }
}

// Post-order: whether the op takes part in the reverse sweep, and the tape
// pushes of loops and branches.
bool ReverseAd::plan_rev(OpId oi) {
  const Op op = m_.op(oi);
  bool rev = pb_[oi.v] || save_old_[oi.v];
  if (is_control(op.kind)) {
    for (int r = 0; r < op.n_regions; ++r)
      for (OpId inner : m_.region(op, r).ops) rev |= plan_rev(inner);
    for (int k = 0; k < op.n_out; ++k) rev |= active(m_, m_.out(op, k));
    for (int r = 0; r < op.n_regions; ++r)
      for (ValueId a : m_.region(op, r).args) rev |= active(m_, a);
    const bool repeated = tape_repeated_[info_.op_region[oi.v].v] != 0;
    if (rev) {
      if (op.kind == OpKind::While) {
        push_flag_[oi.v] = 1;
      } else if (op.kind == OpKind::If) {
        push_flag_[oi.v] = repeated && !if_remat_[oi.v] ? 1 : 0;
      } else if (repeated && !fused_for_[oi.v]) {
        auto varies = [&](ValueId v) {
          const RegionId d = info_.def_region[v.v];
          return d.valid() && tape_repeated_[d.v];
        };
        push_flag_[oi.v] = varies(m_.in(op, 0)) || varies(m_.in(op, 1)) ? 1 : 0;
      }
    }
  }
  if (op.kind == OpKind::CallKernel && pb_[oi.v] &&
      m_.sites[op.aux].scratch_len > 0)
    scratch_push_[oi.v] = 1;
  // One KernelState per site and runner: a second trip would overwrite the
  // state that the reverse of the first trip needs (plan section 2.4).
  if (op.kind == OpKind::CallKernel && pb_[oi.v] && m_.sites[op.aux].stateful &&
      info_.region_repeated[info_.op_region[oi.v].v])
    throw std::logic_error(
        "StanLIR: a stateful kernel inside a loop has no reverse sweep");
  rev_[oi.v] = rev ? 1 : 0;
  return rev;
}

// Whether a fused For loop body can run in blocks via exec_block_for (scalar
// values only, no nested loops, no tape/scratch ops, no non-forward kernels).
bool block_safe_fused_body(const Module& m, RegionId r) {
  std::vector<RegionId> stack{r};
  while (!stack.empty()) {
    const RegionId cur = stack.back();
    stack.pop_back();
    for (OpId oi : m.region(cur).ops) {
      const Op op = m.op(oi);
      if (is_loop(op.kind) || op.kind == OpKind::Print ||
          op.kind == OpKind::Rng || op.kind == OpKind::FatalError)
        return false;
      if (op.kind == OpKind::TapePushF64 || op.kind == OpKind::TapePopF64 ||
          op.kind == OpKind::TapeReadF64 || op.kind == OpKind::TapePushBit ||
          op.kind == OpKind::TapePopBit || op.kind == OpKind::TapeReadBit ||
          op.kind == OpKind::TapePushTrip || op.kind == OpKind::TapePopTrip ||
          op.kind == OpKind::TapeReadTrip)
        return false;
      if (op.kind == OpKind::If && (op.law & kIfPushBit)) return false;
      if (op.kind == OpKind::Insert && (op.law & kInsertSaveOld)) return false;
      if (op.kind == OpKind::CallKernel &&
          (op.sub != (uint16_t)KernelCall::Forward || m.sites[op.aux].stateful))
        return false;
      for (int k = 0; k < op.n_out; ++k)
        if (m.type(m.out(op, k)).size() != 1) return false;
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
  return true;
}

void ReverseAd::emit_fused_for(OpId oi, RegionId dst) {
  const Op op = m_.op(oi);
  const RegionId src_body = op.region_id(0);
  const ValueId lo = m_.in(op, 0), hi = m_.in(op, 1);
  const uint8_t orig_law = op.law;
  const int64_t trips = static_trips(m_, info_.def_op, op);

  // Check if src_body contains a nested fused For loop; if so, zero cells
  // owned by src_body at trip entry so the nested fused loop sees clean cells.
  bool has_nested_fused = false;
  std::function<void(RegionId)> find_nested = [&](RegionId r) {
    for (OpId sub : m_.region(r).ops) {
      if (has_nested_fused) return;
      if (fused_for_[sub.v]) {
        has_nested_fused = true;
        return;
      }
      const Op sop = m_.op(sub);
      for (int k = 0; k < sop.n_regions; ++k) find_nested(sop.region_id(k));
    }
  };
  find_nested(src_body);

  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  m_.region(rr).args = m_.region(src_body).args;

  loops_.push_back({src_body, trips, {}, {}});
  if (has_nested_fused) {
    b_.set_region(rr);
    for (ValueId v : owned_[src_body.v])
      b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
  }
  clone_into(src_body, rr, /*emit_yield=*/false);
  b_.set_region(rr);
  gen_region(src_body, {}, {}, /*skip_owned_zero=*/has_nested_fused);
  b_.emit(OpKind::Yield, 0, {}, {});
  const OpenLoop folds = loops_.back();
  loops_.pop_back();

  b_.set_region(dst);
  for (uint32_t c : folds.zero)
    b_.emit(OpKind::AdjZero, 0, {comp_value_[c]}, {}, 0, 0, kEffect);
  const uint8_t law =
      (orig_law & kForBlock) && block_safe_fused_body(m_, rr) ? kForBlock : 0;
  b_.emit(OpKind::For, 0, {lo, hi}, {}, 0, law, 0, 1, rr);
  for (uint32_t c : folds.flush) {
    const ValueId cell_v{members_[c].front()}, comp = comp_value_[c];
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
            {cell_v, adj_read(comp)}, {}, 0, 0, kEffect);
    b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  }
}

void ReverseAd::clone_into(RegionId src, RegionId dst, bool emit_yield) {
  m_.region(dst).args = m_.region(src).args;
  const std::vector<OpId> ops = m_.region(src).ops;
  const bool repeated = tape_repeated_[src.v] != 0;
  auto push_saves = [&] {
    if (repeated && !saves_[src.v].empty()) {
      b_.set_region(dst);
      b_.emit(OpKind::TapePushF64, 0, saves_[src.v], {}, 0, 0, kEffect);
    }
  };
  bool yielded = false;
  auto clone_op_for_joint = [&](Op& op) -> OpId {
    if (op.n_in > 0) {
      const uint32_t new_in = (uint32_t)m_.operands.size();
      for (int k = 0; k < op.n_in; ++k)
        m_.operands.push_back(m_.operands[op.first_in + (uint32_t)k]);
      op.first_in = new_in;
    }
    return m_.add_op(op);
  };
  for (OpId oi : ops) {
    Op op = m_.op(oi);
    if (op.kind == OpKind::Yield) {
      push_saves();
      yielded = true;
      if (emit_yield)
        m_.region(dst).ops.push_back(
            (opt_.joint && op.n_in > 0) ? clone_op_for_joint(op) : oi);
      continue;
    }
    if (op.kind == OpKind::For && fused_for_[oi.v]) {
      emit_fused_for(oi, dst);
      continue;
    }
    bool changed = false;
    if (is_control(op.kind)) {
      const uint32_t first = (uint32_t)m_.regions.size();
      for (int r = 0; r < op.n_regions; ++r) m_.regions.emplace_back();
      for (int r = 0; r < op.n_regions; ++r)
        clone_into(op.region_id(r), RegionId{first + (uint32_t)r});
      op.first_region = first;
      if (push_flag_[oi.v])
        op.law |= op.kind == OpKind::If ? kIfPushBit : kLoopPushTrip;
      changed = true;
    } else if (op.kind == OpKind::Insert && save_old_[oi.v]) {
      op.law |= kInsertSaveOld;
      changed = true;
    } else if (op.kind == OpKind::CallKernel && scratch_push_[oi.v]) {
      op.sub = (uint16_t)KernelCall::ForwardSaveScratch;
      op.flags |= kEffect;
      changed = true;
    }
    if (opt_.joint && (changed || op.n_in > 0)) {
      m_.region(dst).ops.push_back(clone_op_for_joint(op));
    } else if (changed) {
      const OpId added = m_.add_op(op);
      m_.region(dst).ops.push_back(added);
    } else {
      m_.region(dst).ops.push_back(oi);
    }
  }
  if (!yielded) push_saves();
}

ValueId ReverseAd::get_bwd_recip(OpId oi, ValueId denom, ValueId y,
                                 ValueMap& map) {
  if (op_recip_[oi.v].valid()) return pv(map, op_recip_[oi.v]);
  auto it = bwd_recip_.find(denom.v);
  if (it != bwd_recip_.end()) return it->second;
  auto cnt = region_div_count_.find(denom.v);
  const bool want_recip =
      (cnt != region_div_count_.end() && cnt->second >= 2) ||
      (m_.type(denom).size() == 1 && m_.type(y).size() > 1) ||
      (!info_.region_repeated[cur_bwd_region_.v] && is_param_scalar(denom));
  if (!want_recip) return ValueId{};
  const ValueId r = b_.unary(UnaryOp::Inv, pv(map, denom));
  bwd_recip_[denom.v] = r;
  return r;
}

void ReverseAd::add_recip_coeff(ValueId x, ValueId r, ValueId coeff) {
  auto it = pending_recip_.find(x.v);
  if (it != pending_recip_.end()) {
    if (it->second.r == r) {
      it->second.coeff = b_.binary(BinaryOp::Add, it->second.coeff, coeff);
      return;
    }
    flush_recip(x);
  }
  pending_recip_[x.v] = {r, coeff};
}

void ReverseAd::flush_recip(ValueId x) {
  auto it = pending_recip_.find(x.v);
  if (it == pending_recip_.end()) return;
  const PendingRecip pr = it->second;
  pending_recip_.erase(it);
  const ValueId c = b_.binary(BinaryOp::Mul, pr.coeff, pr.r);
  if (va(x))
    contribute(x, c);
  else
    accum(AdjMode::Whole, {x, c});
}

void ReverseAd::flush_recip_cell(ValueId v) {
  if (pending_recip_.empty()) return;
  std::vector<uint32_t> hits;
  for (const auto& kv : pending_recip_) {
    const ValueId k{kv.first};
    if (k == v || same_cell(k, v)) hits.push_back(kv.first);
  }
  std::sort(hits.begin(), hits.end());
  for (uint32_t k : hits) flush_recip(ValueId{k});
}

void ReverseAd::flush_all_recips() {
  if (pending_recip_.empty()) return;
  std::vector<uint32_t> keys;
  keys.reserve(pending_recip_.size());
  for (const auto& kv : pending_recip_) keys.push_back(kv.first);
  std::sort(keys.begin(), keys.end());
  for (uint32_t k : keys) flush_recip(ValueId{k});
}

void ReverseAd::gen_region(RegionId r, const std::vector<Transfer>& transfers,
                           ValueMap map, bool skip_owned_zero) {
  const bool repeated = tape_repeated_[r.v] != 0;
  // Save and restore per-region Bwd reciprocal CSE state across nested
  // regions so reciprocals emitted in an inner branch/loop never escape,
  // while reciprocals already emitted in an enclosing region can be reused.
  struct RecipScope {
    ReverseAd& ad;
    std::unordered_map<uint32_t, uint32_t> prev_counts;
    std::unordered_map<uint32_t, ValueId> prev_recip;
    RegionId prev_region;
    RecipScope(ReverseAd& a, RegionId cur)
        : ad(a),
          prev_counts(std::move(a.region_div_count_)),
          prev_recip(a.bwd_recip_),
          prev_region(a.cur_bwd_region_) {
      a.region_div_count_.clear();
      a.cur_bwd_region_ = cur;
    }
    ~RecipScope() {
      ad.region_div_count_ = std::move(prev_counts);
      ad.bwd_recip_ = std::move(prev_recip);
      ad.cur_bwd_region_ = prev_region;
    }
  } recip_scope(*this, r);
  if (!is_callback()) {
    for (OpId oi : m_.region(r).ops) {
      if (!pb_[oi.v] || op_recip_[oi.v].valid()) continue;
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::Log) {
        const ValueId d = m_.in(op, 0);
        if (!bwd_recip_.count(d.v)) ++region_div_count_[d.v];
      } else if (op.kind == OpKind::Binary &&
                 (BinaryOp)op.sub == BinaryOp::Div) {
        const ValueId d = m_.in(op, 1);
        if (!bwd_recip_.count(d.v)) ++region_div_count_[d.v];
      }
    }
  }
  // A region's reverse may be emitted twice (a While's before region): its
  // values' adjoints start over each time.
  for (OpId oi : m_.region(r).ops) {
    const Op op = m_.op(oi);
    for (int k = 0; k < op.n_out; ++k) adjv_.erase(m_.out(op, k).v);
  }
  if (repeated && !saves_[r.v].empty()) {
    std::vector<ValueId> outs;
    for (ValueId v : saves_[r.v]) outs.push_back(fresh(v));
    b_.emit(pop_kind(OpKind::TapePopF64, OpKind::TapeReadF64), 0, {}, outs, 0,
            0, kEffect);
    for (size_t k = 0; k < outs.size(); ++k) map[saves_[r.v][k].v] = outs[k];
  }
  // Recompute rematerialized values in program order; their operands are
  // saved, rematerialized earlier, or defined outside every loop.
  for (OpId oi : std::vector<OpId>(m_.region(r).ops)) {
    const Op op = m_.op(oi);
    if (op.n_out != 1 || !remat_[m_.out(op).v]) continue;
    if (op.kind == OpKind::CheckIndex) {
      map[m_.out(op).v] = pv(map, m_.in(op, 0));
      continue;
    }
    std::vector<ValueId> ins;
    for (int k = 0; k < op.n_in; ++k) ins.push_back(pv(map, m_.in(op, k)));
    const ValueId y = fresh(m_.out(op));
    b_.emit(op.kind, op.sub, ins, {y}, op.aux, op.law, op.flags);
    map[m_.out(op).v] = y;
  }
  std::set<uint32_t> carried;
  std::vector<std::pair<ValueId, ValueId>> pending;
  for (const Transfer& t : transfers) {
    if (!active(m_, t.src) || !active(m_, t.dst)) continue;
    if (va(t.dst)) {
      contribute(t.dst, adj_read(t.src));
      continue;
    }
    if (cell_class(t.src) == cell_class(t.dst)) {
      carried.insert(cell_class(t.src));
      continue;
    }
    pending.push_back({t.dst, adj_read(t.src)});
  }
  // A source whose adjoint goes elsewhere, or nowhere (an inactive
  // destination), ends its version here.
  for (const Transfer& t : transfers)
    if (active(m_, t.src) &&
        (!active(m_, t.dst) || cell_class(t.src) != cell_class(t.dst)))
      release(t.src);
  if (!skip_owned_zero && r != m_.functions[fn_idx_].body)
    for (ValueId v : owned_[r.v])
      if (!carried.count(cell_class(v)))
        b_.emit(OpKind::AdjZero, 0, {v}, {}, 0, 0, kEffect);
  for (const auto& p : pending) accum(AdjMode::Whole, {p.first, p.second});
  // A copy: emitting the reverse grows m_.regions.
  const std::vector<OpId> ops = m_.region(r).ops;
  for (size_t k = ops.size(); k-- > 0;) {
    if (rev_[ops[k].v]) gen_op(ops[k], map);
    release_defs(ops[k]);
  }
  flush_all_recips();
}

void ReverseAd::gen_op(OpId oi, ValueMap& map) {
  const Op op = m_.op(oi);
  auto in = [&](int k) { return m_.in(op, k); };
  auto act = [&](ValueId v) { return active(m_, v); };
  auto P = [&](ValueId v) { return pv(map, v); };
  switch (op.kind) {
    case OpKind::For:
      if (fused_for_[oi.v]) return;
      flush_all_recips();
      gen_for(oi, map);
      return;
    case OpKind::While:
      flush_all_recips();
      gen_while(oi, map);
      return;
    case OpKind::If:
      flush_all_recips();
      gen_if(oi, map);
      return;
    case OpKind::CallKernel:
      flush_all_recips();
      gen_kernel(op, map);
      return;
    case OpKind::TargetAdd:
      accum(AdjMode::Lp, {in(0)});
      return;
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Unary:
    case OpKind::Binary:
    case OpKind::Ternary:
    case OpKind::Cmp:
    case OpKind::Select:
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Extract:
    case OpKind::Insert:
    case OpKind::Gather:
    case OpKind::ScatterAdd:
    case OpKind::Broadcast:
    case OpKind::Reshape:
    case OpKind::Concat:
    case OpKind::Reduce:
    case OpKind::DotRun:
    case OpKind::Rng:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      break;
  }
  const ValueId y = m_.out(op);
  if (op.kind == OpKind::Insert) {
    const ValueId x = in(0), v = in(op.n_in - 1);
    const bool is_run = (op.law & kInsertRun) != 0;
    std::vector<ValueId> idx;
    for (int k = 1; k + 1 < op.n_in; ++k) idx.push_back(P(in(k)));
    if (pb_[oi.v]) {
      const bool shared = same_cell(x, y);
      if (act(v)) {
        std::vector<ValueId> ins{v, y};
        ins.insert(ins.end(), idx.begin(), idx.end());
        accum(AdjMode::InsertPull, ins, 0, is_run ? kInsertRun : 0);
      } else if (shared || act(x)) {
        std::vector<ValueId> ins{y};
        ins.insert(ins.end(), idx.begin(), idx.end());
        b_.emit(OpKind::AdjZero, 0, ins, {},
                is_run ? (uint32_t)m_.type(v).size() : 0,
                is_run ? kInsertRun : 0, kEffect);
      }
      if (act(x) && !shared) accum(AdjMode::Whole, {x, adj_read(y)});
    }
    if (save_old_[oi.v]) {
      const bool multi =
          !is_run && idx.size() == 1 && m_.type(idx[0]).rank >= 1;
      const Type old_t = is_run  ? Type::vec((int32_t)m_.type(v).size())
                         : multi ? Type::vec((int32_t)m_.type(idx[0]).size())
                                 : Type::scalar();
      const ValueId old = b_.new_value(old_t);
      b_.emit(pop_kind(OpKind::TapePopF64, OpKind::TapeReadF64), 0, {}, {old},
              0, 0, kEffect);
      std::vector<ValueId> ins{P(y)};
      ins.insert(ins.end(), idx.begin(), idx.end());
      ins.push_back(old);
      map[x.v] = b_.emit1(
          OpKind::Insert, 0, ins,
          [&] {
            Type t = m_.type(x);
            t.flags = 0;
            return t;
          }(),
          0, is_run ? kInsertRun : 0);
    }
    return;
  }
  if (!pb_[oi.v]) return;
  const ValueId seed = seed_of(y);
  auto val = [&](ValueId v, bool read) { return read ? P(v) : v; };
  auto cst = [&](double x) { return b_.constant(x); };
  auto mul = [&](ValueId a, ValueId b) {
    return b_.binary(BinaryOp::Mul, a, b);
  };
  auto neg = [&](ValueId a) { return b_.unary(UnaryOp::Neg, a); };
  switch (op.kind) {
    case OpKind::Unary: {
      const UnaryOp uop = (UnaryOp)op.sub;
      if (!is_callback() && uop == UnaryOp::Inv) {
        if (m_.type(y).size() == 0) return;
        const ValueId py = P(y);
        if (m_.type(in(0)).size() == 1 && m_.type(py).size() == 1) {
          add_recip_coeff(in(0), py, neg(mul(seed, py)));
          return;
        }
        const ValueId c = neg(mul(mul(seed, py), py));
        if (va(in(0)))
          contribute(in(0), c);
        else
          accum(AdjMode::Whole, {in(0), c});
        return;
      }
      if (!is_callback() && uop == UnaryOp::Log) {
        if (m_.type(y).size() == 0) return;
        const ValueId r = get_bwd_recip(oi, in(0), y, map);
        if (r.valid()) {
          if (m_.type(in(0)).size() == 1 && m_.type(r).size() == 1) {
            add_recip_coeff(in(0), r, seed);
            return;
          }
          const ValueId c = mul(seed, r);
          if (va(in(0)))
            contribute(in(0), c);
          else
            accum(AdjMode::Whole, {in(0), c});
          return;
        }
      }
      if (va(in(0))) {
        // The interpreter's unary_pullback, as plain ops.
        ValueId c;
        switch (uop) {
          case UnaryOp::Neg:
            c = neg(seed);
            break;
          case UnaryOp::Exp:
            c = mul(seed, P(y));
            break;
          case UnaryOp::Log:
            c = b_.binary(BinaryOp::Div, seed, P(in(0)));
            break;
          case UnaryOp::Log1p:
            c = b_.binary(BinaryOp::Div, seed,
                          b_.binary(BinaryOp::Add, cst(1.0), P(in(0))));
            break;
          case UnaryOp::Square:
            c = mul(mul(seed, cst(2.0)), P(in(0)));
            break;
          default:
            throw std::logic_error("StanLIR: no value rule for this unary op");
        }
        contribute(in(0), c);
        return;
      }
      accum(AdjMode::UnaryRule,
            {in(0), val(in(0), reads(op, kReadsA)), val(y, reads(op, kReadsY)),
             seed},
            (uint32_t)op.sub | (op.aux << 16));
      return;
    }
    case OpKind::Binary: {
      const BinaryOp vop = (BinaryOp)op.sub;
      if (!is_callback() && vop == BinaryOp::Div) {
        if (m_.type(y).size() == 0) return;
        const ValueId r = get_bwd_recip(oi, in(1), y, map);
        const ValueId q =
            r.valid() ? mul(seed, r) : b_.binary(BinaryOp::Div, seed, P(in(1)));
        if (act(in(0))) {
          if (va(in(0)))
            contribute(in(0), q);
          else
            accum(AdjMode::Whole, {in(0), q});
        }
        if (act(in(1))) {
          const ValueId db = mul(neg(P(y)), q);
          if (va(in(1)))
            contribute(in(1), db);
          else
            accum(AdjMode::Whole, {in(1), db});
        }
        return;
      }
      if (act(in(0)) && va(in(0))) {
        const ValueId c = vop == BinaryOp::Mul ? mul(seed, P(in(1)))
                          : vop == BinaryOp::Div
                              ? b_.binary(BinaryOp::Div, seed, P(in(1)))
                              : seed;
        contribute(in(0), c);
      }
      if (act(in(1)) && va(in(1))) {
        ValueId c = seed;
        if (vop == BinaryOp::Sub)
          c = neg(seed);
        else if (vop == BinaryOp::Mul)
          c = mul(seed, P(in(0)));
        else if (vop == BinaryOp::Div)  // div_partials: -out * (u / b)
          c = mul(neg(P(y)), b_.binary(BinaryOp::Div, seed, P(in(1))));
        contribute(in(1), c);
      }
      const bool inplace_lhs =
          is_inplace_linear_op(m_, op) && same_cell(in(0), y);
      uint32_t active = (!inplace_lhs && act(in(0)) && !va(in(0)) ? 1u : 0u) |
                        (act(in(1)) && !va(in(1)) ? 2u : 0u);
      if (active == 0) return;
      const std::vector<ValueId> ins{in(0),
                                     in(1),
                                     val(in(0), reads(op, kReadsA)),
                                     val(in(1), reads(op, kReadsB)),
                                     val(y, reads(op, kReadsY)),
                                     seed};
      // The rules that run through binary_pullback (log_sum_exp,
      // log_diff_exp, lmultiply) read both cells before they write either,
      // so when both operands are one value, the second write would drop
      // the first partial. Each side then gets its own rule, a's first, as
      // Stan Math's chain() adds a's partial and then b's to one adjoint.
      const BinaryOp bop = (BinaryOp)op.sub;
      if (active == 3u && in(0) == in(1) &&
          (bop == BinaryOp::LogSumExp || bop == BinaryOp::LogDiffExp ||
           bop == BinaryOp::MultiplyLog)) {
        accum(AdjMode::BinaryRule, ins, (uint32_t)op.sub | 1u << 16, op.law);
        active = 2u;
      }
      accum(AdjMode::BinaryRule, ins, (uint32_t)op.sub | active << 16, op.law);
      return;
    }
    case OpKind::Ternary: {
      const bool fma = op.sub == (uint16_t)TernaryOp::Fma;
      const uint32_t flags =
          (fma && (op.aux & kFmaNegProduct) ? kRuleNegProduct : 0u) |
          (fma && (op.aux & kFmaNegAddend) ? kRuleNegAddend : 0u);
      if (fma) {
        const bool np = (op.aux & kFmaNegProduct) != 0;
        if (act(in(0)) && va(in(0))) {
          const ValueId c = mul(seed, P(in(1)));
          contribute(in(0), np ? neg(c) : c);
        }
        if (act(in(1)) && va(in(1))) {
          const ValueId c = mul(seed, P(in(0)));
          contribute(in(1), np ? neg(c) : c);
        }
        if (act(in(2)) && va(in(2)))
          contribute(in(2), (op.aux & kFmaNegAddend) ? neg(seed) : seed);
      }
      const auto cell = [&](int k) { return act(in(k)) && !va(in(k)); };
      const uint32_t active =
          (cell(0) ? 1u : 0u) | (cell(1) ? 2u : 0u) | (cell(2) ? 4u : 0u);
      if (active == 0) return;
      const std::vector<ValueId> ins{in(0),    in(1),    in(2), P(in(0)),
                                     P(in(1)), P(in(2)), y,     seed};
      // log_mix_rule runs through special_pullback, which reads every cell
      // before it writes any: as for a Binary above, operands that are one
      // value each get their own rule, in operand order.
      const bool shared = in(0) == in(1) || in(0) == in(2) || in(1) == in(2);
      if (!fma && shared) {
        for (uint32_t k = 0; k < 3; ++k)
          if (active & (1u << k))
            accum(AdjMode::TernaryRule, ins,
                  (uint32_t)op.sub | (1u << k) << 16 | flags, op.law);
        return;
      }
      accum(AdjMode::TernaryRule, ins, (uint32_t)op.sub | active << 16 | flags,
            op.law);
      return;
    }
    case OpKind::Select:
      for (int k = 1; k <= 2; ++k) {
        if (!act(in(k))) continue;
        if (va(in(k)))
          contribute(in(k), k == 1 ? b_.select(P(in(0)), seed, cst(0.0))
                                   : b_.select(P(in(0)), cst(0.0), seed));
        else
          accum(AdjMode::SelectRoute, {in(k), P(in(0)), seed}, k == 1 ? 1 : 0);
      }
      return;
    case OpKind::Cast:
    case OpKind::Copy:
    case OpKind::Broadcast:
    case OpKind::Reshape:
      accum(AdjMode::Whole, {in(0), seed});
      return;
    case OpKind::Extract: {
      std::vector<ValueId> ins{in(0), seed};
      for (int k = 1; k < op.n_in; ++k) ins.push_back(P(in(k)));
      accum(AdjMode::Index, ins);
      return;
    }
    case OpKind::Gather:
      accum(AdjMode::Scatter, {in(0), seed, P(in(1))}, 0,
            (uint8_t)(kDescending | (op.law & kGatherRun)));
      return;
    case OpKind::ScatterAdd:
      if (act(in(0))) accum(AdjMode::Whole, {in(0), seed});
      if (act(in(2))) accum(AdjMode::GatherFrom, {in(2), seed, P(in(1))});
      return;
    case OpKind::Concat: {
      uint32_t offset = 0;
      for (int k = 0; k < op.n_in; ++k) {
        if (act(in(k))) accum(AdjMode::Slice, {in(k), seed}, offset);
        offset += (uint32_t)m_.type(in(k)).size();
      }
      return;
    }
    case OpKind::Reduce:
      accum(AdjMode::ReduceRule,
            {in(0), val(in(0), reads(op, kReadsA)), val(y, reads(op, kReadsY)),
             seed},
            op.sub);
      return;
    case OpKind::DotRun: {
      const bool aa = act(in(0)), ab = act(in(2));
      accum(AdjMode::DotRule,
            {in(0), in(2), val(in(0), ab), P(in(1)), val(in(2), aa), P(in(3)),
             seed},
            op.aux, (uint8_t)((aa ? 1u : 0u) | (ab ? 2u : 0u)));
      return;
    }
    case OpKind::Const:
    case OpKind::Arg:
    case OpKind::Cmp:
    case OpKind::Insert:
    case OpKind::CallKernel:
    case OpKind::Rng:
    case OpKind::TargetAdd:
    case OpKind::Reject:
    case OpKind::FatalError:
    case OpKind::Print:
    case OpKind::For:
    case OpKind::While:
    case OpKind::If:
    case OpKind::Yield:
    case OpKind::TapePushF64:
    case OpKind::TapePopF64:
    case OpKind::TapeReadF64:
    case OpKind::TapePushTrip:
    case OpKind::TapePopTrip:
    case OpKind::TapeReadTrip:
    case OpKind::TapePushBit:
    case OpKind::TapePopBit:
    case OpKind::TapeReadBit:
    case OpKind::AdjZero:
    case OpKind::AdjRead:
    case OpKind::AdjAccum:
    case OpKind::CheckIndex:
    case OpKind::Count_:
      throw std::logic_error("StanLIR: no pullback for this op");
  }
}

bool is_density_pullback(const Module& m, const Op& op) {
  static const KernelFn kPullbacks[6] = {
      &dens::density_bwd<1>, &dens::density_bwd<2>, &dens::density_bwd<3>,
      &dens::density_bwd<4>, &dens::density_bwd<5>, &dens::density_bwd<6>};
  const KernelSite& s = m.sites[op.aux];
  return op.n_out == 1 && op.n_in >= 1 && op.n_in <= 6 &&
         s.backward == kPullbacks[op.n_in - 1];
}

// Whether the backward of the forward call `op` is dens::density_bwd<N>
// with N = op.n_in, run on the layout that KernelCall::DensityBackwardPop
// describes: the summed variant with one scalar output, no state, no
// dynamic lengths and no unit seed (whose forward adds the gradient
// itself), and a scratch of the inputs' partials and the flag. The site's
// backward function is compared, never its opcode, so a kernel that
// replaces the backward keeps its own call.
bool summed_density_pullback(const Module& m, const Op& op) {
  if (!is_density_pullback(m, op)) return false;
  const KernelSite& s = m.sites[op.aux];
  if (DensityMode::of(s.variant).elementwise || s.unit_seed || s.stateful ||
      s.make_state || s.dyn_lengths != 0 || m.type(m.out(op)).size() != 1)
    return false;
  int64_t partials = 0;
  for (int k = 0; k < op.n_in; ++k) partials += m.type(m.in(op, k)).size();
  return s.scratch_len == partials + 1;
}

void ReverseAd::gen_kernel(const Op& op, ValueMap& map) {
  uint32_t site_idx = op.aux;
  if (is_inplace_linear_kernel(m_, op) &&
      same_cell(m_.in(op, 0), m_.out(op, 0))) {
    // in[0] and out share one adjoint cell: dIn0 is already dOut in place,
    // so skip dIn0 += dOut and only update in[1] (if active).
    if (!active(m_, m_.in(op, 1)) || (m_.sites[op.aux].adjoint_mask & 2u) == 0)
      return;
    settle(m_.out(op, 0));
    auto it = inplace_linear_site_.find(op.aux);
    if (it != inplace_linear_site_.end()) {
      site_idx = it->second;
    } else {
      KernelSite inplace = m_.sites[op.aux];
      inplace.adjoint_mask = static_cast<uint8_t>(inplace.adjoint_mask & ~1u);
      site_idx = (uint32_t)m_.sites.size();
      m_.sites.push_back(std::move(inplace));
      inplace_linear_site_.emplace(op.aux, site_idx);
    }
  }
  const KernelSite& s = m_.sites[site_idx];
  const BackwardPrimalReads r = kernel_primal_reads(m_, op, s);
  std::vector<ValueId> ins;
  for (int k = 0; k < op.n_in; ++k) ins.push_back(m_.in(op, k));
  for (int k = 0; k < op.n_in; ++k)
    ins.push_back((r.input_mask >> k) & 1u ? pv(map, m_.in(op, k))
                                           : m_.in(op, k));
  for (int k = 0; k < op.n_out; ++k) ins.push_back(m_.out(op, k));
  for (int k = 0; k < op.n_out; ++k)
    ins.push_back((r.output_mask >> k) & 1u ? pv(map, m_.out(op, k))
                                            : m_.out(op, k));
  // The kernel's additions to the adjoints of its inputs fold across the
  // loop's trips like an AdjAccum's (kCompensated).
  uint8_t fold_flag = 0;
  for (int k = 0; k < op.n_in; ++k)
    if (((s.adjoint_mask >> k) & 1u) && fold(m_.in(op, k)))
      fold_flag = kCompensated;
  if (summed_density_pullback(m_, op)) {
    const KernelCall call = opt_.multi_sweep ? KernelCall::DensityBackwardRead
                                             : KernelCall::DensityBackwardPop;
    b_.emit(OpKind::CallKernel, (uint16_t)call, ins, {}, site_idx,
            (uint8_t)op.n_in, kEffect | fold_flag);
    return;
  }
  const KernelCall call =
      opt_.multi_sweep ? KernelCall::BackwardRead : KernelCall::BackwardPop;
  b_.emit(OpKind::CallKernel, (uint16_t)call, ins, {}, site_idx,
          (uint8_t)op.n_in, kEffect | kMayThrow | fold_flag);
}

// kCompensated on each TargetAdd that adds at least kFoldMinTerms terms
// over its loops' trips and its own elements (known at preparation; a loop
// whose trip count is not known counts as many): the target's fold is then
// compensated (IrFrame::lp_comp), whichever engine runs it.
void mark_target_folds(Module& m, uint32_t fn_idx) {
  if (m.functions[fn_idx].role == FunctionRole::Callback) return;
  const FnInfo info = analyze(m, fn_idx);
  std::vector<OpId> loop_of(m.regions.size(), OpId{});  // body -> loop op
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (is_loop(op.kind))
      for (int k = 0; k < op.n_regions; ++k) loop_of[op.region_id(k).v] = oi;
  }
  for (OpId oi : info.ops) {
    const Op op = m.op(oi);
    if (op.kind != OpKind::TargetAdd) continue;
    int64_t terms = m.type(m.in(op, 0)).size();
    for (RegionId r = info.op_region[oi.v]; r.valid() && terms >= 0;
         r = info.region_parent[r.v]) {
      if (!loop_of[r.v].valid()) continue;
      const Op loop = m.op(loop_of[r.v]);
      const int64_t t = static_trips(m, info.def_op, loop);
      terms = t < 0 ? -1 : std::min<int64_t>(terms * t, INT32_MAX);
    }
    if (terms < 0 || terms >= kFoldMinTerms) m.or_op_flags(oi, kCompensated);
  }
}

// The values of a region's Yield, copied: emission grows m_.ops.
std::vector<ValueId> yield_values(const Module& m, RegionId r) {
  std::vector<ValueId> out;
  const std::optional<Op> y = yield_of(m, m.region(r));
  for (int k = 0; y && k < y->n_in; ++k) out.push_back(m.in(*y, k));
  return out;
}

void ReverseAd::gen_for(OpId oi, ValueMap& map) {
  settle_all();
  const Op op = m_.op(oi);
  const RegionId body_idx = op.region_id(0);
  const std::vector<ValueId> all_args = m_.region(body_idx).args;
  const std::vector<ValueId> args(all_args.begin() + 1, all_args.end());
  const std::vector<ValueId> yields = yield_values(m_, body_idx);
  const int n = op.n_out;
  ValueId trip;
  if (push_flag_[oi.v]) {
    trip = b_.new_value(Type::scalar(Elem::I32));
    b_.emit(pop_kind(OpKind::TapePopTrip, OpKind::TapeReadTrip), 0, {}, {trip},
            0, 0, kEffect);
  } else {
    trip = b_.binary(BinaryOp::TripCount, pv(map, m_.in(op, 0)),
                     pv(map, m_.in(op, 1)));
  }
  for (int k = 0; k < n; ++k) {
    const ValueId a = args[(size_t)k], o = m_.out(op, k);
    if (!active(m_, a)) continue;
    if (active(m_, o)) {
      if (!same_cell(a, o)) {
        accum(AdjMode::Assign, {a, adj_read(o)});
        release(o);
      }
    } else
      b_.emit(OpKind::AdjZero, 0, {a}, {}, 0, 0, kEffect);
  }
  const RegionId parent = b_.current_region();
  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  b_.set_region(rr);
  std::vector<Transfer> tr;
  for (int k = 0; k < n; ++k)
    tr.push_back({args[(size_t)k], yields[(size_t)k]});
  loops_.push_back({body_idx, static_trips(m_, info_.def_op, op), {}, {}});
  gen_region(body_idx, tr, map);
  b_.emit(OpKind::Yield, 0, {}, {});
  b_.set_region(parent);
  const OpenLoop folds = loops_.back();
  loops_.pop_back();
  for (uint32_t c : folds.zero)
    b_.emit(OpKind::AdjZero, 0, {comp_value_[c]}, {}, 0, 0, kEffect);
  // A loop that the interpreter runs in blocks is reversed in the same
  // blocks (exec_block_for); aux names the forward body plus one, whose
  // values' adjoint cells belong to one trip.
  const bool block = (op.law & kForBlock) != 0;
  b_.emit(OpKind::For, 0, {trip}, {}, block ? body_idx.v + 1 : 0,
          (uint8_t)(kForReverse | (op.law & kForBlock)), 0, 1, rr);
  // The folds' compensations into their cells.
  for (uint32_t c : folds.flush) {
    const ValueId cell_v{members_[c].front()}, comp = comp_value_[c];
    b_.emit(OpKind::AdjAccum, (uint16_t)AdjMode::Whole,
            {cell_v, adj_read(comp)}, {}, 0, 0, kEffect);
    b_.emit(OpKind::AdjZero, 0, {comp}, {}, 0, 0, kEffect);
  }
  for (int k = 0; k < n; ++k) {
    const ValueId init = m_.in(op, 2 + k), a = args[(size_t)k];
    if (same_cell(init, a)) continue;
    if (active(m_, init) && active(m_, a))
      accum(AdjMode::Whole, {init, adj_read(a)});
    if (active(m_, a)) release(a);
  }
}

void ReverseAd::gen_while(OpId oi, ValueMap& map) {
  settle_all();
  const Op op = m_.op(oi);
  const RegionId rb = op.region_id(0), ra = op.region_id(1);
  const std::vector<ValueId> bargs = m_.region(rb).args;
  const std::vector<ValueId> aargs = m_.region(ra).args;
  const std::vector<ValueId> yb = yield_values(m_, rb);  // (c, forwarded..)
  const std::vector<ValueId> ya = yield_values(m_, ra);
  const ValueId n = b_.new_value(Type::scalar(Elem::I32));
  b_.emit(pop_kind(OpKind::TapePopTrip, OpKind::TapeReadTrip), 0, {}, {n}, 0, 0,
          kEffect);
  // Bwd(before_n) first: its forwarded values carry the results' adjoints.
  std::vector<Transfer> to_fwd, from_after, to_after;
  for (int j = 0; j < op.n_out; ++j)
    to_fwd.push_back({m_.out(op, j), yb[(size_t)j + 1]});
  gen_region(rb, to_fwd, map);
  for (int k = 0; k < op.n_in; ++k)
    to_after.push_back({bargs[(size_t)k], ya[(size_t)k]});
  for (int j = 0; j < op.n_out; ++j)
    from_after.push_back({aargs[(size_t)j], yb[(size_t)j + 1]});
  // Then Bwd(after_i) and Bwd(before_i) for i = n - 1 down to 0.
  const RegionId parent = b_.current_region();
  const RegionId rr{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  b_.set_region(rr);
  gen_region(ra, to_after, map);
  gen_region(rb, from_after, map);
  b_.emit(OpKind::Yield, 0, {}, {});
  b_.set_region(parent);
  b_.emit(OpKind::For, 0, {n}, {}, 0, kForReverse, 0, 1, rr);
  for (int k = 0; k < op.n_in; ++k) {
    const ValueId init = m_.in(op, k), a = bargs[(size_t)k];
    if (same_cell(init, a)) continue;
    if (active(m_, init) && active(m_, a))
      accum(AdjMode::Whole, {init, adj_read(a)});
    if (active(m_, a)) release(a);
  }
}

void ReverseAd::gen_if(OpId oi, ValueMap& map) {
  const Op op = m_.op(oi);
  ValueId c;
  if (push_flag_[oi.v]) {
    c = b_.new_value(Type::scalar(Elem::I1));
    b_.emit(pop_kind(OpKind::TapePopBit, OpKind::TapeReadBit), 0, {}, {c}, 0, 0,
            kEffect);
  } else {
    c = pv(map, m_.in(op, 0));
  }
  const RegionId parent = b_.current_region();
  const RegionId rt{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  m_.regions.emplace_back();
  for (int br = 0; br < 2; ++br) {
    const RegionId src = op.region_id(br);
    const std::vector<ValueId> y = yield_values(m_, src);
    std::vector<Transfer> tr;
    for (int k = 0; k < op.n_out; ++k)
      tr.push_back({m_.out(op, k), y[(size_t)k]});
    b_.set_region(RegionId{rt.v + (uint32_t)br});
    gen_region(src, tr, map);
    b_.emit(OpKind::Yield, 0, {}, {});
  }
  b_.set_region(parent);
  b_.emit(OpKind::If, 0, {c}, {}, 0, 0, 0, 2, rt);
}

// Identifies first-write full-cell adjoint writers (kAdjOverwrite), partitions
// top-level adjoint cells so zero-required cells sit in [0, n_zero) and
// write-once/overwritten cells sit after, and defers FwdBwd entry zeroing into
// a single AdjZero(kAdjZeroPrefix) right before the first op that touches adj.
void pass_optimize_adj_zeroing(Module& m, uint32_t fn_idx,
                               const std::vector<ValueId>& io_params,
                               const std::vector<ValueId>& io_results) {
  Function& fn = m.functions[fn_idx];
  if (fn.role != FunctionRole::FwdBwd && fn.role != FunctionRole::Bwd) return;
  if (fn.multi_sweep) return;
  if (fn.n_adj_cells == 0 || fn.n_adj <= 0 || fn.n_adj_entry < 0) return;

  const uint32_t nc = fn.n_adj_cells;
  const int64_t old_entry = fn.n_adj_entry;
  std::vector<int64_t> cell_len(nc, 0);
  for (size_t v = 0; v < fn.val_to_adj_cell.size() && v < m.types.size(); ++v) {
    const uint32_t c = fn.val_to_adj_cell[v];
    if (c != kNone && c < nc)
      cell_len[c] = std::max(cell_len[c], m.types[v].size());
  }

  auto cell_of = [&](ValueId v) -> uint32_t {
    if (v.v >= fn.val_to_adj_cell.size()) return kNone;
    const uint32_t c = fn.val_to_adj_cell[v.v];
    return c < nc ? c : kNone;
  };

  // Top-level cells live in [0, old_entry); region-owned cells sit after.
  enum CellState : uint8_t {
    kRegionOwned = 0,
    kUntouched = 1,
    kOverwritten = 2,
    kNeedsZero = 3,
  };
  std::vector<CellState> state(nc, kRegionOwned);
  for (uint32_t c = 0; c < nc; ++c) {
    if (fn.adj_cell_offset[c] < old_entry) {
      state[c] = (cell_len[c] > 0) ? kUntouched : kNeedsZero;
    }
  }
  auto mark_needs_zero = [&](uint32_t c) {
    if (c < nc && state[c] == kUntouched) state[c] = kNeedsZero;
  };

  // Parameters must always be zeroed (an unused parameter returns 0, a
  // zero-valued partial keeps +0.0 via +0.0 + (-0.0), and split Bwd
  // continue_params seeds parameter cells before entry).
  for (ValueId p : fn.params) {
    const uint32_t c = cell_of(p);
    if (c != kNone) mark_needs_zero(c);
  }
  for (ValueId p : io_params) {
    const uint32_t c = cell_of(p);
    if (c != kNone) mark_needs_zero(c);
  }
  // Split Bwd run_backward() seeds result cells (stored on Fwd::results)
  // before entry, so result cells must never be overwritten with kAdjOverwrite.
  if (fn.role == FunctionRole::Bwd) {
    for (ValueId r : fn.results) {
      const uint32_t c = cell_of(r);
      if (c != kNone) mark_needs_zero(c);
    }
    for (ValueId r : io_results) {
      const uint32_t c = cell_of(r);
      if (c != kNone) mark_needs_zero(c);
    }
  }
  // Compensated cells and their compensation partners stay zero-initialized.
  for (uint32_t c = 0; c < fn.comp_cell.size() && c < nc; ++c) {
    if (fn.comp_cell[c] != kNone) {
      mark_needs_zero(c);
      mark_needs_zero(fn.comp_cell[c]);
    }
  }

  // Collect all cells read or written by an op.
  auto collect_reads = [&](const Op& op, std::vector<uint32_t>& out) {
    out.clear();
    if (op.kind == OpKind::AdjRead) {
      if (op.n_in >= 1) {
        const uint32_t c = cell_of(m.in(op, 0));
        if (c != kNone) out.push_back(c);
      }
    } else if (op.kind == OpKind::AdjAccum &&
               static_cast<AdjMode>(op.sub) == AdjMode::InsertPull &&
               op.n_in >= 2) {
      const uint32_t c = cell_of(m.in(op, 1));
      if (c != kNone) out.push_back(c);
    } else if (op.kind == OpKind::CallKernel &&
               is_backward_kernel_call(op.sub)) {
      const int n = static_cast<int>(op.law);
      if (op.n_in >= 2 * n && (op.n_in - 2 * n) % 2 == 0) {
        const int k_out = (op.n_in - 2 * n) / 2;
        for (int j = 0; j < k_out; ++j) {
          const uint32_t c = cell_of(m.in(op, 2 * n + j));
          if (c != kNone) out.push_back(c);
        }
      }
    }
  };

  auto collect_writes = [&](const Op& op,
                            std::vector<std::pair<uint32_t, int64_t>>& out) {
    out.clear();
    if (op.kind == OpKind::AdjZero) {
      if (op.n_in >= 1) {
        const ValueId v = m.in(op, 0);
        const uint32_t c = cell_of(v);
        if (c != kNone) out.push_back({c, m.type(v).size()});
      }
    } else if (op.kind == OpKind::AdjAccum) {
      for (int k = 0; k < op.n_in; ++k) {
        if (!adj_writes(op, k)) continue;
        const ValueId v = m.in(op, k);
        const uint32_t c = cell_of(v);
        if (c != kNone) out.push_back({c, m.type(v).size()});
      }
    } else if (op.kind == OpKind::CallKernel &&
               is_backward_kernel_call(op.sub)) {
      const KernelSite& site = m.sites[op.aux];
      const int n = static_cast<int>(op.law);
      const bool is_dens =
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardPop) ||
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardRead);
      const DensityMode dm = DensityMode::of(site.variant);
      // OP_DOT variant 1 (dot_self) writes 2*out_adj*in[0] to in_adj[0] only.
      const int limit =
          (!is_dens && site.opcode == OP_DOT && site.variant == 1) ? 1 : n;
      for (int k = 0; k < limit && k < op.n_in; ++k) {
        if (((site.adjoint_mask >> k) & 1u) == 0) continue;
        if (is_dens && !dm.is_active(k)) continue;
        const ValueId v = m.in(op, k);
        const uint32_t c = cell_of(v);
        if (c != kNone) out.push_back({c, m.type(v).size()});
      }
    }
  };

  // Any top-level cell touched inside a nested region (For/While/If) before
  // being unconditionally overwritten at top-level must be zeroed.
  std::vector<uint32_t> reads;
  std::vector<std::pair<uint32_t, int64_t>> writes;
  auto mark_region_conservative = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.regions[r.v].ops) {
      const Op op = m.op(oi);
      collect_reads(op, reads);
      for (uint32_t c : reads) mark_needs_zero(c);
      collect_writes(op, writes);
      for (const auto& w : writes) mark_needs_zero(w.first);
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };

  auto can_overwrite_op =
      [&](const Op& op,
          const std::vector<std::pair<uint32_t, int64_t>>& ws) -> bool {
    if ((op.flags & kCompensated) != 0 || ws.empty()) return false;
    // Check all written cells are distinct, Untouched, and full-cell.
    for (size_t i = 0; i < ws.size(); ++i) {
      const uint32_t c = ws[i].first;
      if (state[c] != kUntouched) return false;
      if (ws[i].second != cell_len[c]) return false;
      for (size_t j = 0; j < i; ++j)
        if (ws[j].first == c) return false;
    }
    if (op.kind == OpKind::AdjAccum) {
      if (!adj_accum_supports_overwrite(op)) return false;
      const AdjMode mode = static_cast<AdjMode>(op.sub);
      if (mode == AdjMode::UnaryRule) {
        const int64_t n = m.type(m.in(op, 3)).size();
        if (ws[0].second != n) return false;
      } else if (mode == AdjMode::BinaryRule) {
        const int64_t n = m.type(m.in(op, 5)).size();
        const bool act_a = ((op.aux >> 16) & 1u) != 0;
        const bool act_b = ((op.aux >> 17) & 1u) != 0;
        if (act_a && (m.type(m.in(op, 0)).size() != n ||
                      m.type(m.in(op, 2)).size() != n))
          return false;
        if (act_b && (m.type(m.in(op, 1)).size() != n ||
                      m.type(m.in(op, 3)).size() != n))
          return false;
      } else if (mode == AdjMode::TernaryRule) {
        const int64_t n = m.type(m.in(op, 7)).size();
        for (int k = 0; k < 3; ++k) {
          if (((op.aux >> (16 + k)) & 1u) == 0) continue;
          if (m.type(m.in(op, k)).size() != n ||
              m.type(m.in(op, 3 + k)).size() != n)
            return false;
        }
      }
      return true;
    }
    if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub)) {
      const KernelSite& site = m.sites[op.aux];
      if (site.dyn_lengths != 0) return false;
      const bool is_dens =
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardPop) ||
          op.sub == static_cast<uint16_t>(KernelCall::DensityBackwardRead);
      if (is_dens) {
        const int n = static_cast<int>(op.law);
        const DensityMode dm = DensityMode::of(site.variant);
        for (int k = 0; k < n; ++k) {
          if (!dm.is_active(k) || ((site.adjoint_mask >> k) & 1u) == 0)
            continue;
          const ValueId orig = m.in(op, k);
          if (cell_of(orig) == kNone) continue;
          if (m.type(m.in(op, n + k)).size() != m.type(orig).size())
            return false;
        }
        return true;
      }
      return kernel_supports_adj_overwrite(site.opcode, site.variant);
    }
    return false;
  };

  // Linear scan over fn.body.
  for (OpId oi : m.regions[fn.body.v].ops) {
    const Op op = m.op(oi);
    if (op.n_regions > 0) {
      // Check any condition/bound inputs? None are adjoint cells.
      for (int k = 0; k < op.n_regions; ++k)
        mark_region_conservative(mark_region_conservative, op.region_id(k));
      continue;
    }
    // Check reads FIRST (handles in-place ops where out_adj == in_adj).
    collect_reads(op, reads);
    for (uint32_t c : reads) mark_needs_zero(c);

    // Check writes.
    if (op.kind == OpKind::AdjZero) {
      if (op.n_in == 1 && (op.law & (kInsertRun | kAdjZeroPrefix)) == 0) {
        const uint32_t c = cell_of(m.in(op, 0));
        if (c != kNone && state[c] == kUntouched &&
            m.type(m.in(op, 0)).size() == cell_len[c]) {
          state[c] = kOverwritten;
        } else if (c != kNone) {
          mark_needs_zero(c);
        }
      } else if (op.n_in >= 1) {
        mark_needs_zero(cell_of(m.in(op, 0)));
      }
      continue;
    }
    if (op.kind == OpKind::AdjAccum &&
        static_cast<AdjMode>(op.sub) == AdjMode::Assign && op.n_in >= 1) {
      const uint32_t c = cell_of(m.in(op, 0));
      if (c != kNone && state[c] == kUntouched &&
          m.type(m.in(op, 0)).size() == cell_len[c]) {
        state[c] = kOverwritten;
      } else if (c != kNone) {
        mark_needs_zero(c);
      }
      continue;
    }
    collect_writes(op, writes);
    if (can_overwrite_op(op, writes)) {
      m.or_op_flags(oi, kAdjOverwrite);
      for (const auto& w : writes) state[w.first] = kOverwritten;
    } else {
      for (const auto& w : writes) mark_needs_zero(w.first);
    }
  }

  // Repartition adj_cell_offset: [0, new_entry) = NeedsZero,
  // [new_entry, ...) = Overwritten / Untouched, then RegionOwned.
  int64_t off = 0;
  std::vector<int64_t> new_offset(nc, 0);
  for (uint32_t c = 0; c < nc; ++c) {
    if (state[c] == kNeedsZero) {
      new_offset[c] = off;
      off += cell_len[c];
    }
  }
  const int64_t new_entry = off;
  for (uint32_t c = 0; c < nc; ++c) {
    if (state[c] == kOverwritten || state[c] == kUntouched) {
      new_offset[c] = off;
      off += cell_len[c];
    }
  }
  for (uint32_t c = 0; c < nc; ++c) {
    if (state[c] == kRegionOwned) {
      new_offset[c] = off;
      off += cell_len[c];
    }
  }
  if (off == fn.n_adj) {
    fn.adj_cell_offset = std::move(new_offset);
    fn.n_adj_entry = new_entry;
  }

  // Deferred zeroing for FwdBwd: insert one AdjZero(kAdjZeroPrefix) right
  // before the first op in fn.body that touches any adjoint cell, so Forward's
  // streaming writes don't evict freshly zeroed adjoints (and rejected draws
  // skip adj zeroing completely).
  if (fn.role == FunctionRole::FwdBwd && fn.n_adj_entry > 0 &&
      fn.n_adj_entry <= static_cast<int64_t>(UINT32_MAX)) {
    auto op_touches_adj = [&](auto&& self, const Op& op) -> bool {
      if (op.kind == OpKind::AdjZero || op.kind == OpKind::AdjRead ||
          op.kind == OpKind::AdjAccum)
        return true;
      if (op.kind == OpKind::CallKernel && is_backward_kernel_call(op.sub))
        return true;
      for (int k = 0; k < op.n_regions; ++k) {
        for (OpId q : m.regions[op.region_id(k).v].ops)
          if (self(self, m.op(q))) return true;
      }
      return false;
    };
    const auto& body_ops = m.regions[fn.body.v].ops;
    size_t first_adj = body_ops.size();
    for (size_t i = 0; i < body_ops.size(); ++i) {
      if (op_touches_adj(op_touches_adj, m.op(body_ops[i]))) {
        first_adj = i;
        break;
      }
    }
    while (first_adj > 0 && m.op(body_ops[first_adj - 1]).kind == OpKind::Yield)
      --first_adj;
    if (first_adj > 0) {
      Op z{};
      z.kind = OpKind::AdjZero;
      z.sub = 0;
      z.law = kAdjZeroPrefix;
      z.flags = kEffect;
      z.aux = static_cast<uint32_t>(fn.n_adj_entry);
      const OpId zoi = m.add_op(z);
      auto& ops_mut = m.regions[fn.body.v].ops;
      ops_mut.insert(ops_mut.begin() + static_cast<ptrdiff_t>(first_adj), zoi);
      fn.n_adj_entry = 0;
    }
  }
}

AdResult ReverseAd::run() {
  info_ = analyze(m_, fn_idx_);
  const size_t nv = m_.types.size(), no = m_.num_ops();
  for (size_t v = m_.storage_of.size(); v < nv; ++v)
    m_.storage_of.push_back((uint32_t)v);
  overwriter_.assign(nv, OpId{});
  needed_.assign(nv, 0);
  in_place_.assign(no, 0);
  save_old_.assign(no, 0);
  scratch_push_.assign(no, 0);
  push_flag_.assign(no, 0);
  pb_.assign(no, 0);
  rev_.assign(no, 0);
  remat_.assign(nv, 0);
  if_remat_.assign(no, 0);
  versioned_.assign(nv, 0);
  plan_unit_seeds();
  plan_in_place();
  plan_cells();
  for (OpId oi : info_.ops) pb_[oi.v] = pullback(m_.op(oi)) ? 1 : 0;
  plan_reciprocals();
  plan_values();
  plan_fused_loops();
  plan_saves();
  plan_versions();
  assign_cells();
  const Function src = m_.functions[fn_idx_];
  for (OpId oi : m_.region(src.body).ops) plan_rev(oi);

  // Joint FwdBwd: one function containing both forward and reverse sweeps.
  AdResult res;
  if (opt_.joint) {
    if (opt_.multi_sweep)
      throw std::logic_error(
          "StanLIR: joint FwdBwd does not support multi_sweep");
    res.fwdbwd_fn = b_.begin_function(FunctionRole::FwdBwd);
    const RegionId fb_body = m_.functions[res.fwdbwd_fn].body;
    clone_into(src.body, fb_body);
    b_.set_region(fb_body);
    gen_region(src.body, {}, {});
    settle_all();
    {
      Function& fb = m_.functions[res.fwdbwd_fn];
      const Function& s = m_.functions[fn_idx_];
      fb.params = src.params;
      fb.results = src.results;
      fb.param_active = src.param_active;
      fb.multi_sweep = false;
      fb.n_adj_cells = s.n_adj_cells;
      fb.val_to_adj_cell = s.val_to_adj_cell;
      fb.adj_cell_offset = s.adj_cell_offset;
      fb.n_adj = s.n_adj;
      fb.n_adj_entry = s.n_adj_entry;
      fb.comp_cell = s.comp_cell;
      fb.val_to_adj_cell.resize(m_.types.size(), kNone);
    }
    run_post_ad_passes(m_, res.fwdbwd_fn, FpMode::Default);
    pass_optimize_adj_zeroing(m_, res.fwdbwd_fn, src.params, src.results);
    layout_values(m_);
    return res;
  }

  // Fwd: the same program with the tape pushes.
  const RegionId fwd_body{(uint32_t)m_.regions.size()};
  m_.regions.emplace_back();
  clone_into(src.body, fwd_body);
  Function fwd = src;
  fwd.role = FunctionRole::Fwd;
  fwd.body = fwd_body;
  fwd.multi_sweep = opt_.multi_sweep;
  res.fwd_fn = (uint32_t)m_.functions.size();
  m_.functions.push_back(fwd);

  // Bwd.
  res.bwd_fn = b_.begin_function(FunctionRole::Bwd);
  gen_region(src.body, {}, {});
  settle_all();
  {
    Function& bwd = m_.functions[res.bwd_fn];
    const Function& s = m_.functions[fn_idx_];
    bwd.multi_sweep = opt_.multi_sweep;
    bwd.n_adj_cells = s.n_adj_cells;
    bwd.val_to_adj_cell = s.val_to_adj_cell;
    bwd.adj_cell_offset = s.adj_cell_offset;
    bwd.n_adj = s.n_adj;
    bwd.n_adj_entry = s.n_adj_entry;
    bwd.comp_cell = s.comp_cell;
    bwd.val_to_adj_cell.resize(m_.types.size(), kNone);
  }
  if (!opt_.multi_sweep)
    pass_optimize_adj_zeroing(m_, res.bwd_fn, src.params, src.results);
  {
    const Function& bwd = m_.functions[res.bwd_fn];
    Function& fwd_fn = m_.functions[res.fwd_fn];
    fwd_fn.n_adj_cells = bwd.n_adj_cells;
    fwd_fn.val_to_adj_cell = bwd.val_to_adj_cell;
    fwd_fn.adj_cell_offset = bwd.adj_cell_offset;
    fwd_fn.n_adj = bwd.n_adj;
    fwd_fn.comp_cell = bwd.comp_cell;
  }
  layout_values(m_);
  return res;
}

}  // namespace

AdResult build_reverse_ad(Module& m, uint32_t fn_idx, AdOptions opt) {
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "build_reverse_ad:entry");
  if (opt.run_cleanup)
    run_cleanup_passes(m, fn_idx);
  else
    compute_activity(m, fn_idx);
  mark_target_folds(m, fn_idx);
  note_strict_env_ignored();
  if (opt.contract_fma) contract_fma(m);
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "build_reverse_ad:pre_ad");
  ReverseAd ad(m, fn_idx, opt);
  AdResult res = ad.run();
  assert_module_valid(m, IrStage::PostAD, "build_reverse_ad:exit");
  return res;
}

// ---------------------------------------------------------------------------
// SLR1

namespace {

class Writer {
 public:
  void u8(uint8_t x) { out.push_back(x); }
  void u16(uint16_t x) { le(x, 2); }
  void u32(uint32_t x) { le(x, 4); }
  void i32(int32_t x) { le((uint32_t)x, 4); }
  void u64(uint64_t x) { le(x, 8); }
  void i64(int64_t x) { le((uint64_t)x, 8); }
  void f64(double x) {
    uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    u64(b);
  }
  void str(const std::string& s) {
    u32((uint32_t)s.size());
    out.insert(out.end(), s.begin(), s.end());
  }
  std::vector<uint8_t> out;

 private:
  void le(uint64_t x, int n) {
    for (int k = 0; k < n; ++k) out.push_back((uint8_t)(x >> (8 * k)));
  }
};

}  // namespace

std::vector<uint8_t> serialize_slr1(const Module& m, uint32_t fwd_fn,
                                    uint32_t bwd_fn, uint32_t wa_fn,
                                    uint32_t jvp_fn,
                                    const std::vector<AdjRange>* jacobian) {
  assert_module_valid(m, IrStage::Core, "serialize_slr1");
  if (m.val_offset.size() != m.types.size())
    throw std::logic_error("StanLIR: call layout_values before serializing");
  Writer w;
  w.u32(STANLI_SLR1_MAGIC);
  w.u32(STANLI_SLR1_VERSION);
  w.u32(STANLI_JIT_ABI_VERSION);
  const uint32_t entries[STANLI_SLR1_ENTRY_COUNT] = {fwd_fn, bwd_fn, wa_fn,
                                                     jvp_fn};
  w.u32(STANLI_SLR1_ENTRY_COUNT);
  for (uint32_t e : entries) w.u32(e);
  const stanli_jit_frame_offsets off = make_frame_offsets();
  static_assert(sizeof(off) % sizeof(uint32_t) == 0, "offsets are uint32s");
  uint32_t words[sizeof(off) / sizeof(uint32_t)];
  std::memcpy(words, &off, sizeof off);
  w.u32((uint32_t)(sizeof(off) / sizeof(uint32_t)));
  for (uint32_t x : words) w.u32(x);

  w.u32((uint32_t)m.types.size());
  for (size_t v = 0; v < m.types.size(); ++v) {
    const Type& t = m.types[v];
    w.u8((uint8_t)t.elem);
    w.u8(t.rank);
    w.u8(t.layout);
    w.u8(t.flags);
    w.u8((uint8_t)t.size_class);
    for (int32_t d : t.dims) w.i32(d);
    w.i64(m.val_offset[v]);
  }
  w.i64(m.n_vals);
  w.u32((uint32_t)m.num_ops());
  for (size_t oi = 0; oi < m.num_ops(); ++oi) {
    const Op op = m.op(OpId{(uint32_t)oi});
    w.u16((uint16_t)op.kind);
    w.u16(op.sub);
    w.u8(op.law);
    w.u8(op.flags);
    w.u16(op.n_in);
    w.u16(op.n_out);
    w.u16(op.n_regions);
    w.u32(op.first_in);
    w.u32(op.first_out);
    w.u32(op.first_region);
    w.u32(op.aux);
  }
  w.u32((uint32_t)m.operands.size());
  for (ValueId v : m.operands) w.u32(v.v);
  w.u32((uint32_t)m.regions.size());
  for (const Region& r : m.regions) {
    w.u32((uint32_t)r.args.size());
    for (ValueId a : r.args) w.u32(a.v);
    w.u32((uint32_t)r.ops.size());
    for (OpId oi : r.ops) w.u32(oi.v);
  }
  w.u32((uint32_t)m.functions.size());
  for (const Function& f : m.functions) {
    w.u32(f.body.v);
    w.u8((uint8_t)f.role);
    w.u8(f.multi_sweep ? 1 : 0);
    w.u32((uint32_t)f.params.size());
    for (ValueId p : f.params) w.u32(p.v);
    // SLR1 v2: one activity byte per parameter.
    for (size_t k = 0; k < f.params.size(); ++k)
      w.u8(f.param_active.empty() ? 1 : f.param_active[k]);
    w.u32((uint32_t)f.results.size());
    for (ValueId r : f.results) w.u32(r.v);
    w.i64(f.n_adj);
    w.u32(f.n_adj_cells);
    for (int64_t o : f.adj_cell_offset) w.i64(o);
    w.u32((uint32_t)f.val_to_adj_cell.size());
    for (uint32_t c : f.val_to_adj_cell) w.u32(c);
  }
  w.u32((uint32_t)m.pool.size());
  for (double x : m.pool) w.f64(x);
  w.u32((uint32_t)m.sites.size());
  for (const KernelSite& s : m.sites) {
    w.u16(s.opcode);
    w.u8(s.variant);
    w.u8(s.unit_seed ? 1 : 0);
    w.u8(s.n_in);
    w.u8(s.backward ? 1 : 0);
    w.u8(s.stateful || s.make_state ? 1 : 0);
    w.u8(s.may_throw ? 1 : 0);
    uint8_t in_mask = (uint8_t)(s.primal_read_mask & 0x3Fu);
    uint8_t out_mask = (uint8_t)(s.primal_read_mask >> 6);
    if (s.primal_reads) {
      const BackwardPrimalReads r = s.primal_reads(s.variant);
      in_mask = r.input_mask;
      out_mask = r.output_mask;
    }
    w.u8(in_mask);
    w.u8(out_mask);
    // SLR1 v2: the inputs that receive an adjoint (KernelSite::adjoint_mask),
    // and the dynamic-length contract (dyn_lengths, dyn_extent_in,
    // dyn_capacity).
    w.u8(s.adjoint_mask);
    w.u8(s.dyn_lengths);
    w.u8((uint8_t)s.dyn_extent_in);
    w.i64(s.dyn_capacity);
    w.i64(s.scratch_len);
    w.u32((uint32_t)s.idata.size());
    for (int32_t x : s.idata) w.i32(x);
  }
  w.u32((uint32_t)m.messages.size());
  for (const std::string& s : m.messages) w.str(s);
  // SLR1 v2: the message templates, by message index (zero chunks: none).
  for (size_t k = 0; k < m.messages.size(); ++k) {
    static const MessageSpec kNoSpec;
    const MessageSpec& spec =
        k < m.message_specs.size() ? m.message_specs[k] : kNoSpec;
    w.u8((uint8_t)spec.error);
    w.u32((uint32_t)spec.chunks.size());
    for (const std::string& c : spec.chunks) w.str(c);
    w.u32((uint32_t)spec.shapes.size());
    for (const MessageShape& sh : spec.shapes) {
      w.u8((uint8_t)((sh.matrix_leaf ? 1 : 0) | (sh.column_major ? 2 : 0) |
                     (sh.integer ? 4 : 0)));
      w.u32((uint32_t)sh.dims.size());
      for (int64_t d : sh.dims) w.i64(d);
    }
    // Tuple layouts render through the runtime callout only.
    w.u8(spec.items.empty() ? 0 : 1);
  }
  // SLR1 v3: whether to compile the Jacobian entry, and the adjoint cells
  // that it zeroes before each sweep.
  w.u8(jacobian ? 1 : 0);
  w.u32(jacobian ? (uint32_t)jacobian->size() : 0u);
  if (jacobian)
    for (const AdjRange& z : *jacobian) {
      w.i64(z.begin);
      w.i64(z.end);
    }
  // SLR1 v4: per function, the compensation cell of each adjoint cell
  // (Function::comp_cell; kNone: none), empty when no cell has one.
  for (const Function& f : m.functions) {
    w.u32((uint32_t)f.comp_cell.size());
    for (uint32_t c : f.comp_cell) w.u32(c);
  }
  return std::move(w.out);
}

}  // namespace ir
}  // namespace stanli
