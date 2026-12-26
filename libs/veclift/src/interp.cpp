// The reference interpreter (see interp.hpp).
#include "veclift/interp.hpp"

#include <cstring>
#include <unordered_map>

namespace veclift {

namespace {
struct Lanes {
  uint64_t l[8];
};
struct ByteTag {
  uint8_t alias = 0;
  bool written = false;
  bool readonly_seen = false;
};
}  // namespace

bool interp(const Function& fn, int W, const uint64_t* args, uint64_t* ret,
            std::string* err, const InterpOptions& opt) {
  auto fail = [err](const char* m) {
    if (err) *err = m;
    return false;
  };
  if (W != fn.lanes || W < 1 || W > 8) return fail("W does not match fn.lanes");
  std::vector<Lanes> v(fn.insts.size());
  // The frame: every Alloca gets its own aligned region.
  // The frame is at most kMaxFrameBytes, as in the backends, so that the
  // offsets fit and the interpreter does not try to allocate gigabytes.
  std::vector<uint32_t> alloca_off(fn.insts.size(), 0);
  uint64_t frame = 0;
  for (size_t i = 0; i < fn.insts.size(); ++i) {
    const Inst& in = fn.insts[i];
    if (in.op != Op::Alloca) continue;
    frame = (frame + in.b - 1) / in.b * in.b;
    if (frame + in.a > kMaxFrameBytes)
      return fail("stack frame larger than 1 GiB");
    alloca_off[i] = (uint32_t)frame;
    frame += in.a;
  }
  std::vector<uint8_t> frame_mem((size_t)frame + 64, 0xA5);
  uint8_t* fbase = frame_mem.data();
  fbase += (64 - (uintptr_t)fbase % 64) % 64;

  const BlockData& entry = fn.blocks[0];
  for (size_t i = 0; i < entry.params.size(); ++i) {
    v[entry.params[i]].l[0] = args[i];
    if (fn.sig.args[i] == Type::I32)
      v[entry.params[i]].l[0] = sem::i32((uint32_t)args[i]);
  }
  uint32_t b = 0;
  uint64_t steps = 0;
  std::vector<Lanes> tmp;
  std::unordered_map<uintptr_t, ByteTag> byte_tags;
  auto check_mem_access = [&](uint8_t* ptr, int nbytes, bool is_st,
                              uint32_t inst_id, const Inst& in) -> bool {
    if (!opt.check_mem_tags) return true;
    const uint8_t cls = alias_class(in);
    const bool ro = !is_st && (in.aux2 & kMemReadonly) != 0;
    const uintptr_t base_addr = (uintptr_t)ptr;
    for (int i = 0; i < nbytes; ++i) {
      ByteTag& t = byte_tags[base_addr + (uintptr_t)i];
      if (cls != 0 && t.alias != 0 && t.alias != cls) {
        if (err)
          *err = "memory tag violation: conflicting alias classes (" +
                 std::to_string(t.alias) + " vs " + std::to_string(cls) +
                 " at v" + std::to_string(inst_id) + ")";
        return false;
      }
      if (is_st && t.readonly_seen) {
        if (err)
          *err = "memory tag violation: store to readonly byte (v" +
                 std::to_string(inst_id) + ")";
        return false;
      }
      if (ro && t.written) {
        if (err)
          *err =
              "memory tag violation: readonly load of previously stored byte "
              "(v" +
              std::to_string(inst_id) + ")";
        return false;
      }
      if (cls != 0) t.alias = cls;
      if (is_st) t.written = true;
      if (ro) t.readonly_seen = true;
    }
    return true;
  };
  while (true) {
    const BlockData& bd = fn.blocks[b];
    for (uint32_t id : bd.insts) {
      if (opt.max_steps && ++steps > opt.max_steps) return fail("step limit");
      const Inst& in = fn.insts[id];
      Lanes& r = v[id];
      const Type lt = sem::lane_type(in.type);
      const int n = is_vector(in.type) ? W : 1;
      switch (in.op) {
        case Op::ConstI32:
        case Op::ConstI64:
        case Op::ConstF64:
          r.l[0] = fn.const_bits(id);
          break;
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::Div:
        case Op::And:
        case Op::Or:
        case Op::Xor:
        case Op::Shl:
        case Op::Lshr:
        case Op::Ashr: {
          const bool scalar_b = fn.insts[in.b].type != in.type;  // i64v shift
          for (int k = 0; k < n; ++k)
            r.l[k] = sem::binop(in.op, lt, v[in.a].l[k],
                                v[in.b].l[scalar_b ? 0 : k]);
          break;
        }
        case Op::Neg:
        case Op::Abs:
        case Op::Sqrt:
        case Op::Floor:
        case Op::Ceil:
        case Op::Trunc:
        case Op::Round:
        case Op::RoundEven:
          for (int k = 0; k < n; ++k)
            r.l[k] = sem::unop(in.op, lt, v[in.a].l[k]);
          break;
        case Op::Fma:
          for (int k = 0; k < n; ++k)
            r.l[k] = sem::fma((FmaKind)in.aux, v[in.a].l[k], v[in.b].l[k],
                              v[in.c].l[k]);
          break;
        case Op::Cmp: {
          const Type st = fn.insts[in.a].type;
          if (st == Type::F64V) {
            for (int k = 0; k < W; ++k)
              r.l[k] =
                  sem::cmp((Cond)in.aux, Type::F64, v[in.a].l[k], v[in.b].l[k])
                      ? ~0ull
                      : 0;
          } else {
            r.l[0] = sem::cmp((Cond)in.aux, st, v[in.a].l[0], v[in.b].l[0]);
          }
          break;
        }
        case Op::Select:
          r = (uint32_t)v[in.a].l[0] ? v[in.b] : v[in.c];
          break;
        case Op::Vselect:
          for (int k = 0; k < W; ++k)
            r.l[k] =
                (v[in.a].l[k] & v[in.b].l[k]) | (~v[in.a].l[k] & v[in.c].l[k]);
          break;
        case Op::Vgather: {
          const uint8_t* base = (const uint8_t*)(uintptr_t)v[in.a].l[0];
          const int64_t disp = (int64_t)(int32_t)in.c;
          for (int k = 0; k < W; ++k) {
            const int64_t off = static_cast<int64_t>(
                static_cast<uint64_t>(v[in.b].l[k]) << in.aux);
            const uint8_t* p = base + off + disp;
            if (!check_mem_access(const_cast<uint8_t*>(p), 8, false, id, in))
              return false;
            std::memcpy(&r.l[k], p, 8);
          }
          break;
        }
        case Op::Bitcast:
          r = v[in.a];
          break;
        case Op::Sext:
        case Op::Zext:
        case Op::Narrow:
        case Op::I32ToF64:
        case Op::I64ToF64:
        case Op::F64ToI32:
        case Op::F64ToI64:
          r.l[0] = sem::convert(in.op, v[in.a].l[0]);
          break;
        case Op::Load:
        case Op::Load8Z:
        case Op::Load16Z:
        case Op::Store:
        case Op::Store8:
        case Op::Store16: {
          const uint8_t* base = (const uint8_t*)(uintptr_t)v[in.a].l[0];
          int64_t off = (in.aux2 & kMemIndexed)
                            ? (int64_t)(v[in.b].l[0] << in.aux)
                            : (int64_t)(int32_t)in.b;
          uint8_t* p = const_cast<uint8_t*>(base) + off;
          if (in.op == Op::Load8Z) {
            if (!check_mem_access(p, 1, false, id, in)) return false;
            uint8_t x;
            std::memcpy(&x, p, 1);
            r.l[0] = (uint64_t)x;
            break;
          }
          if (in.op == Op::Load16Z) {
            if (!check_mem_access(p, 2, false, id, in)) return false;
            uint16_t x;
            std::memcpy(&x, p, 2);
            r.l[0] = (uint64_t)x;
            break;
          }
          if (in.op == Op::Store8) {
            if (!check_mem_access(p, 1, true, id, in)) return false;
            const uint8_t x = (uint8_t)v[in.c].l[0];
            std::memcpy(p, &x, 1);
            break;
          }
          if (in.op == Op::Store16) {
            if (!check_mem_access(p, 2, true, id, in)) return false;
            const uint16_t x = (uint16_t)v[in.c].l[0];
            std::memcpy(p, &x, 2);
            break;
          }
          const Type lane = sem::lane_type(in.type);
          const int sz = lane == Type::I32 ? 4 : 8;
          const int cnt = is_vector(in.type) ? W : 1;
          if (!check_mem_access(p, sz * cnt, in.op != Op::Load, id, in))
            return false;
          if (in.op == Op::Load) {
            for (int k = 0; k < cnt; ++k) {
              if (sz == 4) {
                uint32_t x;
                std::memcpy(&x, p + 4 * k, 4);
                r.l[k] = sem::i32(x);
              } else {
                std::memcpy(&r.l[k], p + 8 * k, 8);
              }
            }
          } else {
            for (int k = 0; k < cnt; ++k) {
              if (sz == 4) {
                const uint32_t x = (uint32_t)v[in.c].l[k];
                std::memcpy(p + 4 * k, &x, 4);
              } else {
                std::memcpy(p + 8 * k, &v[in.c].l[k], 8);
              }
            }
          }
          break;
        }
        case Op::Alloca:
          r.l[0] = (uint64_t)(uintptr_t)(fbase + alloca_off[id]);
          break;
        case Op::Call: {
          const void* f = fn.call_target(in);
          Thunk t = nullptr;
          for (const auto& p : opt.thunks)
            if (p.first == f) t = p.second;
          if (!t) return fail("no thunk for a called function");
          uint64_t a[64];
          if (in.b > 64) return fail("too many call arguments");
          const uint32_t* ca = fn.call_args(in);
          for (uint32_t k = 0; k < in.b; ++k) a[k] = v[ca[k]].l[0];
          r.l[0] = t(a);
          if (in.type == Type::I32) r.l[0] = sem::i32((uint32_t)r.l[0]);
          break;
        }
        case Op::Vsplat:
          for (int k = 0; k < W; ++k) r.l[k] = v[in.a].l[0];
          break;
        case Op::Vextract:
          r.l[0] = v[in.a].l[in.aux];
          break;
        case Op::Vinsert:
          r = v[in.a];
          r.l[in.aux] = v[in.b].l[0];
          break;
        case Op::Vhadd: {
          Lanes t = v[in.a];
          for (int w = W; w > 1; w /= 2)
            for (int k = 0; k < w / 2; ++k)
              t.l[k] = sem::binop(Op::Add, Type::F64, t.l[k], t.l[k + w / 2]);
          r.l[0] = t.l[0];
          break;
        }
        case Op::Vany:
        case Op::Vall: {
          bool any = false, all = true;
          for (int k = 0; k < W; ++k) {
            any |= v[in.a].l[k] != 0;
            all &= v[in.a].l[k] != 0;
          }
          r.l[0] = in.op == Op::Vany ? any : all;
          break;
        }
        case Op::Vmovemask: {
          uint32_t mask = 0;
          for (int k = 0; k < W; ++k)
            mask |= (uint32_t)((v[in.a].l[k] >> 63) << k);
          r.l[0] = sem::i32(mask);
          break;
        }
        case Op::Br:
        case Op::BrCond: {
          Function::Edge e[2];
          fn.succs(in, e);
          const Function::Edge& ed =
              in.op == Op::Br || (uint32_t)v[in.a].l[0] ? e[0] : e[1];
          tmp.resize(ed.n);
          for (uint32_t k = 0; k < ed.n; ++k) tmp[k] = v[ed.args[k]];
          const BlockData& tb = fn.blocks[ed.block];
          for (uint32_t k = 0; k < ed.n; ++k) v[tb.params[k]] = tmp[k];
          b = ed.block;
          break;
        }
        case Op::Ret:
          if (ret) *ret = in.a != kNone ? v[in.a].l[0] : 0;
          return true;
        case Op::TrapIf:
          if ((uint32_t)v[in.a].l[0] == 0) break;
          if (ret)
            *ret = fn.sig.ret == Type::I32 ? sem::i32(in.b)
                                           : (uint64_t)(int64_t)(int32_t)in.b;
          return true;
        case Op::Param:
        case Op::NumOps:
          return fail("bad instruction");
      }
    }
  }
}

}  // namespace veclift
