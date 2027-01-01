// StanLIR IR builder (Builder) and rollback mark.
#ifndef STANLI_STANLIR_BUILDER_HPP
#define STANLI_STANLIR_BUILDER_HPP

#include <stanli/function_ref.hpp>
#include <stanli/stanlir_module.hpp>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

class Builder {
 public:
  explicit Builder(Module& m) : m_(m) {}
  Module& module() { return m_; }

  // Starts a function and makes its body the current region.
  uint32_t begin_function(FunctionRole role);
  // Attaches this builder to an existing function and its body region.
  void resume_function(uint32_t fn) {
    fn_ = fn;
    region_ = m_.functions[fn].body;
  }
  // A parameter. `static_var` says whether the MIR type is a var; `active`
  // whether it may receive an adjoint (see Function::param_active).
  ValueId param(Type t, bool static_var = true, bool active = true);
  void set_results(const std::vector<ValueId>& results);

  ValueId new_value(Type t);
  void mark_static_var(ValueId v) { m_.types[v.v].flags |= kStaticVar; }
  uint32_t add_site(KernelSite site);
  uint32_t add_message(std::string text);
  uint32_t add_message(const MessageSpec& spec);

  ValueId constant(double x);
  ValueId constant_i32(int32_t x);
  ValueId constant_vec(const std::vector<double>& x);
  ValueId constant_ivec(const std::vector<int32_t>& x);
  ValueId data(Type t, int64_t offset);

  ValueId unary(UnaryOp op, ValueId x);
  // Fmax/Fmin take their law from the operands' kStaticVar; Pow and Div
  // take `law` (PowZeroBaseLaw, DivLaw).
  ValueId binary(BinaryOp op, ValueId a, ValueId b, uint8_t law = 0);
  ValueId fma(ValueId a, ValueId b, ValueId c);
  ValueId cmp(CmpOp op, ValueId a, ValueId b);
  ValueId select(ValueId c, ValueId a, ValueId b);
  ValueId cast(CastOp op, ValueId x);
  ValueId copy(ValueId x);
  ValueId extract(ValueId x, const std::vector<ValueId>& idx);
  ValueId insert(ValueId x, const std::vector<ValueId>& idx, ValueId v);
  // An Insert of kInsertRun: writes v into the contiguous run starting at the
  // I32 scalar start.
  ValueId insert_run(ValueId x, ValueId start, ValueId v);
  ValueId gather(ValueId x, ValueId idx);
  // A Gather of kGatherRun: the n elements of x from the I32 start on.
  ValueId gather_run(ValueId x, ValueId start, int32_t n);
  ValueId scatter_add(ValueId base, ValueId idx, ValueId v);
  // First-class dynamic container ops (non-multiplexed, explicit init kind).
  ValueId dyn_alloc(const std::vector<ValueId>& dims, Elem e = Elem::F64,
                    DynInitKind init = DynInitKind::Zero,
                    ValueId fill_scalar = ValueId{}, bool matrix_leaf = false);
  // Dynamic allocation helper that inherits element type and kMatrixLeaf from
  // `like`. Requires dims.size() == like.rank (throws std::logic_error
  // otherwise).
  ValueId allocate_like(const Type& like, const std::vector<ValueId>& dims,
                        DynInitKind init = DynInitKind::Zero,
                        ValueId fill_scalar = ValueId{});
  ValueId dyn_view(ValueId base, ValueId lo0, ValueId len0, Elem e = Elem::F64);
  ValueId dyn_view_2d(ValueId base, ValueId lo0, ValueId len0, ValueId d0,
                      ValueId d1, Elem e = Elem::F64);
  ValueId dyn_view_nd(ValueId base, ValueId lo0, ValueId len0,
                      const std::vector<ValueId>& dims, Elem e = Elem::F64,
                      bool matrix_leaf = false);
  ValueId dyn_dim(ValueId buf, uint32_t axis);
  ValueId dyn_load(ValueId buf, const std::vector<ValueId>& idx0);
  ValueId dyn_store(ValueId buf, const std::vector<ValueId>& idx0, ValueId val);
  ValueId dyn_gather(ValueId base, ValueId idx0);
  ValueId dyn_scatter_add(ValueId base, ValueId idx0, ValueId vals);
  ValueId dyn_scatter_assign(ValueId base, ValueId idx0, ValueId vals);
  ValueId dyn_materialize(ValueId static_src, Elem e = Elem::F64,
                          bool matrix_leaf = false);
  ValueId dyn_narrow_to_static(ValueId dyn_src, Type static_type);
  ValueId broadcast(ValueId x, Type t);
  ValueId reshape(ValueId x, Type t);
  ValueId concat(const std::vector<ValueId>& parts);
  ValueId reduce(ReduceOp op, ValueId x,
                 SumGrouping grouping = SumGrouping::InOrder,
                 int64_t phase = 0);
  // A Max or Min Reduce with law 0 or kExtremaPropagateNan.
  ValueId reduce_extremum(ReduceOp op, ValueId x, uint8_t law);
  std::vector<ValueId> call_kernel(uint32_t site,
                                   const std::vector<ValueId>& ins,
                                   const std::vector<Type>& outs);
  // A draw from the RNG kernel at `site`: a CallKernel that is an effect,
  // so it runs exactly once, in order, even when its value is unused.
  std::vector<ValueId> rng(uint32_t site, const std::vector<ValueId>& ins,
                           const std::vector<Type>& outs);
  void target_add(ValueId x);
  void reject(const std::string& msg, const std::vector<ValueId>& args = {});
  void fatal_error(const std::string& msg,
                   const std::vector<ValueId>& args = {});
  void print(const std::string& msg, const std::vector<ValueId>& args = {});
  // The same three effects with a Stan message template.
  void message(OpKind kind, const MessageSpec& spec,
               const std::vector<ValueId>& args);
  // A Reject that reports a program stanli cannot lower, not a Stan
  // error. Like CheckIndex it may throw and dead-code elimination keeps it,
  // but it is not an effect: the program need not run for it alone.
  void unsupported_check(const MessageSpec& spec);
  // Throws std::out_of_range unless 1 <= i <= extent (Stan's index rule).
  // Returns the SSA-chained checked index (scalar Elem::I32, aliased to i's
  // storage at layout time so it has zero runtime overhead). A non-empty
  // `label` is Stan Math's name for the indexing, such as "vector[uni]
  // indexing", and the message is Stan's; sub holds its message index plus one.
  ValueId check_index(ValueId i, int64_t extent, const std::string& label = {});

  using ForBody = FunctionRef<std::vector<ValueId>(
      ValueId i, const std::vector<ValueId>& carried)>;
  // for (i in lo:hi), Stan's inclusive bounds; returns the final carried.
  std::vector<ValueId> for_loop(ValueId lo, ValueId hi,
                                const std::vector<ValueId>& init, ForBody body);
  // before(carried) returns {condition, forwarded}; after(forwarded)
  // returns the next carried. Returns the forwarded values of the last
  // `before`, whose condition was false.
  using WhileBefore = FunctionRef<std::pair<ValueId, std::vector<ValueId>>(
      const std::vector<ValueId>& carried)>;
  using WhileAfter =
      FunctionRef<std::vector<ValueId>(const std::vector<ValueId>& forwarded)>;
  std::vector<ValueId> while_loop(const std::vector<ValueId>& init,
                                  WhileBefore before, WhileAfter after);
  using Branch = FunctionRef<std::vector<ValueId>()>;
  std::vector<ValueId> if_else(ValueId c, Branch then_branch,
                               Branch else_branch);

  // Low level: appends an op to the current region.
  OpId emit(OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
            const std::vector<ValueId>& outs, uint32_t aux = 0, uint8_t law = 0,
            uint8_t flags = 0, uint16_t n_regions = 0,
            RegionId first_region = {});
  ValueId emit1(OpKind kind, uint16_t sub, const std::vector<ValueId>& ins,
                Type out, uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0);
  RegionId current_region() const { return region_; }
  void set_region(RegionId r) { region_ = r; }

  // A point that rollback() returns the module and this builder to: the
  // sizes of the module's tables, the current function and region, and the
  // current region's op count. Everything that the builder added since is
  // dropped. It assumes that the module grew only by the builder's
  // appends: new values, ops, regions and table entries, ops at the end
  // of the current region or of regions added since, and parameters of
  // the current function (whose whole record the mark keeps).
  struct Mark {
    size_t types = 0, ops = 0, operands = 0, regions = 0, functions = 0;
    size_t pool = 0, sites = 0, messages = 0, message_specs = 0, idata = 0;
    size_t data_pool = 0, storage_of = 0, region_ops = 0;
    uint32_t fn = kNone;
    RegionId region;
    Function function;
    bool has_observable_effect = false;
  };
  Mark mark() const;
  void rollback(const Mark& at);

  // RAII scope guard that calls rollback() on scope exit unless committed.
  // Same append-only contract as Mark: rollback truncates newly appended
  // table entries, ops at the end of the captured region, and regions added
  // since construction; in-place mutations to pre-existing values or regions
  // are not journaled.
  class Transaction {
   public:
    explicit Transaction(Builder& b) : b_(&b), mark_(b.mark()) {}
    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;
    Transaction(Transaction&& o) noexcept
        : b_(o.b_), mark_(std::move(o.mark_)), committed_(o.committed_) {
      o.b_ = nullptr;
      o.committed_ = true;
    }
    Transaction& operator=(Transaction&&) = delete;
    ~Transaction() {
      if (b_ && !committed_) b_->rollback(mark_);
    }
    void commit() noexcept { committed_ = true; }
    void rollback() {
      if (b_ && !committed_) {
        b_->rollback(mark_);
        committed_ = true;
      }
    }

   private:
    Builder* b_;
    Mark mark_;
    bool committed_ = false;
  };

  // The pool offset of a run of values that this builder added before, or
  // of `x` appended now. A program reads the same data container (a
  // matrix of setup rows, a table of indexes) at many sites, and a copy
  // in the pool for each would grow it far beyond the data. Its values
  // must not be changed in place.
  uint32_t pool_offset(const std::vector<double>& x);

 private:
  uint8_t static_var_of(std::initializer_list<ValueId> ins) const;
  Module& m_;
  uint32_t fn_ = kNone;
  RegionId region_;
  std::unordered_map<uint64_t, std::vector<uint32_t>> pooled_;
};

}  // namespace ir
}  // namespace stanli

#endif
