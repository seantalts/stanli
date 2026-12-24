open Std

(* Stateless, single-pass binary/base64 encoder for portable MIR v6
   (compiler/portable_ir/SCHEMA.md) from explicit Stanli_ir.program values.
   Zero env threading, zero u32 backpatching, and zero speculative buffer
   rewinding; else-if chains are emitted iteratively so deep chains stay
   stack-safe in native code and QuickJS. *)

exception Not_supported = Stanli_ir.Not_supported

let tuple_leaf_name = Stanli_ir.tuple_leaf_name
let scalar_ad = Stanli_ir.scalar_ad
let strip_arrays = Stanli_ir.strip_arrays
let write_array_section = Stanli_ir.write_array_section

type writer = {mutable buf: bytes; mutable len: int}

let create_writer capacity =
  {buf= Stdlib.Bytes.create (Int.max 16 capacity); len= 0}

let ensure_space w extra =
  let max_len = Sys.max_string_length in
  if extra < 0 || extra > max_len - w.len then
    invalid_arg "portable MIR: payload exceeds maximum buffer size";
  let needed = w.len + extra in
  let cap = Stdlib.Bytes.length w.buf in
  if needed > cap then (
    let half_max = max_len / 2 in
    let new_cap = ref cap in
    while !new_cap < needed do
      new_cap := if !new_cap >= half_max then max_len else !new_cap * 2
    done;
    let next = Stdlib.Bytes.create !new_cap in
    Stdlib.Bytes.blit w.buf 0 next 0 w.len;
    w.buf <- next)

let add_u8 w value =
  if value < 0 || value > 0xff then invalid_arg "portable MIR: invalid u8";
  ensure_space w 1;
  Stdlib.Bytes.set w.buf w.len (Stdlib.Char.chr value);
  w.len <- w.len + 1

let add_u32 w value =
  if value < 0 || Int64.of_int value > 0xffff_ffffL then
    invalid_arg "portable MIR: invalid u32";
  ensure_space w 4;
  let pos = w.len in
  Stdlib.Bytes.set w.buf pos (Stdlib.Char.chr (value land 0xff));
  Stdlib.Bytes.set w.buf (pos + 1) (Stdlib.Char.chr ((value lsr 8) land 0xff));
  Stdlib.Bytes.set w.buf (pos + 2) (Stdlib.Char.chr ((value lsr 16) land 0xff));
  Stdlib.Bytes.set w.buf (pos + 3) (Stdlib.Char.chr ((value lsr 24) land 0xff));
  w.len <- pos + 4

let add_i32 w value =
  ensure_space w 4;
  let pos = w.len in
  for shift = 0 to 3 do
    Stdlib.Bytes.set w.buf (pos + shift)
      (Stdlib.Char.chr
         Int32.(to_int (logand (shift_right_logical value (shift * 8)) 0xffl)))
  done;
  w.len <- pos + 4

let add_i64_bits w value =
  let value = Int64.bits_of_float value in
  ensure_space w 8;
  let pos = w.len in
  for shift = 0 to 7 do
    Stdlib.Bytes.set w.buf (pos + shift)
      (Stdlib.Char.chr
         Int64.(to_int (logand (shift_right_logical value (shift * 8)) 0xffL)))
  done;
  w.len <- pos + 8

let validate_utf8 string =
  let length = String.length string in
  let continuation byte = byte land 0xc0 = 0x80 in
  let require condition =
    if not condition then invalid_arg "portable MIR: invalid UTF-8" in
  let rec loop i =
    if i < length then
      let byte = Char.code string.[i] in
      if byte < 0x80 then loop (i + 1)
      else if byte >= 0xc2 && byte <= 0xdf then (
        require (i + 1 < length && continuation (Char.code string.[i + 1]));
        loop (i + 2))
      else if byte >= 0xe0 && byte <= 0xef then (
        require (i + 2 < length);
        let second = Char.code string.[i + 1] in
        let third = Char.code string.[i + 2] in
        require (continuation third);
        require
          (if byte = 0xe0 then second >= 0xa0 && second <= 0xbf
           else if byte = 0xed then second >= 0x80 && second <= 0x9f
           else continuation second);
        loop (i + 3))
      else if byte >= 0xf0 && byte <= 0xf4 then (
        require (i + 3 < length);
        let second = Char.code string.[i + 1] in
        let third = Char.code string.[i + 2] in
        let fourth = Char.code string.[i + 3] in
        require (continuation third && continuation fourth);
        require
          (if byte = 0xf0 then second >= 0x90 && second <= 0xbf
           else if byte = 0xf4 then second >= 0x80 && second <= 0x8f
           else continuation second);
        loop (i + 4))
      else invalid_arg "portable MIR: invalid UTF-8" in
  loop 0

let add_string w string =
  validate_utf8 string;
  let n = String.length string in
  add_u32 w n;
  if n > 0 then (
    ensure_space w n;
    Stdlib.Bytes.blit_string string 0 w.buf w.len n;
    w.len <- w.len + n)

let add_empty_string w = add_u32 w 0
let add_bool w value = add_u8 w (if value then 1 else 0)

let add_list add_item w items =
  add_u32 w (List.length items);
  List.iter items ~f:(add_item w)

let add_optional add_value w = function
  | None -> add_u8 w 0
  | Some value ->
      add_u8 w 1;
      add_value w value

let leaf_tag = function
  | Stanli_ir.Unknown -> Portable_mir_tags.leaf_unknown
  | Int -> Portable_mir_tags.leaf_int
  | Real -> Portable_mir_tags.leaf_real
  | Complex -> Portable_mir_tags.leaf_complex
  | Vector -> Portable_mir_tags.leaf_vector
  | RowVector -> Portable_mir_tags.leaf_row_vector
  | Matrix -> Portable_mir_tags.leaf_matrix

let suffix_tag = function
  | Stanli_ir.FnPlain -> Portable_mir_tags.suffix_plain
  | FnRng -> Portable_mir_tags.suffix_rng
  | FnLpdf -> Portable_mir_tags.suffix_lpdf
  | FnLpmf -> Portable_mir_tags.suffix_lpmf
  | FnTarget -> Portable_mir_tags.suffix_target
  | FnJacobian -> Portable_mir_tags.suffix_jacobian

let write_unsized_view w (view : Stanli_ir.unsized_view) =
  add_u8 w view.depth;
  add_u8 w (leaf_tag view.leaf)

let write_expr_meta w (meta : Stanli_ir.expr_meta) =
  write_unsized_view w meta.unsized;
  add_bool w meta.data_only;
  add_bool w meta.promoted;
  add_string w meta.raw

let write_fun_kind_header w = function
  | Stanli_ir.StanLib (name, suffix) ->
      add_u8 w Portable_mir_tags.lib_stan_lib;
      add_string w name;
      add_u8 w (suffix_tag suffix)
  | Internal name ->
      add_u8 w Portable_mir_tags.lib_internal;
      add_string w name;
      add_u8 w Portable_mir_tags.suffix_plain
  | UserDefined (name, suffix) ->
      add_u8 w Portable_mir_tags.lib_user_defined;
      add_string w name;
      add_u8 w (suffix_tag suffix)

let rec write_expr w (expr : Stanli_ir.expr) =
  (match expr.desc with
  | Stanli_ir.Var (name, None) ->
      add_u8 w Portable_mir_tags.expr_var;
      add_string w name;
      add_u8 w 0
  | Var (name, Some ft) ->
      add_u8 w Portable_mir_tags.expr_var;
      add_string w name;
      add_u8 w 1;
      add_list write_unsized_view w ft.args;
      add_u8 w (suffix_tag ft.suffix);
      add_bool w ft.propto
  | LitInt value ->
      add_u8 w Portable_mir_tags.expr_lit_int;
      add_i32 w value
  | LitReal value ->
      add_u8 w Portable_mir_tags.expr_lit_real;
      add_i64_bits w value
  | LitStr value ->
      add_u8 w Portable_mir_tags.expr_lit_str;
      add_string w value
  | FunApp {kind; propto; args} ->
      add_u8 w Portable_mir_tags.expr_fun_app;
      write_fun_kind_header w kind;
      add_bool w propto;
      add_list write_expr w args
  | Indexed args ->
      add_u8 w Portable_mir_tags.expr_indexed;
      add_list write_expr w args
  | TernaryIf (c, t, f) ->
      add_u8 w Portable_mir_tags.expr_ternary_if;
      add_u32 w 3;
      write_expr w c;
      write_expr w t;
      write_expr w f
  | EOr (lhs, rhs) ->
      add_u8 w Portable_mir_tags.expr_e_or;
      add_u32 w 2;
      write_expr w lhs;
      write_expr w rhs
  | EAnd (lhs, rhs) ->
      add_u8 w Portable_mir_tags.expr_e_and;
      add_u32 w 2;
      write_expr w lhs;
      write_expr w rhs
  | Unsupported -> add_u8 w Portable_mir_tags.expr_unsupported
  | IndexAll ->
      add_u8 w Portable_mir_tags.expr_index_all;
      add_u32 w 0
  | IndexSingle e ->
      add_u8 w Portable_mir_tags.expr_index_single;
      add_u32 w 1;
      write_expr w e
  | IndexUpfrom e ->
      add_u8 w Portable_mir_tags.expr_index_upfrom;
      add_u32 w 1;
      write_expr w e
  | IndexBetween (lo, hi) ->
      add_u8 w Portable_mir_tags.expr_index_between;
      add_u32 w 2;
      write_expr w lo;
      write_expr w hi
  | IndexMulti e ->
      add_u8 w Portable_mir_tags.expr_index_multi;
      add_u32 w 1;
      write_expr w e);
  write_expr_meta w expr.meta

let rec write_sized w (s : Stanli_ir.sized_type) =
  add_string w s.base;
  add_list write_expr w s.dims;
  add_string w s.elem_base;
  add_string w s.raw;
  Option.iter s.components ~f:(add_list write_sized w)

let write_transform w =
  let atom tag raw =
    add_u8 w tag;
    add_u32 w 0;
    add_string w raw in
  let unary tag arg =
    add_u8 w tag;
    add_u32 w 1;
    write_expr w arg;
    add_empty_string w in
  let binary tag first second =
    add_u8 w tag;
    add_u32 w 2;
    write_expr w first;
    write_expr w second;
    add_empty_string w in
  function
  | Stanli_ir.Identity -> atom Portable_mir_tags.transform_identity "Identity"
  | Lower arg -> unary Portable_mir_tags.transform_lower arg
  | Upper arg -> unary Portable_mir_tags.transform_upper arg
  | LowerUpper (lo, hi) ->
      binary Portable_mir_tags.transform_lower_upper lo hi
  | Offset arg -> unary Portable_mir_tags.transform_offset arg
  | Multiplier arg -> unary Portable_mir_tags.transform_multiplier arg
  | OffsetMultiplier (off, mul) ->
      binary Portable_mir_tags.transform_offset_multiplier off mul
  | Simplex -> atom Portable_mir_tags.transform_simplex "Simplex"
  | Ordered -> atom Portable_mir_tags.transform_ordered "Ordered"
  | PositiveOrdered ->
      atom Portable_mir_tags.transform_positive_ordered "PositiveOrdered"
  | CholeskyCorr ->
      atom Portable_mir_tags.transform_cholesky_corr "CholeskyCorr"
  | UnitVector -> atom Portable_mir_tags.transform_unit_vector "UnitVector"
  | SumToZero -> atom Portable_mir_tags.transform_sum_to_zero "SumToZero"
  | Correlation -> atom Portable_mir_tags.transform_correlation "Correlation"
  | Covariance -> atom Portable_mir_tags.transform_covariance "Covariance"
  | CholeskyCov -> atom Portable_mir_tags.transform_cholesky_cov "CholeskyCov"
  | StochasticColumn ->
      atom Portable_mir_tags.transform_stochastic_column "StochasticColumn"
  | StochasticRow ->
      atom Portable_mir_tags.transform_stochastic_row "StochasticRow"
  | Unsupported raw -> atom Portable_mir_tags.transform_unsupported raw

let write_decl_type w = function
  | Stanli_ir.Sized sized ->
      add_u8 w Portable_mir_tags.decl_sized;
      write_sized w sized
  | Unsized (view, raw) ->
      add_u8 w Portable_mir_tags.decl_unsized;
      write_unsized_view w view;
      add_string w raw

let rec add_print_item w = function
  | Stanli_ir.Print_arg -> add_u8 w Portable_mir_tags.print_item_arg
  | Print_tuple (depth, components) ->
      add_u8 w Portable_mir_tags.print_item_tuple;
      add_u8 w depth;
      add_list add_print_item w components

let write_payload w = function
  | Stanli_ir.Payload_none -> add_u8 w Portable_mir_tags.stmt_payload_none
  | Payload_check {trans; var_name; value} ->
      add_u8 w Portable_mir_tags.stmt_payload_check;
      write_transform w trans;
      add_string w var_name;
      write_expr w value
  | Payload_write_param {unconstrain; value} ->
      add_u8 w Portable_mir_tags.stmt_payload_write_param;
      add_optional write_transform w unconstrain;
      write_expr w value
  | Payload_print_layout layout ->
      add_u8 w Portable_mir_tags.stmt_payload_print_layout;
      add_list add_print_item w layout

let rec write_stmt w (stmt : Stanli_ir.stmt) =
  match stmt with
  | Stanli_ir.Decl {id; typ; data_only; init; read_transform; read_dims} ->
      add_u8 w Portable_mir_tags.stmt_decl;
      add_string w id;
      write_decl_type w typ;
      add_bool w data_only;
      add_optional write_expr w init;
      add_optional write_transform w read_transform;
      add_list write_expr w read_dims;
      add_empty_string w
  | Assignment {lhs; indices; rhs} ->
      add_u8 w Portable_mir_tags.stmt_assignment;
      add_string w lhs;
      add_list write_expr w indices;
      write_expr w rhs;
      add_empty_string w
  | MultiAssign {targets; call} ->
      add_u8 w Portable_mir_tags.stmt_multi_assign;
      add_list add_string w targets;
      write_expr w call;
      add_empty_string w
  | TargetPE expr ->
      add_u8 w Portable_mir_tags.stmt_target_pe;
      write_expr w expr;
      add_empty_string w
  | JacobianPE expr ->
      add_u8 w Portable_mir_tags.stmt_jacobian_pe;
      write_expr w expr;
      add_empty_string w
  | Block body ->
      add_u8 w Portable_mir_tags.stmt_block;
      add_list write_stmt w body;
      add_empty_string w
  | SList body ->
      add_u8 w Portable_mir_tags.stmt_s_list;
      add_list write_stmt w body;
      add_empty_string w
  | For {loopvar; lower; upper; body} ->
      add_u8 w Portable_mir_tags.stmt_for;
      add_string w loopvar;
      write_expr w lower;
      write_expr w upper;
      add_u32 w 1;
      write_stmt w body;
      add_empty_string w
  | IfElse _ -> write_if_chain w stmt
  | While {cond; body} ->
      add_u8 w Portable_mir_tags.stmt_while;
      write_expr w cond;
      add_u32 w 1;
      write_stmt w body;
      add_empty_string w
  | NRFunApp {kind; args; payload} ->
      add_u8 w Portable_mir_tags.stmt_nr_fun_app;
      write_fun_kind_header w kind;
      add_list write_expr w args;
      write_payload w payload;
      add_empty_string w
  | Return values ->
      add_u8 w Portable_mir_tags.stmt_return;
      add_list write_expr w values;
      add_empty_string w
  | Break -> add_u8 w Portable_mir_tags.stmt_break
  | Continue -> add_u8 w Portable_mir_tags.stmt_continue
  | Skip ->
      add_u8 w Portable_mir_tags.stmt_skip;
      add_empty_string w
  | Unsupported raw ->
      add_u8 w Portable_mir_tags.stmt_unsupported;
      add_string w raw

(* Iterative else-if chain emission: zero recursion down the chain and zero
   backpatching (every wrapped single-statement Block has count 1). *)
and write_if_chain w (stmt : Stanli_ir.stmt) =
  let open_count = ref 0 in
  let current = ref stmt in
  let more = ref true in
  while !more do
    more := false;
    match !current with
    | Stanli_ir.IfElse {cond; then_branch; else_branch} -> (
        add_u8 w Portable_mir_tags.stmt_if_else;
        write_expr w cond;
        add_u32 w (if Option.is_some else_branch then 2 else 1);
        write_stmt w then_branch;
        incr open_count;
        match else_branch with
        | None -> ()
        | Some (IfElse _ as next) ->
            current := next;
            more := true
        | Some (Block [IfElse _ as next]) ->
            add_u8 w Portable_mir_tags.stmt_block;
            add_u32 w 1;
            incr open_count;
            current := next;
            more := true
        | Some other -> write_stmt w other)
    | other -> write_stmt w other
  done;
  for _ = 1 to !open_count do
    add_empty_string w
  done

let write_fun w (fn : Stanli_ir.fun_def) =
  add_string w fn.name;
  add_list add_string w fn.arg_names;
  add_list write_unsized_view w fn.arg_views;
  add_list add_bool w fn.arg_data_only;
  add_list write_unsized_view w fn.results;
  add_list write_stmt w fn.body;
  add_list
    (fun b (a : Stanli_ir.fun_annotation) ->
      add_string b a.name;
      add_list add_string b a.args)
    w fn.annotations

let block_tag = function
  | Stanli_ir.Parameters -> Portable_mir_tags.block_parameters
  | TransformedParameters -> Portable_mir_tags.block_transformed_parameters
  | GeneratedQuantities -> Portable_mir_tags.block_generated_quantities

let base64_alphabet =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"

let encode_envelope (w : writer) =
  let length = w.len in
  if length > Portable_mir_tags.envelope_max_payload_bytes then
    invalid_arg "portable MIR: payload exceeds envelope limit";
  let input = w.buf in
  let magic = Portable_mir_tags.magic_v6 in
  let magic_len = Portable_mir_tags.magic_size in
  let out_len = magic_len + ((length + 2) / 3 * 4) in
  let output = Stdlib.Bytes.create out_len in
  Stdlib.Bytes.blit_string magic 0 output 0 magic_len;
  let pos = ref magic_len in
  let emit value =
    Stdlib.Bytes.set output !pos base64_alphabet.[value];
    incr pos in
  let rec loop offset =
    if offset + 3 <= length then (
      let a = Char.code (Stdlib.Bytes.get input offset) in
      let b = Char.code (Stdlib.Bytes.get input (offset + 1)) in
      let c = Char.code (Stdlib.Bytes.get input (offset + 2)) in
      emit (a lsr 2);
      emit (((a land 0x03) lsl 4) lor (b lsr 4));
      emit (((b land 0x0f) lsl 2) lor (c lsr 6));
      emit (c land 0x3f);
      loop (offset + 3))
    else if offset < length then (
      let a = Char.code (Stdlib.Bytes.get input offset) in
      emit (a lsr 2);
      if offset + 1 < length then (
        let b = Char.code (Stdlib.Bytes.get input (offset + 1)) in
        emit (((a land 0x03) lsl 4) lor (b lsr 4));
        emit ((b land 0x0f) lsl 2);
        Stdlib.Bytes.set output !pos '=')
      else (
        emit ((a land 0x03) lsl 4);
        Stdlib.Bytes.set output !pos '=';
        Stdlib.Bytes.set output (!pos + 1) '=')) in
  loop 0;
  Stdlib.Bytes.unsafe_to_string output

let encode (program : Stanli_ir.program) =
  let w = create_writer 32768 in
  add_list
    (fun b (v : Stanli_ir.input_var) ->
      add_string b v.name;
      write_sized b v.typ)
    w program.input_vars;
  add_list write_stmt w program.prepare_data;
  add_list write_stmt w program.log_prob;
  let n_before = List.length program.wa_before_tp in
  let n_tp = List.length program.wa_tp in
  let n_gq = List.length program.wa_gq in
  add_u32 w (n_before + n_tp + n_gq);
  List.iter program.wa_before_tp ~f:(write_stmt w);
  List.iter program.wa_tp ~f:(write_stmt w);
  List.iter program.wa_gq ~f:(write_stmt w);
  add_u32 w n_before;
  add_u32 w (n_before + n_tp);
  add_list write_fun w program.fun_defs;
  add_list
    (fun b (v : Stanli_ir.output_var) ->
      add_string b v.name;
      add_u8 b (block_tag v.block);
      write_sized b v.constrained_type;
      add_list add_string b v.annotations)
    w program.output_vars;
  add_list write_stmt w program.transform_inits;
  add_list
    (fun b (leaf : Stanli_ir.tuple_leaf) ->
      add_string b leaf.variable;
      add_string b leaf.base;
      add_list
        (fun c (slot : Stanli_ir.tuple_slot) ->
          add_u32 c slot.before;
          add_u32 c slot.component)
        b leaf.path)
    w program.tuple_leaves;
  encode_envelope w
