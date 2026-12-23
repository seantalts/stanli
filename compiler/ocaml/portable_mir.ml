open Std
open Middle

(* How print, reject and fatal_error print their arguments: one argument as
   itself, or an array of tuples of the given depth whose leaves are the
   following arguments. *)
type print_item = Print_arg | Print_tuple of int * print_item list

(* The leaf variables of each tuple temporary declared so far in scope: a call
   returning a tuple that the compiler did not inline is assigned to such a
   temporary and read only through its components. *)
type env = (string * UnsizedType.t) list String.Map.t

exception Not_supported of string

let sexp_string sexp =
  let buffer = Buffer.create 128 in
  let rec write = function
    | Sexplib0.Sexp.Atom atom ->
        Buffer.add_string buffer
          (Sexplib0.Sexp.to_string_mach (Sexplib0.Sexp.Atom atom))
    | List children ->
        Buffer.add_char buffer '(';
        List.iteri children ~f:(fun index child ->
            if index > 0 then Buffer.add_char buffer ' ';
            write child);
        Buffer.add_char buffer ')' in
  write sexp;
  Buffer.contents buffer

let raw_unsized t = sexp_string (UnsizedType.sexp_of_t t)

let raw_expr_pattern pattern =
  sexp_string (Expr.Pattern.sexp_of_t Expr.Typed.sexp_of_t pattern)

let raw_internal internal =
  sexp_string (Internal_fun.sexp_of_t Expr.Typed.sexp_of_t internal)

let raw_sized sized =
  sexp_string (SizedType.sexp_of_t Expr.Typed.sexp_of_t sized)

let raw_stmt stmt = sexp_string (Stmt.Located.sexp_of_t stmt)

let raw_transform transform =
  sexp_string (Transformation.sexp_of_t Expr.Typed.sexp_of_t transform)

let is_data_only = function UnsizedType.DataOnly -> true | _ -> false

let has_tuple = UnsizedType.contains_tuple

(* A tuple leaf's variable: the tuple variable's name followed by each
   component index from the outermost tuple level, as CmdStan names it:
   tuple_leaf_name "x" [2; 1] is "x.2.1". *)
let tuple_leaf_name base components =
  String.concat ~sep:""
    (base :: List.map components ~f:(fun c -> "." ^ Int.to_string c))

(* The autodiff level of one leaf variable: autodiffable when any component
   of a tuple level is. *)
let rec scalar_ad = function
  | UnsizedType.TupleAD levels ->
      if
        List.exists levels ~f:(fun l ->
            match scalar_ad l with
            | UnsizedType.AutoDiffable -> true
            | _ -> false)
      then UnsizedType.AutoDiffable
      else DataOnly
  | level -> level

let parse_int32 spelling =
  try Int32.of_string spelling
  with _ -> invalid_arg ("portable MIR: invalid int32 literal " ^ spelling)

let float_of_literal spelling =
  try Float.of_string spelling
  with _ -> invalid_arg ("portable MIR: invalid real literal " ^ spelling)

let internal_name : Expr.Typed.t Internal_fun.t -> string = function
  | Internal_fun.FnLength -> "FnLength"
  | FnMakeArray -> "FnMakeArray"
  | FnMakeTuple -> "FnMakeTuple"
  | FnMakeRowVec -> "FnMakeRowVec"
  | FnInf -> "FnInf"
  | FnNegInf -> "FnNegInf"
  | FnReadData -> "FnReadData"
  | FnReadDeserializer -> "FnReadDeserializer"
  | FnReadParam _ -> "FnReadParam"
  | FnWriteParam _ -> "FnWriteParam"
  | FnValidateSize -> "FnValidateSize"
  | FnValidateSizePositive -> "FnValidateSizePositive"
  | FnValidateSizeUnitVector -> "FnValidateSizeUnitVector"
  | FnCheck _ -> "FnCheck"
  | FnPrint -> "FnPrint"
  | FnReject -> "FnReject"
  | FnFatalError -> "FnFatalError"
  | FnResizeToMatch -> "FnResizeToMatch"
  | FnNaN -> "FnNaN"
  | FnDeepCopy -> "FnDeepCopy"
  | FnToRef -> "FnToRef"
  | FnReturnSoA _ -> "FnReturnSoA"
  | FnReadWriteEventsOpenCL _ -> "FnReadWriteEventsOpenCL"

let internal_has_payload : Expr.Typed.t Internal_fun.t -> bool = function
  | Internal_fun.FnReadParam _ | FnWriteParam _ | FnCheck _
   |FnReadWriteEventsOpenCL _ | FnReturnSoA _ ->
      true
  | FnLength | FnMakeArray | FnMakeTuple | FnMakeRowVec | FnInf | FnNegInf
   |FnReadData | FnReadDeserializer | FnValidateSize | FnValidateSizePositive
   |FnValidateSizeUnitVector | FnPrint | FnReject | FnFatalError
   |FnResizeToMatch | FnNaN | FnDeepCopy | FnToRef ->
      false

let propto = function
  | Fun_kind.FnDist (_, Unnormalized) -> true
  | FnPlain | FnRng | FnDist (_, Normalized) | FnTarget | FnJacobian -> false

(* Operators keep the StanLib spelling they had before stanc3 gave them their
   own function kind, so portable MIR is unchanged. *)
let operator_name op = Sexplib0.Sexp.to_string (Operator.sexp_of_t op) ^ "__"

let suffix_tag : Fun_kind.suffix -> int = function
  | Fun_kind.FnPlain -> Portable_mir_tags.suffix_plain
  | FnRng -> Portable_mir_tags.suffix_rng
  | FnDist (Density, _) -> Portable_mir_tags.suffix_lpdf
  | FnDist (Mass, _) -> Portable_mir_tags.suffix_lpmf
  | FnTarget -> Portable_mir_tags.suffix_target
  | FnJacobian -> Portable_mir_tags.suffix_jacobian

(* The encoder reads the MIR that Stanli_tuples.scalarize writes, in which a
   tuple remains only in three forms: a flat temporary of two or more
   components, bound to a call and read through its projections; the flat
   tuple that a function returns; and an array of tuples printed whole. *)

(* The component types of a flat tuple of two or more non-tuple
   components. *)
let flat_components = function
  | UnsizedType.UTuple (_ :: _ :: _ as components)
    when not (List.exists components ~f:has_tuple) ->
      Some components
  | _ -> None

(* The same for a declared type. Stanli_tuples declares its temporaries
   unsized; stanc3's function inlining, which runs after it, declares the
   variable that receives an inlined tuple return with sizes. *)
let flat_decl_components = function
  | Type.Unsized typ ->
      Option.map (flat_components typ)
        ~f:(List.map ~f:(fun c -> Type.Unsized c))
  | Sized (SizedType.STuple (_ :: _ :: _ as components))
    when not (List.exists components ~f:SizedType.contains_tuple) ->
      Some (List.map components ~f:(fun c -> Type.Sized c))
  | Sized _ -> None

(* The values of a returned flat tuple, or the one returned value. None when
   the value is some other tuple. *)
let return_values (expr : Expr.Typed.t) =
  match expr.pattern with
  | FunApp (CompilerInternal FnMakeTuple, values)
    when Option.is_some (flat_components expr.meta.type_) ->
      Some values
  | _ when has_tuple expr.meta.type_ -> None
  | _ -> Some [expr]

(* The array depth of a type and the type of its elements. *)
let rec strip_arrays depth = function
  | UnsizedType.UArray inner -> strip_arrays (depth + 1) inner
  | typ -> (depth, typ)

let is_tuple_item = function
  | Print_arg -> false
  | Print_tuple _ -> true

(* Once the compiler passes a tuple argument as one argument per leaf, two
   definitions stanc3 told apart, f(tuple(real, real)) and f(real, real), can
   take the same arguments. Distinct stanc3 signatures otherwise stay
   distinct, so equal argument types among definitions with bodies can only
   come from that split. *)
let check_split_overloads (functions : Stmt.Located.t Program.fun_def list) =
  let defined =
    List.filter_map functions ~f:(fun (fn : Stmt.Located.t Program.fun_def) ->
        Option.map fn.fdbody ~f:(fun _ ->
            (fn.fdname, List.map fn.fdargs ~f:(fun (_, _, typ) -> typ)))) in
  let rec scan = function
    | [] -> ()
    | (name, types) :: rest ->
        if
          List.exists rest ~f:(fun (other, other_types) ->
              String.equal name other
              && List.equal ~eq:UnsizedType.equal types other_types)
        then
          raise
            (Not_supported
               ("user function " ^ name
           ^ " has overloads that are the same once their tuple arguments \
              are split into components; rename one of them"))
        else scan rest in
  scan defined

(* Portable MIR is a canonical ASCII envelope around a small fixed-layout
   binary payload. The envelope keeps the existing native, subprocess, V8,
   worker, and C-string transports byte-safe; the payload keeps decoding
   allocation-light. Multibyte scalars are little-endian, strings and lists
   carry uint32 byte/item counts, and sum types carry one-byte tags followed
   only by fields active for that tag. *)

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

let write_u32_at buf pos value =
  if value < 0 || Int64.of_int value > 0xffff_ffffL then
    invalid_arg "portable MIR: invalid u32";
  Stdlib.Bytes.set buf pos (Stdlib.Char.chr (value land 0xff));
  Stdlib.Bytes.set buf (pos + 1) (Stdlib.Char.chr ((value lsr 8) land 0xff));
  Stdlib.Bytes.set buf (pos + 2) (Stdlib.Char.chr ((value lsr 16) land 0xff));
  Stdlib.Bytes.set buf (pos + 3) (Stdlib.Char.chr ((value lsr 24) land 0xff))

let add_u32 w value =
  ensure_space w 4;
  write_u32_at w.buf w.len value;
  w.len <- w.len + 4

let reserve_u32 w =
  let pos = w.len in
  ensure_space w 4;
  w.len <- pos + 4;
  pos

let patch_u32 w pos value = write_u32_at w.buf pos value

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

(* A tuple type is written as Unknown: after the compiler splits tuples, a
   procedure holds none, and the expression's raw spells the stanc3 type. *)
let unsized_leaf_tag = function
  | UnsizedType.UInt -> Portable_mir_tags.leaf_int
  | UReal -> Portable_mir_tags.leaf_real
  | UComplex -> Portable_mir_tags.leaf_complex
  | UVector -> Portable_mir_tags.leaf_vector
  | URowVector -> Portable_mir_tags.leaf_row_vector
  | UMatrix -> Portable_mir_tags.leaf_matrix
  | UTuple _ | UComplexVector | UComplexRowVector | UComplexMatrix | UFun _
   |UMathLibraryFunction ->
      Portable_mir_tags.leaf_unknown
  | UArray _ -> assert false

let unsized_depth_and_tag typ =
  let rec unwind depth = function
    | UnsizedType.UArray inner ->
        if depth = 255 then
          invalid_arg "portable MIR: unsized array nesting exceeds 255";
        unwind (depth + 1) inner
    | leaf -> (depth, unsized_leaf_tag leaf) in
  unwind 0 typ

let write_unsized_view w typ =
  let depth, tag = unsized_depth_and_tag typ in
  add_u8 w depth;
  add_u8 w tag

let write_default_meta w =
  add_u8 w 0;
  add_u8 w 0;
  add_bool w false;
  add_bool w false;
  add_empty_string w

let write_meta_header w ~outer_meta ~promoted ~inner_type ~inner_adlevel =
  let inner_depth, inner_tag = unsized_depth_and_tag inner_type in
  (match outer_meta with
  | Some (meta : Expr.Typed.Meta.t) ->
      write_unsized_view w meta.type_;
      add_bool w (is_data_only meta.adlevel)
  | None ->
      add_u8 w inner_depth;
      add_u8 w inner_tag;
      add_bool w (is_data_only inner_adlevel));
  add_bool w promoted;
  inner_tag

let write_meta w ~outer_meta ~promoted ~override_raw ~inner_type ~inner_adlevel
    ~base_raw =
  let inner_tag =
    write_meta_header w ~outer_meta ~promoted ~inner_type ~inner_adlevel in
  match override_raw with
  | Some raw -> add_string w raw
  | None ->
      if inner_tag = Portable_mir_tags.leaf_unknown then
        add_string w (raw_unsized inner_type)
      else add_string w base_raw

let write_unsupported_expr w ~outer_meta ~promoted ~override_raw
    (expr : Expr.Typed.t) =
  add_u8 w Portable_mir_tags.expr_unsupported;
  ignore
    (write_meta_header w ~outer_meta ~promoted ~inner_type:expr.meta.type_
       ~inner_adlevel:expr.meta.adlevel);
  match override_raw with
  | Some raw -> add_string w raw
  | None -> add_string w (raw_expr_pattern expr.pattern)

let write_fun_kind_header w kind =
  match kind with
  | Fun_kind.StanLib (name, suffix) ->
      add_u8 w Portable_mir_tags.lib_stan_lib;
      add_string w name;
      add_u8 w (suffix_tag suffix);
      (propto suffix, "")
  | Operator op ->
      add_u8 w Portable_mir_tags.lib_stan_lib;
      add_string w (operator_name op);
      add_u8 w Portable_mir_tags.suffix_plain;
      (false, "")
  | CompilerInternal internal ->
      add_u8 w Portable_mir_tags.lib_internal;
      add_string w (internal_name internal);
      add_u8 w Portable_mir_tags.suffix_plain;
      (false, if internal_has_payload internal then raw_internal internal else "")
  | UserDefined (name, suffix) ->
      add_u8 w Portable_mir_tags.lib_user_defined;
      add_string w name;
      add_u8 w (suffix_tag suffix);
      (propto suffix, "")

let rec write_fun_app_body w (env : env) kind args =
  add_u8 w Portable_mir_tags.expr_fun_app;
  let is_propto, base_raw = write_fun_kind_header w kind in
  add_bool w is_propto;
  add_list (fun b arg -> write_expr b env arg) w args;
  base_raw

and write_expr_inner w (env : env) ~outer_meta ~promoted ~override_raw
    (expr : Expr.Typed.t) =
  let open Expr.Pattern in
  match expr.pattern with
  | TupleProjection ({pattern= Var name; _}, component) -> (
      match String.Map.find_opt name env with
      | Some leaves when component >= 1 && component <= List.length leaves ->
          add_u8 w Portable_mir_tags.expr_var;
          add_string w (fst (List.nth leaves (component - 1)));
          add_u8 w 0;
          write_meta w ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:""
      | _ -> write_unsupported_expr w ~outer_meta ~promoted ~override_raw expr)
  | TupleProjection _ ->
      write_unsupported_expr w ~outer_meta ~promoted ~override_raw expr
  | _ when has_tuple expr.meta.type_ ->
      write_unsupported_expr w ~outer_meta ~promoted ~override_raw expr
  | Promotion (inner, _, _) ->
      let _, tag = unsized_depth_and_tag expr.meta.type_ in
      let outer_meta =
        match outer_meta with Some _ -> outer_meta | None -> Some expr.meta in
      let override_raw =
        match override_raw with
        | Some _ -> override_raw
        | None ->
            if tag = Portable_mir_tags.leaf_unknown then
              Some (raw_unsized expr.meta.type_)
            else None
      in
      write_expr_inner w env ~outer_meta ~promoted:true ~override_raw inner
  | Var name ->
      (* A density passed as `foo_lupdf` names the definition foo_lpdf and
         asks for its unnormalized form, as stanc3's C++ generation reads
         it. *)
      add_u8 w Portable_mir_tags.expr_var;
      (match expr.meta.type_ with
      | UnsizedType.UFun (args, _, suffix, _) ->
          let unnormalized = propto suffix in
          add_string w
            (if unnormalized then Utils.normalized_name name else name);
          add_u8 w 1;
          add_list (fun b (_, typ) -> write_unsized_view b typ) w args;
          add_u8 w (suffix_tag suffix);
          add_bool w unnormalized
      | UInt | UReal | UComplex | UVector | URowVector | UMatrix
       |UComplexVector | UComplexRowVector | UComplexMatrix | UArray _
       |UTuple _ | UMathLibraryFunction ->
          add_string w name;
          add_u8 w 0);
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Lit (Int, spelling) ->
      add_u8 w Portable_mir_tags.expr_lit_int;
      add_i32 w (parse_int32 spelling);
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Lit (Real, spelling) ->
      add_u8 w Portable_mir_tags.expr_lit_real;
      add_i64_bits w (float_of_literal spelling);
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Lit ((Imaginary | Str), spelling) ->
      add_u8 w Portable_mir_tags.expr_lit_str;
      add_string w spelling;
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | FunApp (kind, args) ->
      let base_raw = write_fun_app_body w env kind args in
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel ~base_raw
  | TernaryIf (cond, if_true, if_false) ->
      add_u8 w Portable_mir_tags.expr_ternary_if;
      add_u32 w 3;
      write_expr w env cond;
      write_expr w env if_true;
      write_expr w env if_false;
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | EOr (lhs, rhs) ->
      add_u8 w Portable_mir_tags.expr_e_or;
      add_u32 w 2;
      write_expr w env lhs;
      write_expr w env rhs;
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | EAnd (lhs, rhs) ->
      add_u8 w Portable_mir_tags.expr_e_and;
      add_u32 w 2;
      write_expr w env lhs;
      write_expr w env rhs;
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Indexed (base, indices) ->
      add_u8 w Portable_mir_tags.expr_indexed;
      add_u32 w (1 + List.length indices);
      write_expr w env base;
      List.iter indices ~f:(write_index w env);
      write_meta w ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""

and write_expr w env expr =
  write_expr_inner w env ~outer_meta:None ~promoted:false ~override_raw:None
    expr

and write_index w env = function
  | Index.All ->
      add_u8 w Portable_mir_tags.expr_index_all;
      add_u32 w 0;
      write_default_meta w
  | Single expr ->
      add_u8 w Portable_mir_tags.expr_index_single;
      add_u32 w 1;
      write_expr w env expr;
      write_default_meta w
  | Upfrom expr ->
      add_u8 w Portable_mir_tags.expr_index_upfrom;
      add_u32 w 1;
      write_expr w env expr;
      write_default_meta w
  | Between (lower, upper) ->
      add_u8 w Portable_mir_tags.expr_index_between;
      add_u32 w 2;
      write_expr w env lower;
      write_expr w env upper;
      write_default_meta w
  | MultiIndex expr ->
      add_u8 w Portable_mir_tags.expr_index_multi;
      add_u32 w 1;
      write_expr w env expr;
      write_default_meta w

(* A call returning a tuple, which keeps its Unknown view as the right side of
   a MultiAssign. *)
let tuple_call_parts (expr : Expr.Typed.t) =
  match expr.pattern with
  | FunApp (((StanLib _ | UserDefined _) as kind), args)
    when has_tuple expr.meta.type_ ->
      Some (kind, args)
  | _ -> None

(* [targets] = call(...), one target per component. *)
let write_multi_assign w env targets (expr : Expr.Typed.t) kind args =
  add_u8 w Portable_mir_tags.stmt_multi_assign;
  add_list add_string w targets;
  let base_raw = write_fun_app_body w env kind args in
  write_meta w ~outer_meta:None ~promoted:false ~override_raw:None
    ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel ~base_raw;
  add_empty_string w

let sized_leaf_parts = function
  | SizedType.SInt -> ("SInt", [], None, "")
  | SReal -> ("SReal", [], None, "")
  | SComplex -> ("SComplex", [], None, "")
  | SVector (_, dim) -> ("SVector", [dim], None, "")
  | SRowVector (_, dim) -> ("SRowVector", [dim], None, "")
  | SMatrix (_, rows, cols) -> ("SMatrix", [rows; cols], None, "")
  | STuple components -> ("STuple", [], Some components, "")
  | SComplexVector _ as t -> ("SComplexVector", [], None, raw_sized t)
  | SComplexRowVector _ as t -> ("SComplexRowVector", [], None, raw_sized t)
  | SComplexMatrix _ as t -> ("SComplexMatrix", [], None, raw_sized t)
  | SArray _ -> assert false

let rec write_sized w env sized =
  match sized with
  | SizedType.SArray (inner, dim) ->
      let rec unwind dims = function
        | SizedType.SArray (next, d) -> unwind (d :: dims) next
        | elem -> (List.rev dims, elem) in
      let array_dims, elem = unwind [dim] inner in
      let elem_base, elem_dims, elem_components, _ = sized_leaf_parts elem in
      add_string w "SArray";
      add_u32 w (List.length array_dims + List.length elem_dims);
      List.iter array_dims ~f:(write_expr w env);
      List.iter elem_dims ~f:(write_expr w env);
      add_string w elem_base;
      add_empty_string w;
      Option.iter elem_components ~f:(fun components ->
          add_list (fun b c -> write_sized b env c) w components)
  | non_array ->
      let base, dims, components, raw = sized_leaf_parts non_array in
      add_string w base;
      add_list (fun b d -> write_expr b env d) w dims;
      add_empty_string w;
      add_string w raw;
      Option.iter components ~f:(fun components ->
          add_list (fun b c -> write_sized b env c) w components)

let write_transform w env transform =
  let atom tag raw =
    add_u8 w tag;
    add_u32 w 0;
    add_string w raw in
  let unary tag arg =
    add_u8 w tag;
    add_u32 w 1;
    write_expr w env arg;
    add_empty_string w in
  let binary tag first second =
    add_u8 w tag;
    add_u32 w 2;
    write_expr w env first;
    write_expr w env second;
    add_empty_string w in
  match transform with
  | Transformation.Identity ->
      atom Portable_mir_tags.transform_identity "Identity"
  | Lower arg -> unary Portable_mir_tags.transform_lower arg
  | Upper arg -> unary Portable_mir_tags.transform_upper arg
  | LowerUpper (lower, upper) ->
      binary Portable_mir_tags.transform_lower_upper lower upper
  | Offset arg -> unary Portable_mir_tags.transform_offset arg
  | Multiplier arg -> unary Portable_mir_tags.transform_multiplier arg
  | OffsetMultiplier (offset, multiplier) ->
      binary Portable_mir_tags.transform_offset_multiplier offset multiplier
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
  | TupleTransformation _ ->
      atom Portable_mir_tags.transform_unsupported (raw_transform transform)

let read_param_fields (expr : Expr.Typed.t) =
  match expr.pattern with
  | Expr.Pattern.FunApp
      (Fun_kind.CompilerInternal (Internal_fun.FnReadParam fields), _) ->
      (Some fields.constrain, fields.dims)
  | _ -> (None, [])

let rec add_print_item w = function
  | Print_arg -> add_u8 w Portable_mir_tags.print_item_arg
  | Print_tuple (depth, components) ->
      add_u8 w Portable_mir_tags.print_item_tuple;
      add_u8 w depth;
      add_list add_print_item w components

(* Emit the leaves of an array of tuples of type [typ] written with tuple
   syntax directly into [w], validating every eligible leaf eagerly as visited.
   Returns None if any component defeats layout discovery (caller rewinds
   [w.len]). *)
let rec write_tuple_layout w env typ (expr : Expr.Typed.t) =
  match (strip_arrays 0 typ, expr.pattern) with
  | (depth, UTuple types), FunApp (CompilerInternal FnMakeTuple, components)
    when List.length components = List.length types ->
      let count = ref 0 in
      let ok = ref true in
      let items =
        List.map2 types components ~f:(fun component_type component ->
            if has_tuple component_type then
              match write_tuple_layout w env component_type component with
              | Some (n, item) ->
                  count := !count + n;
                  Some item
              | None ->
                  ok := false;
                  None
            else (
              write_expr w env component;
              incr count;
              Some Print_arg)) in
      if !ok then
        Some
          ( !count
          , Print_tuple
              ( depth
              , List.map items ~f:(function
                  | Some item -> item
                  | None -> assert false) ) )
      else None
  | _ -> None

(* Write the flattened arguments for one printed value directly into [w],
   returning the number of arguments emitted and their layout items. An array
   of tuples becomes one tuple item over its leaves; Stanli_tuples has already
   spelled a tuple outside any array with string literals, as stan_print
   writes it. A tuple of another shape is unsupported. *)
let write_print_value w env (expr : Expr.Typed.t) =
  if not (has_tuple expr.meta.type_) then (
    write_expr w env expr;
    (1, [Print_arg]))
  else
    let saved_len = w.len in
    let layout =
      if fst (strip_arrays 0 expr.meta.type_) > 0 then
        write_tuple_layout w env expr.meta.type_ expr
      else None in
    match layout with
    | Some (n, item) -> (n, [item])
    | None ->
        w.len <- saved_len;
        write_unsupported_expr w ~outer_meta:None ~promoted:false
          ~override_raw:None expr;
        (1, [Print_arg])

let write_unsupported_stmt w stmt =
  add_u8 w Portable_mir_tags.stmt_unsupported;
  add_string w (raw_stmt stmt)

(* stanc3 declares optimizer temporaries, such as an inlined function's result,
   without sizes; the first whole assignment gives them a shape. *)
let write_decl_type w env = function
  | Type.Sized sized ->
      add_u8 w Portable_mir_tags.decl_sized;
      write_sized w env sized
  | Unsized unsized ->
      add_u8 w Portable_mir_tags.decl_unsized;
      let depth, tag = unsized_depth_and_tag unsized in
      add_u8 w depth;
      add_u8 w tag;
      if tag = Portable_mir_tags.leaf_unknown then
        add_string w (raw_unsized unsized)
      else add_empty_string w

let write_decl_stmt w env ~decl_id ~decl_type ~data_only ~init ~read_transform
    ~read_dims =
  add_u8 w Portable_mir_tags.stmt_decl;
  add_string w decl_id;
  write_decl_type w env decl_type;
  add_bool w data_only;
  (match init with
  | None -> add_bool w false
  | Some expr ->
      add_bool w true;
      write_expr w env expr);
  add_optional (fun b tr -> write_transform b env tr) w read_transform;
  add_list (fun b d -> write_expr b env d) w read_dims;
  add_empty_string w

let write_nr_fun_app w env kind args =
  add_u8 w Portable_mir_tags.stmt_nr_fun_app;
  ignore (write_fun_kind_header w kind);
  match kind with
  | Fun_kind.CompilerInternal (FnPrint | FnReject | FnFatalError) ->
      let count_pos = reserve_u32 w in
      let count, rev_layout =
        List.fold_left args ~init:(0, []) ~f:(fun (count, rev_layout) arg ->
            let n, layout = write_print_value w env arg in
            (count + n, List.rev_append layout rev_layout)) in
      patch_u32 w count_pos count;
      let layout = List.rev rev_layout in
      if List.exists layout ~f:is_tuple_item then (
        add_u8 w Portable_mir_tags.stmt_payload_print_layout;
        add_list add_print_item w layout)
      else add_u8 w Portable_mir_tags.stmt_payload_none;
      add_empty_string w
  | Fun_kind.CompilerInternal internal ->
      add_list (fun b a -> write_expr b env a) w args;
      (* transform_inits' FnWriteParam names the transform to INVERT, turning an
         already-constrained value into a free one; write_array's own carries
         none, its value being constrained already. *)
      (match internal with
      | Internal_fun.FnCheck {trans; var_name; var} ->
          add_u8 w Portable_mir_tags.stmt_payload_check;
          write_transform w env trans;
          add_string w var_name;
          write_expr w env var
      | FnWriteParam {var; unconstrain_opt} ->
          add_u8 w Portable_mir_tags.stmt_payload_write_param;
          add_optional (fun b tr -> write_transform b env tr) w unconstrain_opt;
          write_expr w env var
      | FnLength | FnMakeArray | FnMakeTuple | FnMakeRowVec | FnInf | FnNegInf
       |FnReadData | FnReadDeserializer | FnReadParam _ | FnValidateSize
       |FnValidateSizePositive | FnValidateSizeUnitVector | FnPrint | FnReject
       |FnFatalError | FnResizeToMatch | FnNaN | FnDeepCopy
       |FnReadWriteEventsOpenCL _ | FnToRef | FnReturnSoA _ ->
          add_u8 w Portable_mir_tags.stmt_payload_none);
      add_empty_string w
  | StanLib _ | Operator _ | UserDefined _ ->
      add_list (fun b a -> write_expr b env a) w args;
      add_u8 w Portable_mir_tags.stmt_payload_none;
      add_empty_string w

(* A declaration of a flat tuple temporary, left uninitialized or assigned a
   call: its components and the call. It becomes one declaration per leaf and,
   for a call, a MultiAssign of the leaves. *)
let splittable_tuple_decl (stmt : Stmt.Located.t) =
  match stmt.pattern with
  | Stmt.Pattern.Decl {decl_type; initialize; _} -> (
      match (flat_decl_components decl_type, initialize) with
      | Some components, (Uninit | Default) -> Some (components, None)
      | Some components, Assign expr ->
          Option.map (tuple_call_parts expr) ~f:(fun parts ->
              (components, Some (expr, parts)))
      | None, _ -> None)
  | _ -> None

let is_if_else (stmt : Stmt.Located.t) =
  match stmt.pattern with Stmt.Pattern.IfElse _ -> true | _ -> false

let rec write_stmts_into w env stmts =
  List.fold_left stmts ~init:(env, 0) ~f:(fun (env, count) stmt ->
      let env, emitted = write_stmt w env stmt in
      (env, count + emitted))

and write_stmts w env = function
  | [] ->
      add_u32 w 0;
      env
  | stmts ->
      let count_pos = reserve_u32 w in
      let env, count = write_stmts_into w env stmts in
      patch_u32 w count_pos count;
      env

and write_scoped_stmts w env stmts = ignore (write_stmts w env stmts)

(* A body that takes one statement: a declaration of a tuple temporary becomes
   several, kept together in an SList. *)
and write_single_stmt w env (stmt : Stmt.Located.t) =
  if Option.is_some (splittable_tuple_decl stmt) then (
    add_u8 w Portable_mir_tags.stmt_s_list;
    let count_pos = reserve_u32 w in
    let _, count = write_stmt w env stmt in
    patch_u32 w count_pos count;
    add_empty_string w)
  else ignore (write_stmt w env stmt)

and write_stmt w (env : env) (stmt : Stmt.Located.t) : env * int =
  let open Stmt.Pattern in
  match stmt.pattern with
  | Decl {decl_adtype; decl_id; decl_type; _}
    when has_tuple (Type.to_unsized decl_type) -> (
      let env = String.Map.remove decl_id env in
      match splittable_tuple_decl stmt with
      | Some (components, call) ->
          let leaves =
            List.mapi components ~f:(fun i _ -> tuple_leaf_name decl_id [i + 1])
          in
          let levels =
            match decl_adtype with
            | UnsizedType.TupleAD levels
              when List.length levels = List.length components ->
                List.map levels ~f:scalar_ad
            | level -> List.map components ~f:(fun _ -> scalar_ad level) in
          List.iter2 leaves (List.combine components levels)
            ~f:(fun leaf (component, level) ->
              write_decl_stmt w env ~decl_id:leaf ~decl_type:component
                ~data_only:(is_data_only level) ~init:None ~read_transform:None
                ~read_dims:[]);
          let assign_count =
            match call with
            | None -> 0
            | Some (expr, (kind, args)) ->
                write_multi_assign w env leaves expr kind args;
                1 in
          let bound =
            List.map2 leaves components ~f:(fun leaf component ->
                (leaf, Type.to_unsized component)) in
          ( String.Map.add ~key:decl_id ~data:bound env
          , List.length leaves + assign_count )
      | None ->
          write_unsupported_stmt w stmt;
          (env, 1))
  | Decl {decl_adtype; decl_id; decl_type; initialize; _} ->
      let init, read_transform, read_dims =
        match initialize with
        | Assign expr ->
            let read_transform, read_dims = read_param_fields expr in
            (Some expr, read_transform, read_dims)
        | Uninit | Default -> (None, None, []) in
      write_decl_stmt w env ~decl_id ~decl_type
        ~data_only:(is_data_only decl_adtype) ~init ~read_transform ~read_dims;
      (String.Map.remove decl_id env, 1)
  | Assignment ((LVariable lhs, []), _, rhs) when String.Map.mem lhs env ->
      (match tuple_call_parts rhs with
      | Some (kind, args) ->
          write_multi_assign w env
            (List.map ~f:fst (String.Map.find lhs env))
            rhs kind args
      | None -> write_unsupported_stmt w stmt);
      (env, 1)
  | Assignment ((LVariable _, _), lhs_type, rhs)
    when has_tuple lhs_type || has_tuple rhs.meta.type_ ->
      write_unsupported_stmt w stmt;
      (env, 1)
  | Assignment ((LVariable lhs, indices), _, rhs) ->
      add_u8 w Portable_mir_tags.stmt_assignment;
      add_string w lhs;
      add_list (fun b idx -> write_index b env idx) w indices;
      write_expr w env rhs;
      add_empty_string w;
      (env, 1)
  | Assignment ((LTupleProjection _, _), _, _) ->
      write_unsupported_stmt w stmt;
      (env, 1)
  | TargetPE expr ->
      add_u8 w Portable_mir_tags.stmt_target_pe;
      write_expr w env expr;
      add_empty_string w;
      (env, 1)
  | Block body ->
      add_u8 w Portable_mir_tags.stmt_block;
      write_scoped_stmts w env body;
      add_empty_string w;
      (env, 1)
  | SList body ->
      (* An SList is not a scope: its declarations stay visible after it. *)
      add_u8 w Portable_mir_tags.stmt_s_list;
      let env = write_stmts w env body in
      add_empty_string w;
      (env, 1)
  | For {loopvar; lower; upper; body} ->
      add_u8 w Portable_mir_tags.stmt_for;
      add_string w loopvar;
      write_expr w env lower;
      write_expr w env upper;
      add_u32 w 1;
      write_single_stmt w (String.Map.remove loopvar env) body;
      add_empty_string w;
      (env, 1)
  | IfElse _ ->
      write_if_chain w env stmt;
      (env, 1)
  | While (cond, body) ->
      add_u8 w Portable_mir_tags.stmt_while;
      write_expr w env cond;
      add_u32 w 1;
      write_single_stmt w env body;
      add_empty_string w;
      (env, 1)
  | Return None ->
      add_u8 w Portable_mir_tags.stmt_return;
      add_u32 w 0;
      add_empty_string w;
      (env, 1)
  | Return (Some expr) ->
      (match return_values expr with
      | Some values ->
          add_u8 w Portable_mir_tags.stmt_return;
          add_list (fun b v -> write_expr b env v) w values;
          add_empty_string w
      | None -> write_unsupported_stmt w stmt);
      (env, 1)
  | Break ->
      add_u8 w Portable_mir_tags.stmt_break;
      (env, 1)
  | Continue ->
      add_u8 w Portable_mir_tags.stmt_continue;
      (env, 1)
  | Skip ->
      add_u8 w Portable_mir_tags.stmt_skip;
      add_empty_string w;
      (env, 1)
  | NRFunApp (kind, args) ->
      write_nr_fun_app w env kind args;
      (env, 1)
  | Profile (_, body) ->
      (* The profile name is only for stanc's own timing output, which stanli
         does not produce; unwrap to the plain block it wraps. *)
      add_u8 w Portable_mir_tags.stmt_block;
      write_scoped_stmts w env body;
      add_empty_string w;
      (env, 1)
  | JacobianPE expr ->
      add_u8 w Portable_mir_tags.stmt_jacobian_pe;
      write_expr w env expr;
      add_empty_string w;
      (env, 1)

(* An else-if chain nests one IfElse inside the else branch of the one before
   it, directly or as the only statement of a Block. Recursing down the chain
   needs stack in proportion to its length, which a JavaScript engine such as
   QuickJS runs out of after a few hundred branches. Walk the chain with a
   loop instead, and close the open statements afterwards, innermost first.
   The bytes are the same as from the recursive form. *)
and write_if_chain w env (stmt : Stmt.Located.t) =
  (* None closes an IfElse; Some pos closes a Block whose count is at pos. *)
  let closers = ref [] in
  let current = ref stmt in
  let more = ref true in
  while !more do
    more := false;
    let stmt = !current in
    match stmt.pattern with
    | IfElse (cond, if_true, if_false) -> (
        add_u8 w Portable_mir_tags.stmt_if_else;
        write_expr w env cond;
        add_u32 w (if Option.is_some if_false then 2 else 1);
        write_single_stmt w env if_true;
        closers := None :: !closers;
        match if_false with
        | None -> ()
        | Some if_false -> (
            match if_false.pattern with
            | IfElse _ ->
                current := if_false;
                more := true
            | Block [next] when is_if_else next ->
                add_u8 w Portable_mir_tags.stmt_block;
                closers := Some (reserve_u32 w) :: !closers;
                current := next;
                more := true
            | _ -> write_single_stmt w env if_false))
    | _ -> ignore (write_stmt w env stmt)
  done;
  List.iter !closers ~f:(function
    | None -> add_empty_string w
    | Some count_pos ->
        patch_u32 w count_pos 1;
        add_empty_string w)

let write_fun w (definition : Stmt.Located.t Program.fun_def) =
  add_string w definition.fdname;
  let n_args = List.length definition.fdargs in
  add_u32 w n_args;
  List.iter definition.fdargs ~f:(fun (_, name, _) -> add_string w name);
  add_u32 w n_args;
  List.iter definition.fdargs ~f:(fun (_, _, typ) -> write_unsized_view w typ);
  add_u32 w n_args;
  List.iter definition.fdargs ~f:(fun (adlevel, _, _) ->
      add_bool w (is_data_only adlevel));
  (match definition.fdrt with
  | Void -> add_u32 w 0
  | ReturnType typ ->
      add_list write_unsized_view w
        (Option.value (flat_components typ) ~default:[typ]));
  (match definition.fdbody with
  | None -> add_u32 w 0
  | Some body ->
      add_u32 w 1;
      write_single_stmt w String.Map.empty body);
  add_list
    (fun b (a : Annotation.t) ->
      add_string b a.name;
      add_list add_string b a.args)
    w definition.fdannotations

let block_tag = function
  | Program.Parameters -> Portable_mir_tags.block_parameters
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

(* stanc3's frontend separates write_array's three sections with top-level
   early-return guards on its emit flags. They are the only marks of the
   sections that survive the optimizer. The runtime always emits every
   section, so the guards are dropped and their positions kept: the statement
   indices where the transformed-parameter and generated-quantity sections
   begin. *)
let rec mentions name (expr : Expr.Typed.t) =
  match expr.pattern with
  | Var var -> String.equal var name
  | pattern ->
      Expr.Pattern.fold (fun found e -> found || mentions name e) false pattern

let write_array_section (stmt : Stmt.Located.t) =
  match stmt.pattern with
  | IfElse
      ( {pattern= FunApp (_, [{pattern= Var "emit_generated_quantities__"; _}]); _}
      , _
      , _ ) ->
      Some `Generated_quantities
  | IfElse (cond, _, _) when mentions "emit_transformed_parameters__" cond ->
      Some `Transformed_parameters
  | _ -> None

let write_array_sections stmts =
  let guard = write_array_section in
  let kept, length, tp_begin, gq_begin =
    List.fold_left stmts ~init:([], 0, None, None)
      ~f:(fun (kept, length, tp_begin, gq_begin) stmt ->
        match guard stmt with
        | Some `Transformed_parameters when Option.is_none tp_begin ->
            (kept, length, Some length, gq_begin)
        | Some `Generated_quantities when Option.is_none gq_begin ->
            (kept, length, tp_begin, Some length)
        | _ -> (stmt :: kept, length + 1, tp_begin, gq_begin)) in
  let gq_begin = Option.value gq_begin ~default:length in
  (List.rev kept, Option.value tp_begin ~default:gq_begin, gq_begin)

let encode (program : Program.Typed.t) =
  check_split_overloads program.functions_block;
  let w = create_writer 32768 in
  add_list
    (fun b (name, _, sized) ->
      add_string b name;
      write_sized b String.Map.empty sized)
    w program.input_vars;
  write_scoped_stmts w String.Map.empty program.prepare_data;
  write_scoped_stmts w String.Map.empty program.log_prob;
  let write_array, tp_begin, gq_begin =
    write_array_sections program.generate_quantities in
  (* A declaration can become several statements, so each section is encoded
     on its own, the declarations of one staying visible in the next. *)
  let before_tp, rest = List.split_n write_array tp_begin in
  let tp, gq = List.split_n rest (gq_begin - tp_begin) in
  let gq_count_pos = reserve_u32 w in
  let env, n_before = write_stmts_into w String.Map.empty before_tp in
  let env, n_tp = write_stmts_into w env tp in
  let _, n_gq = write_stmts_into w env gq in
  patch_u32 w gq_count_pos (n_before + n_tp + n_gq);
  add_u32 w n_before;
  add_u32 w (n_before + n_tp);
  add_list write_fun w program.functions_block;
  add_list
    (fun b
         ( name
         , _
         , Program.{out_block; out_constrained_st; out_annotations; _} ) ->
      add_string b name;
      add_u8 b (block_tag out_block);
      write_sized b String.Map.empty out_constrained_st;
      add_list
        (fun b (a : Annotation.t) -> add_string b a.name)
        b out_annotations)
    w program.output_vars;
  write_scoped_stmts w String.Map.empty program.transform_inits;
  (* The leaves of each tuple input and output variable, depth first. Each slot
     records the array dimensions of the tuple variable before it and the
     component it selects. *)
  let leaves_count_pos = reserve_u32 w in
  let leaves_count = ref 0 in
  let emit_tuple_leaves name sized =
    if SizedType.contains_tuple sized then
      let rec leaves before path sized =
        let rec unwind depth = function
          | SizedType.SArray (inner, _) -> unwind (depth + 1) inner
          | elem -> (depth, elem) in
        match unwind 0 sized with
        | depth, SizedType.STuple components ->
            let before = before + depth in
            List.iteri components ~f:(fun i component ->
                leaves before ((before, i + 1) :: path) component)
        | _ ->
            let path = List.rev path in
            incr leaves_count;
            add_string w (tuple_leaf_name name (List.map path ~f:snd));
            add_string w name;
            add_list
              (fun b (before, component) ->
                add_u32 b before;
                add_u32 b component)
              w path in
      leaves 0 [] sized in
  List.iter program.input_vars ~f:(fun (name, _, sized) ->
      emit_tuple_leaves name sized);
  List.iter program.output_vars
    ~f:(fun (name, _, Program.{out_constrained_st; _}) ->
      emit_tuple_leaves name out_constrained_st);
  patch_u32 w leaves_count_pos !leaves_count;
  encode_envelope w
