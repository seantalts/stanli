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

(* Fresh names for the leaves of tuple temporaries, chosen against every
   identifier of the program so far. The identifiers are collected the first
   time a tuple temporary needs a name, so a program without one never walks
   them. *)
type names = {mutable taken: String.Set.t Lazy.t}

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

let rec wrap_array depth t =
  if depth = 0 then t else UnsizedType.UArray (wrap_array (depth - 1) t)

let rec tuple_leaf_unsized ?(depth = 0) = function
  | UnsizedType.UArray inner when has_tuple inner ->
      tuple_leaf_unsized ~depth:(depth + 1) inner
  | UnsizedType.UTuple types ->
      List.concat_map types ~f:(tuple_leaf_unsized ~depth)
  | typ -> [wrap_array depth typ]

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
  | FnLength | FnMakeArray | FnMakeTuple | FnMakeRowVec | FnNegInf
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
  | Fun_kind.FnPlain -> 0
  | FnRng -> 1
  | FnDist (Density, _) -> 2
  | FnDist (Mass, _) -> 3
  | FnTarget -> 4
  | FnJacobian -> 5

let wrap_sized dims st =
  List.fold_right dims ~init:st ~f:(fun dim inner ->
      SizedType.SArray (inner, dim))

let rec tuple_leaf_sized ?(dims = []) (st : Expr.Typed.t SizedType.t) =
  if not (SizedType.contains_tuple st) then Some [wrap_sized dims st]
  else
    match st with
    | SizedType.SArray (inner, dim) ->
        tuple_leaf_sized ~dims:(dims @ [dim]) inner
    | STuple ((_ :: _) as parts) ->
        Option.map ~f:List.concat
          (Option.all (List.map parts ~f:(tuple_leaf_sized ~dims)))
    | _ -> None

(* The component types of a flat tuple temporary, or the single leaf type of a
   1-leaf nested tuple or array of 1-tuples. *)
let flat_tuple_components = function
  | Type.Sized (SizedType.STuple ((_ :: _) as components))
    when not (List.exists components ~f:SizedType.contains_tuple) ->
      Some (List.map components ~f:(fun c -> Type.Sized c))
  | Unsized (UnsizedType.UTuple ((_ :: _) as components))
    when not (List.exists components ~f:has_tuple) ->
      Some (List.map components ~f:(fun c -> Type.Unsized c))
  | Type.Sized st when SizedType.contains_tuple st -> (
      match tuple_leaf_sized st with
      | Some [single] -> Some [Type.Sized single]
      | _ -> None)
  | Unsized t when has_tuple t -> (
      match tuple_leaf_unsized t with
      | [single] when not (has_tuple single) -> Some [Type.Unsized single]
      | _ -> None)
  | _ -> None

(* The leaves of a returned tuple value written with tuple syntax (including
   arrays of 1-leaf tuples), depth first; None when some leaf is still a
   tuple. *)
let rec return_leaves (expr : Expr.Typed.t) =
  match (expr.pattern, expr.meta.type_) with
  | FunApp (CompilerInternal FnMakeTuple, components), UTuple _ ->
      Option.map ~f:List.concat
        (Option.all (List.map components ~f:return_leaves))
  | FunApp (CompilerInternal FnMakeArray, elements), UArray inner
    when has_tuple inner -> (
      match tuple_leaf_unsized expr.meta.type_ with
      | [leaf_type] when not (has_tuple leaf_type) ->
          Option.bind
            (Option.all
               (List.map elements ~f:(fun el ->
                    match return_leaves el with
                    | Some [single] -> Some single
                    | _ -> None)))
            ~f:(fun leaves ->
              Some
                [ ({ pattern= FunApp (CompilerInternal FnMakeArray, leaves)
                   ; meta= {expr.meta with type_= leaf_type} }
                    : Expr.Typed.t) ])
      | _ -> None)
  | _ when has_tuple expr.meta.type_ -> None
  | _ -> Some [expr]

let string_literal text =
  { (Expr.Helpers.str text) with
    meta= {Expr.Typed.Meta.empty with type_= UReal; adlevel= DataOnly} }

let rec strip_arrays depth = function
  | UnsizedType.UArray inner -> strip_arrays (depth + 1) inner
  | typ -> (depth, typ)

let is_tuple_item = function
  | Print_arg -> false
  | Print_tuple _ -> true

(* The layout of an array of tuples of type [typ] whose leaves [expr] lists
   with tuple syntax, nested tuples nesting. *)
let rec tuple_layout typ (expr : Expr.Typed.t) =
  match (strip_arrays 0 typ, expr.pattern) with
  | (depth, UTuple types), FunApp (CompilerInternal FnMakeTuple, components)
    when List.length components = List.length types ->
      let parts =
        List.map2 types components ~f:(fun component_type component ->
            if has_tuple component_type then
              tuple_layout component_type component
            else Some ([component], Print_arg)) in
      Option.map (Option.all parts) ~f:(fun parts ->
          ( List.concat_map parts ~f:fst
          , Print_tuple (depth, List.map parts ~f:snd) ))
  | _ -> None

let fresh_name names base component =
  let first = tuple_leaf_name base [component] in
  let rec pick n =
    let candidate =
      if n = 0 then first else first ^ "_" ^ Int.to_string n in
    let taken = Lazy.force names.taken in
    if String.Set.mem candidate taken then pick (n + 1)
    else (
      names.taken <- Lazy.from_val (String.Set.add candidate taken);
      candidate) in
  pick 0

(* Identifiers within a statement list or function body, so a fresh leaf name
   avoids collisions within its own lexical namespace without leaking across
   unrelated functions or procedures. *)
let rec expr_identifiers set (e : Expr.Typed.t) =
  let set =
    match e.pattern with Var name -> String.Set.add name set | _ -> set in
  Expr.Pattern.fold expr_identifiers set e.pattern

let rec lvalue_identifiers set (base, _) =
  match base with
  | Stmt.Pattern.LVariable name -> String.Set.add name set
  | LTupleProjection (inner, _) -> lvalue_identifiers set inner

let rec stmt_identifiers set (s : Stmt.Located.t) =
  let set =
    match s.pattern with
    | Decl {decl_id; _} -> String.Set.add decl_id set
    | For {loopvar; _} -> String.Set.add loopvar set
    | Assignment (lhs, _, _) -> lvalue_identifiers set lhs
    | _ -> set in
  Stmt.Pattern.fold expr_identifiers stmt_identifiers set s.pattern

let stmts_identifiers set = List.fold_left ~init:set ~f:stmt_identifiers

let fun_identifiers (fn : Stmt.Located.t Program.fun_def) =
  let set = String.Set.singleton fn.fdname in
  let set =
    List.fold_left fn.fdargs ~init:set ~f:(fun set (_, name, _) ->
        String.Set.add name set) in
  Option.value_map fn.fdbody ~default:set ~f:(stmt_identifiers set)

(* Model-level identifiers visible across procedures: inputs, outputs, and
   prepare_data declarations. *)
let prepare_data_identifiers (program : Program.Typed.t) =
  let set = String.Set.empty in
  let set =
    List.fold_left program.input_vars ~init:set ~f:(fun set (name, _, _) ->
        String.Set.add name set) in
  let set =
    List.fold_left program.output_vars ~init:set ~f:(fun set (name, _, _) ->
        String.Set.add name set) in
  stmts_identifiers set program.prepare_data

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

let add_u8 buffer value =
  if value < 0 || value > 0xff then invalid_arg "portable MIR: invalid u8";
  Buffer.add_char buffer (Stdlib.Char.chr value)

let add_u32 buffer value =
  if value < 0 || Int64.of_int value > 0xffff_ffffL then
    invalid_arg "portable MIR: invalid u32";
  for shift = 0 to 3 do
    add_u8 buffer ((value lsr (shift * 8)) land 0xff)
  done

let add_i32 buffer value =
  for shift = 0 to 3 do
    add_u8 buffer
      Int32.(to_int (logand (shift_right_logical value (shift * 8)) 0xffl))
  done

let add_i64_bits buffer value =
  let value = Int64.bits_of_float value in
  for shift = 0 to 7 do
    add_u8 buffer
      Int64.(to_int (logand (shift_right_logical value (shift * 8)) 0xffL))
  done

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

let add_string buffer string =
  validate_utf8 string;
  add_u32 buffer (String.length string);
  Buffer.add_string buffer string

let add_empty_string buffer = add_u32 buffer 0

let add_bool buffer value = add_u8 buffer (if value then 1 else 0)

let add_list add_item buffer items =
  add_u32 buffer (List.length items);
  List.iter items ~f:(add_item buffer)

let add_optional add_value buffer = function
  | None -> add_u8 buffer 0
  | Some value ->
      add_u8 buffer 1;
      add_value buffer value

(* A tuple type is written as Unknown (tag 0): after the compiler splits
   tuples, a procedure holds none, and the expression's raw spells the stanc3
   type. *)
let unsized_leaf_tag = function
  | UnsizedType.UInt -> 1
  | UReal -> 2
  | UComplex -> 3
  | UVector -> 4
  | URowVector -> 5
  | UMatrix -> 6
  | UTuple _ | UComplexVector | UComplexRowVector | UComplexMatrix | UFun _
   |UMathLibraryFunction ->
      0
  | UArray _ -> assert false

let unsized_depth_and_tag typ =
  let rec unwind depth = function
    | UnsizedType.UArray inner ->
        if depth = 255 then
          invalid_arg "portable MIR: unsized array nesting exceeds 255";
        unwind (depth + 1) inner
    | leaf -> (depth, unsized_leaf_tag leaf) in
  unwind 0 typ

let write_unsized_view buffer typ =
  let depth, tag = unsized_depth_and_tag typ in
  add_u8 buffer depth;
  add_u8 buffer tag

let raw_if_unknown typ =
  let _, tag = unsized_depth_and_tag typ in
  if tag = 0 then Some (raw_unsized typ) else None

let write_default_meta buffer =
  add_u8 buffer 0;
  add_u8 buffer 0;
  add_bool buffer false;
  add_bool buffer false;
  add_empty_string buffer

let write_meta buffer ~outer_meta ~promoted ~override_raw ~inner_type
    ~inner_adlevel ~base_raw =
  let meta_type, meta_adlevel =
    match outer_meta with
    | Some (meta : Expr.Typed.Meta.t) -> (meta.type_, meta.adlevel)
    | None -> (inner_type, inner_adlevel) in
  write_unsized_view buffer meta_type;
  add_bool buffer (is_data_only meta_adlevel);
  add_bool buffer promoted;
  match override_raw with
  | Some raw -> add_string buffer raw
  | None -> (
      match raw_if_unknown inner_type with
      | Some raw -> add_string buffer raw
      | None -> add_string buffer base_raw)

let write_unsupported_expr buffer ~outer_meta ~promoted ~override_raw
    (expr : Expr.Typed.t) =
  add_u8 buffer 10;
  let meta_type, meta_adlevel =
    match outer_meta with
    | Some (meta : Expr.Typed.Meta.t) -> (meta.type_, meta.adlevel)
    | None -> (expr.meta.type_, expr.meta.adlevel) in
  write_unsized_view buffer meta_type;
  add_bool buffer (is_data_only meta_adlevel);
  add_bool buffer promoted;
  match override_raw with
  | Some raw -> add_string buffer raw
  | None -> add_string buffer (raw_expr_pattern expr.pattern)

let rec can_unwrap_single_leaf_proj (env : env) (expr : Expr.Typed.t) =
  match expr.pattern with
  | Expr.Pattern.Var name -> (
      match String.Map.find_opt name env with Some [_] -> true | _ -> false)
  | TupleProjection (inner, 1) -> can_unwrap_single_leaf_proj env inner
  | Indexed (base, _) -> can_unwrap_single_leaf_proj env base
  | _ -> false

let rec write_single_leaf_proj buffer (env : env) ~outer_meta ~promoted
    ~override_raw (expr : Expr.Typed.t) =
  match expr.pattern with
  | Expr.Pattern.Var name -> (
      match String.Map.find_opt name env with
      | Some [(leaf, leaf_type)] ->
          add_u8 buffer 0;
          add_string buffer leaf;
          add_u8 buffer 0;
          write_meta buffer ~outer_meta ~promoted ~override_raw
            ~inner_type:leaf_type ~inner_adlevel:expr.meta.adlevel ~base_raw:""
      | _ -> assert false)
  | TupleProjection (inner, 1) ->
      write_single_leaf_proj buffer env ~outer_meta ~promoted ~override_raw
        inner
  | Indexed (base, indices) ->
      add_u8 buffer 6;
      add_u32 buffer (1 + List.length indices);
      write_single_leaf_proj buffer env ~outer_meta:None ~promoted:false
        ~override_raw:None base;
      List.iter indices ~f:(write_index buffer env);
      let leaf_type =
        match tuple_leaf_unsized expr.meta.type_ with
        | [t] -> t
        | _ -> expr.meta.type_ in
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:leaf_type ~inner_adlevel:expr.meta.adlevel ~base_raw:""
  | _ -> assert false

and write_fun_app_body buffer (env : env) kind args =
  add_u8 buffer 4;
  let base_raw =
    match kind with
    | Fun_kind.StanLib (name, suffix) ->
        add_u8 buffer 0;
        add_string buffer name;
        add_u8 buffer (suffix_tag suffix);
        add_bool buffer (propto suffix);
        ""
    | Operator op ->
        add_u8 buffer 0;
        add_string buffer (operator_name op);
        add_u8 buffer 0;
        add_bool buffer false;
        ""
    | CompilerInternal internal ->
        add_u8 buffer 1;
        add_string buffer (internal_name internal);
        add_u8 buffer 0;
        add_bool buffer false;
        if internal_has_payload internal then raw_internal internal else ""
    | UserDefined (name, suffix) ->
        add_u8 buffer 2;
        add_string buffer name;
        add_u8 buffer (suffix_tag suffix);
        add_bool buffer (propto suffix);
        "" in
  add_list (fun b arg -> write_expr b env arg) buffer args;
  base_raw

and write_expr_inner buffer (env : env) ~outer_meta ~promoted ~override_raw
    (expr : Expr.Typed.t) =
  let open Expr.Pattern in
  match expr.pattern with
  | TupleProjection ({pattern= Var name; _}, component) -> (
      match String.Map.find_opt name env with
      | Some leaves when component >= 1 && component <= List.length leaves ->
          add_u8 buffer 0;
          add_string buffer (fst (List.nth leaves (component - 1)));
          add_u8 buffer 0;
          write_meta buffer ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:""
      | _ ->
          write_unsupported_expr buffer ~outer_meta ~promoted ~override_raw expr)
  | TupleProjection (_, 1) when not (has_tuple expr.meta.type_) ->
      if can_unwrap_single_leaf_proj env expr then
        write_single_leaf_proj buffer env ~outer_meta ~promoted ~override_raw
          expr
      else
        write_unsupported_expr buffer ~outer_meta ~promoted ~override_raw expr
  | TupleProjection _ ->
      write_unsupported_expr buffer ~outer_meta ~promoted ~override_raw expr
  | _ when has_tuple expr.meta.type_ ->
      write_unsupported_expr buffer ~outer_meta ~promoted ~override_raw expr
  | Promotion (inner, _, _) ->
      let outer_meta =
        match outer_meta with Some _ -> outer_meta | None -> Some expr.meta in
      let override_raw =
        match override_raw with
        | Some _ -> override_raw
        | None -> raw_if_unknown expr.meta.type_ in
      write_expr_inner buffer env ~outer_meta ~promoted:true ~override_raw inner
  | Var name ->
      (* A density passed as `foo_lupdf` names the definition foo_lpdf and
         asks for its unnormalized form, as stanc3's C++ generation reads
         it. *)
      add_u8 buffer 0;
      (match expr.meta.type_ with
      | UnsizedType.UFun (args, _, suffix, _) ->
          let unnormalized = propto suffix in
          add_string buffer
            (if unnormalized then Utils.normalized_name name else name);
          add_u8 buffer 1;
          add_list (fun b (_, typ) -> write_unsized_view b typ) buffer args;
          add_u8 buffer (suffix_tag suffix);
          add_bool buffer unnormalized
      | UInt | UReal | UComplex | UVector | URowVector | UMatrix
       |UComplexVector | UComplexRowVector | UComplexMatrix | UArray _
       |UTuple _ | UMathLibraryFunction ->
          add_string buffer name;
          add_u8 buffer 0);
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Lit (Int, spelling) ->
      add_u8 buffer 1;
      add_i32 buffer (parse_int32 spelling);
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Lit (Real, spelling) ->
      add_u8 buffer 2;
      add_i64_bits buffer (float_of_literal spelling);
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Lit ((Imaginary | Str), spelling) ->
      add_u8 buffer 3;
      add_string buffer spelling;
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | FunApp (kind, args) ->
      let base_raw = write_fun_app_body buffer env kind args in
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel ~base_raw
  | TernaryIf (cond, if_true, if_false) ->
      add_u8 buffer 7;
      add_u32 buffer 3;
      write_expr buffer env cond;
      write_expr buffer env if_true;
      write_expr buffer env if_false;
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | EOr (lhs, rhs) ->
      add_u8 buffer 8;
      add_u32 buffer 2;
      write_expr buffer env lhs;
      write_expr buffer env rhs;
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | EAnd (lhs, rhs) ->
      add_u8 buffer 9;
      add_u32 buffer 2;
      write_expr buffer env lhs;
      write_expr buffer env rhs;
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""
  | Indexed (base, indices) ->
      add_u8 buffer 6;
      add_u32 buffer (1 + List.length indices);
      write_expr buffer env base;
      List.iter indices ~f:(write_index buffer env);
      write_meta buffer ~outer_meta ~promoted ~override_raw
        ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
        ~base_raw:""

and write_expr buffer env expr =
  write_expr_inner buffer env ~outer_meta:None ~promoted:false
    ~override_raw:None expr

and write_index buffer env = function
  | Index.All ->
      add_u8 buffer 11;
      add_u32 buffer 0;
      write_default_meta buffer
  | Single expr ->
      add_u8 buffer 12;
      add_u32 buffer 1;
      write_expr buffer env expr;
      write_default_meta buffer
  | Upfrom expr ->
      add_u8 buffer 13;
      add_u32 buffer 1;
      write_expr buffer env expr;
      write_default_meta buffer
  | Between (lower, upper) ->
      add_u8 buffer 14;
      add_u32 buffer 2;
      write_expr buffer env lower;
      write_expr buffer env upper;
      write_default_meta buffer
  | MultiIndex expr ->
      add_u8 buffer 15;
      add_u32 buffer 1;
      write_expr buffer env expr;
      write_default_meta buffer

(* A call returning a tuple: for >= 2 components it keeps its Unknown view as
   the right side of a MultiAssign; for a 1-component tuple it carries the
   single leaf's view for a normal Assignment. *)
let tuple_call_parts (expr : Expr.Typed.t) =
  match expr.pattern with
  | FunApp (((StanLib _ | UserDefined _) as kind), args)
    when has_tuple expr.meta.type_ ->
      Some (kind, args)
  | _ -> None

let write_tuple_call buffer ?leaf_type env (expr : Expr.Typed.t) kind args =
  let base_raw = write_fun_app_body buffer env kind args in
  let typ = Option.value leaf_type ~default:expr.meta.type_ in
  write_meta buffer ~outer_meta:None ~promoted:false ~override_raw:None
    ~inner_type:typ ~inner_adlevel:expr.meta.adlevel ~base_raw

let rec write_sized buffer env sized =
  let write_simple base dims raw =
    add_string buffer base;
    add_list (fun b d -> write_expr b env d) buffer dims;
    add_empty_string buffer;
    add_string buffer raw in
  match sized with
  | SizedType.STuple components ->
      add_string buffer "STuple";
      add_u32 buffer 0;
      add_empty_string buffer;
      add_empty_string buffer;
      add_list (fun b c -> write_sized b env c) buffer components
  | SInt -> write_simple "SInt" [] ""
  | SReal -> write_simple "SReal" [] ""
  | SComplex -> write_simple "SComplex" [] ""
  | SVector (_, dim) -> write_simple "SVector" [dim] ""
  | SRowVector (_, dim) -> write_simple "SRowVector" [dim] ""
  | SMatrix (_, rows, cols) -> write_simple "SMatrix" [rows; cols] ""
  | SArray (inner, dim) ->
      let rec unwind dims = function
        | SizedType.SArray (next, d) -> unwind (d :: dims) next
        | elem -> (List.rev dims, elem) in
      let array_dims, elem = unwind [dim] inner in
      let elem_base, elem_dims, elem_components =
        match elem with
        | SizedType.SInt -> ("SInt", [], None)
        | SReal -> ("SReal", [], None)
        | SComplex -> ("SComplex", [], None)
        | SVector (_, d) -> ("SVector", [d], None)
        | SRowVector (_, d) -> ("SRowVector", [d], None)
        | SMatrix (_, rows, cols) -> ("SMatrix", [rows; cols], None)
        | STuple components -> ("STuple", [], Some components)
        | SComplexVector _ -> ("SComplexVector", [], None)
        | SComplexRowVector _ -> ("SComplexRowVector", [], None)
        | SComplexMatrix _ -> ("SComplexMatrix", [], None)
        | SArray _ -> assert false in
      add_string buffer "SArray";
      add_u32 buffer (List.length array_dims + List.length elem_dims);
      List.iter array_dims ~f:(write_expr buffer env);
      List.iter elem_dims ~f:(write_expr buffer env);
      add_string buffer elem_base;
      add_empty_string buffer;
      Option.iter elem_components ~f:(fun components ->
          add_list (fun b c -> write_sized b env c) buffer components)
  | (SComplexVector _ | SComplexRowVector _ | SComplexMatrix _) as unsupported
    ->
      let base =
        match unsupported with
        | SComplexVector _ -> "SComplexVector"
        | SComplexRowVector _ -> "SComplexRowVector"
        | SComplexMatrix _ -> "SComplexMatrix"
        | _ -> assert false in
      write_simple base [] (raw_sized unsupported)

let write_transform buffer env transform =
  let atom tag raw =
    add_u8 buffer tag;
    add_u32 buffer 0;
    add_string buffer raw in
  let unary tag arg =
    add_u8 buffer tag;
    add_u32 buffer 1;
    write_expr buffer env arg;
    add_empty_string buffer in
  let binary tag first second =
    add_u8 buffer tag;
    add_u32 buffer 2;
    write_expr buffer env first;
    write_expr buffer env second;
    add_empty_string buffer in
  match transform with
  | Transformation.Identity -> atom 0 "Identity"
  | Lower arg -> unary 1 arg
  | Upper arg -> unary 2 arg
  | LowerUpper (lower, upper) -> binary 3 lower upper
  | Offset arg -> unary 4 arg
  | Multiplier arg -> unary 5 arg
  | OffsetMultiplier (offset, multiplier) -> binary 6 offset multiplier
  | Simplex -> atom 7 "Simplex"
  | Ordered -> atom 8 "Ordered"
  | PositiveOrdered -> atom 9 "PositiveOrdered"
  | CholeskyCorr -> atom 10 "CholeskyCorr"
  | UnitVector -> atom 11 "UnitVector"
  | SumToZero -> atom 12 "SumToZero"
  | Correlation -> atom 13 "Correlation"
  | Covariance -> atom 14 "Covariance"
  | CholeskyCov -> atom 15 "CholeskyCov"
  | StochasticColumn -> atom 16 "StochasticColumn"
  | StochasticRow -> atom 17 "StochasticRow"
  | TupleTransformation _ -> atom 18 (raw_transform transform)

let read_param_fields (expr : Expr.Typed.t) =
  match expr.pattern with
  | Expr.Pattern.FunApp
      (Fun_kind.CompilerInternal (Internal_fun.FnReadParam fields), _) ->
      (Some fields.constrain, fields.dims)
  | _ -> (None, [])

let rec add_print_item buffer = function
  | Print_arg -> add_u8 buffer 0
  | Print_tuple (depth, components) ->
      add_u8 buffer 1;
      add_u8 buffer depth;
      add_list add_print_item buffer components

(* Write the flattened arguments for one printed value into [args_buf],
   returning the number of arguments emitted and their layout items. A tuple
   outside any array is spelled with string literals, as stan_print writes it;
   an array of tuples becomes one tuple item over its leaves. A tuple of
   another shape is unsupported. *)
let rec write_print_value args_buf env (expr : Expr.Typed.t) =
  match (expr.pattern, strip_arrays 0 expr.meta.type_) with
  | _ when not (has_tuple expr.meta.type_) ->
      write_expr args_buf env expr;
      (1, [Print_arg])
  | FunApp (CompilerInternal FnMakeTuple, components), (0, UTuple types)
    when List.length components = List.length types ->
      let write_lit text = write_expr args_buf env (string_literal text) in
      write_lit "(";
      let count, rev_layout =
        List.fold_left
          (List.mapi components ~f:(fun i c -> (i, c)))
          ~init:(1, [Print_arg])
          ~f:(fun (count, rev_layout) (i, component) ->
            let count, rev_layout =
              if i = 0 then (count, rev_layout)
              else (
                write_lit ",";
                (count + 1, Print_arg :: rev_layout)) in
            let n, layout = write_print_value args_buf env component in
            (count + n, List.rev_append layout rev_layout)) in
      write_lit ")";
      (count + 1, List.rev (Print_arg :: rev_layout))
  | _ -> (
      match tuple_layout expr.meta.type_ expr with
      | Some (leaf_exprs, item) ->
          List.iter leaf_exprs ~f:(write_expr args_buf env);
          (List.length leaf_exprs, [item])
      | None ->
          write_unsupported_expr args_buf ~outer_meta:None ~promoted:false
            ~override_raw:None expr;
          (1, [Print_arg]))

let write_unsupported_stmt buffer stmt =
  add_u8 buffer 13;
  add_string buffer (raw_stmt stmt)

(* stanc3 declares optimizer temporaries, such as an inlined function's result,
   without sizes; the first whole assignment gives them a shape. *)
let write_decl_type buffer env = function
  | Type.Sized sized ->
      add_u8 buffer 0;
      write_sized buffer env sized
  | Unsized unsized ->
      add_u8 buffer 1;
      let depth, tag = unsized_depth_and_tag unsized in
      add_u8 buffer depth;
      add_u8 buffer tag;
      if tag = 0 then add_string buffer (raw_unsized unsized)
      else add_empty_string buffer

let write_decl_stmt buffer env ~decl_id ~decl_type ~data_only ~init
    ~read_transform ~read_dims =
  add_u8 buffer 0;
  add_string buffer decl_id;
  write_decl_type buffer env decl_type;
  add_bool buffer data_only;
  (match init with
  | None -> add_bool buffer false
  | Some expr ->
      add_bool buffer true;
      write_expr buffer env expr);
  add_optional (fun b tr -> write_transform b env tr) buffer read_transform;
  add_list (fun b d -> write_expr b env d) buffer read_dims;
  add_empty_string buffer

let write_nr_fun_app buffer env kind args =
  add_u8 buffer 8;
  match kind with
  | Fun_kind.CompilerInternal ((FnPrint | FnReject | FnFatalError) as internal)
    ->
      add_u8 buffer 1;
      add_string buffer (internal_name internal);
      add_u8 buffer 0;
      let args_buf = Buffer.create 128 in
      let count, rev_layout =
        List.fold_left args ~init:(0, []) ~f:(fun (count, rev_layout) arg ->
            let n, layout = write_print_value args_buf env arg in
            (count + n, List.rev_append layout rev_layout)) in
      add_u32 buffer count;
      Buffer.add_buffer buffer args_buf;
      let layout = List.rev rev_layout in
      if List.exists layout ~f:is_tuple_item then (
        add_u8 buffer 3;
        add_list add_print_item buffer layout)
      else add_u8 buffer 0;
      add_empty_string buffer
  | Fun_kind.CompilerInternal internal ->
      add_u8 buffer 1;
      add_string buffer (internal_name internal);
      add_u8 buffer 0;
      add_list (fun b a -> write_expr b env a) buffer args;
      (* transform_inits' FnWriteParam names the transform to INVERT, turning an
         already-constrained value into a free one; write_array's own carries
         none, its value being constrained already. *)
      (match internal with
      | Internal_fun.FnCheck {trans; var_name; var} ->
          add_u8 buffer 1;
          write_transform buffer env trans;
          add_string buffer var_name;
          write_expr buffer env var
      | FnWriteParam {var; unconstrain_opt} ->
          add_u8 buffer 2;
          add_optional (fun b tr -> write_transform b env tr) buffer
            unconstrain_opt;
          write_expr buffer env var
      | FnLength | FnMakeArray | FnMakeTuple | FnMakeRowVec | FnNegInf
       |FnReadData | FnReadDeserializer | FnReadParam _ | FnValidateSize
       |FnValidateSizePositive | FnValidateSizeUnitVector | FnPrint | FnReject
       |FnFatalError | FnResizeToMatch | FnNaN | FnDeepCopy
       |FnReadWriteEventsOpenCL _ | FnToRef | FnReturnSoA _ ->
          add_u8 buffer 0);
      add_empty_string buffer
  | StanLib (name, suffix) ->
      add_u8 buffer 0;
      add_string buffer name;
      add_u8 buffer (suffix_tag suffix);
      add_list (fun b a -> write_expr b env a) buffer args;
      add_u8 buffer 0;
      add_empty_string buffer
  | Operator op ->
      add_u8 buffer 0;
      add_string buffer (operator_name op);
      add_u8 buffer 0;
      add_list (fun b a -> write_expr b env a) buffer args;
      add_u8 buffer 0;
      add_empty_string buffer
  | UserDefined (name, suffix) ->
      add_u8 buffer 2;
      add_string buffer name;
      add_u8 buffer (suffix_tag suffix);
      add_list (fun b a -> write_expr b env a) buffer args;
      add_u8 buffer 0;
      add_empty_string buffer

let rec write_stmts_into buffer names env stmts =
  List.fold_left stmts ~init:(env, 0) ~f:(fun (env, count) stmt ->
      let env, emitted = write_stmt buffer names env stmt in
      (env, count + emitted))

and write_stmts buffer names env = function
  | [] ->
      add_u32 buffer 0;
      env
  | stmts ->
      let scratch = Buffer.create 256 in
      let env, count = write_stmts_into scratch names env stmts in
      add_u32 buffer count;
      Buffer.add_buffer buffer scratch;
      env

and write_scoped_stmts buffer names env stmts =
  ignore (write_stmts buffer names env stmts)

(* A body that takes one statement: a declaration of a tuple temporary becomes
   several, kept together in an SList. *)
and write_single_stmt buffer names env (stmt : Stmt.Located.t) =
  match stmt.pattern with
  | Stmt.Pattern.Decl {decl_type; _} when has_tuple (Type.to_unsized decl_type)
    ->
      let scratch = Buffer.create 128 in
      let _, count = write_stmt scratch names env stmt in
      if count = 1 then Buffer.add_buffer buffer scratch
      else (
        add_u8 buffer 4;
        add_u32 buffer count;
        Buffer.add_buffer buffer scratch;
        add_empty_string buffer)
  | _ -> ignore (write_stmt buffer names env stmt)

and write_stmt buffer names (env : env) (stmt : Stmt.Located.t) : env * int =
  let open Stmt.Pattern in
  match stmt.pattern with
  | Decl {decl_adtype; decl_id; decl_type; initialize; _}
    when has_tuple (Type.to_unsized decl_type) -> (
      let env = String.Map.remove decl_id env in
      match flat_tuple_components decl_type with
      | Some components -> (
          let leaf_type =
            match components with
            | [single] -> Some (Type.to_unsized single)
            | _ -> None in
          let call =
            match initialize with
            | Assign expr ->
                Option.map (tuple_call_parts expr) ~f:(fun parts ->
                    Some (expr, parts))
            | Uninit | Unfilled | Default -> Some None in
          match call with
          | Some call ->
              let levels =
                match decl_adtype with
                | UnsizedType.TupleAD levels
                  when List.length levels = List.length components ->
                    List.map levels ~f:scalar_ad
                | level -> List.map components ~f:(fun _ -> scalar_ad level) in
              let leaves =
                List.mapi components ~f:(fun i _ ->
                    fresh_name names decl_id (i + 1)) in
              let rec emit_decls ls cs lvls =
                match (ls, cs, lvls) with
                | leaf :: ls, component :: cs, level :: lvls ->
                    write_decl_stmt buffer env ~decl_id:leaf
                      ~decl_type:component ~data_only:(is_data_only level)
                      ~init:None ~read_transform:None ~read_dims:[];
                    emit_decls ls cs lvls
                | [], [], [] -> ()
                | _ -> assert false in
              emit_decls leaves components levels;
              let assign_count =
                match call with
                | None -> 0
                | Some (expr, (kind, args)) ->
                    (match leaves with
                    | [leaf] ->
                        add_u8 buffer 1;
                        add_string buffer leaf;
                        add_u32 buffer 0;
                        write_tuple_call buffer ?leaf_type env expr kind args;
                        add_empty_string buffer
                    | _ ->
                        add_u8 buffer 15;
                        add_list add_string buffer leaves;
                        write_tuple_call buffer ?leaf_type env expr kind args;
                        add_empty_string buffer);
                    1 in
              let bound =
                List.map2 leaves components ~f:(fun leaf component ->
                    (leaf, Type.to_unsized component)) in
              ( String.Map.add ~key:decl_id ~data:bound env
              , List.length leaves + assign_count )
          | None ->
              write_unsupported_stmt buffer stmt;
              (env, 1))
      | None ->
          write_unsupported_stmt buffer stmt;
          (env, 1))
  | Decl {decl_adtype; decl_id; decl_type; initialize; _} ->
      let init, read_transform, read_dims =
        match initialize with
        | Assign expr ->
            let read_transform, read_dims = read_param_fields expr in
            (Some expr, read_transform, read_dims)
        | Uninit | Unfilled | Default -> (None, None, []) in
      write_decl_stmt buffer env ~decl_id ~decl_type
        ~data_only:(is_data_only decl_adtype) ~init ~read_transform ~read_dims;
      (String.Map.remove decl_id env, 1)
  | Assignment ((LVariable lhs, []), _, rhs) when String.Map.mem lhs env ->
      let targets = String.Map.find lhs env in
      (match targets with
      | [(leaf, leaf_type)] -> (
          match tuple_call_parts rhs with
          | Some (kind, args) ->
              add_u8 buffer 1;
              add_string buffer leaf;
              add_u32 buffer 0;
              write_tuple_call buffer ~leaf_type env rhs kind args;
              add_empty_string buffer
          | None -> write_unsupported_stmt buffer stmt)
      | _ -> (
          match tuple_call_parts rhs with
          | Some (kind, args) ->
              add_u8 buffer 15;
              add_list add_string buffer (List.map ~f:fst targets);
              write_tuple_call buffer env rhs kind args;
              add_empty_string buffer
          | None -> write_unsupported_stmt buffer stmt));
      (env, 1)
  | Assignment ((LVariable _, _), lhs_type, rhs)
    when has_tuple lhs_type || has_tuple rhs.meta.type_ ->
      write_unsupported_stmt buffer stmt;
      (env, 1)
  | Assignment ((LVariable lhs, indices), _, rhs) ->
      add_u8 buffer 1;
      add_string buffer lhs;
      add_list (fun b idx -> write_index b env idx) buffer indices;
      write_expr buffer env rhs;
      add_empty_string buffer;
      (env, 1)
  | Assignment ((LTupleProjection _, _), _, _) ->
      write_unsupported_stmt buffer stmt;
      (env, 1)
  | TargetPE expr ->
      add_u8 buffer 2;
      write_expr buffer env expr;
      add_empty_string buffer;
      (env, 1)
  | Block body ->
      add_u8 buffer 3;
      write_scoped_stmts buffer names env body;
      add_empty_string buffer;
      (env, 1)
  | SList body ->
      (* An SList is not a scope: its declarations stay visible after it. *)
      add_u8 buffer 4;
      let env = write_stmts buffer names env body in
      add_empty_string buffer;
      (env, 1)
  | For {loopvar; lower; upper; body} ->
      add_u8 buffer 5;
      add_string buffer loopvar;
      write_expr buffer env lower;
      write_expr buffer env upper;
      add_u32 buffer 1;
      write_single_stmt buffer names (String.Map.remove loopvar env) body;
      add_empty_string buffer;
      (env, 1)
  | IfElse (cond, if_true, if_false) ->
      add_u8 buffer 6;
      write_expr buffer env cond;
      add_u32 buffer (if Option.is_some if_false then 2 else 1);
      write_single_stmt buffer names env if_true;
      Option.iter if_false ~f:(write_single_stmt buffer names env);
      add_empty_string buffer;
      (env, 1)
  | While (cond, body) ->
      add_u8 buffer 7;
      write_expr buffer env cond;
      add_u32 buffer 1;
      write_single_stmt buffer names env body;
      add_empty_string buffer;
      (env, 1)
  | Return None ->
      add_u8 buffer 9;
      add_u32 buffer 0;
      add_empty_string buffer;
      (env, 1)
  | Return (Some expr) ->
      (match return_leaves expr with
      | Some values ->
          add_u8 buffer 9;
          add_list (fun b v -> write_expr b env v) buffer values;
          add_empty_string buffer
      | None -> write_unsupported_stmt buffer stmt);
      (env, 1)
  | Break ->
      add_u8 buffer 10;
      (env, 1)
  | Continue ->
      add_u8 buffer 11;
      (env, 1)
  | Skip ->
      add_u8 buffer 12;
      add_empty_string buffer;
      (env, 1)
  | NRFunApp (kind, args) ->
      write_nr_fun_app buffer env kind args;
      (env, 1)
  | Profile (_, body) ->
      (* The profile name is only for stanc's own timing output, which stanli
         does not produce; unwrap to the plain block it wraps. *)
      add_u8 buffer 3;
      write_scoped_stmts buffer names env body;
      add_empty_string buffer;
      (env, 1)
  | JacobianPE expr ->
      add_u8 buffer 14;
      write_expr buffer env expr;
      add_empty_string buffer;
      (env, 1)

let write_fun buffer (definition : Stmt.Located.t Program.fun_def) =
  let names = {taken= lazy (fun_identifiers definition)} in
  add_string buffer definition.fdname;
  let n_args = List.length definition.fdargs in
  add_u32 buffer n_args;
  List.iter definition.fdargs ~f:(fun (_, name, _) -> add_string buffer name);
  add_u32 buffer n_args;
  List.iter definition.fdargs ~f:(fun (_, _, typ) ->
      write_unsized_view buffer typ);
  add_u32 buffer n_args;
  List.iter definition.fdargs ~f:(fun (adlevel, _, _) ->
      add_bool buffer (is_data_only adlevel));
  (match definition.fdrt with
  | Void -> add_u32 buffer 0
  | ReturnType typ ->
      add_list write_unsized_view buffer (tuple_leaf_unsized typ));
  (match definition.fdbody with
  | None -> add_u32 buffer 0
  | Some body ->
      add_u32 buffer 1;
      write_single_stmt buffer names String.Map.empty body);
  add_list
    (fun buffer (a : Annotation.t) ->
      add_string buffer a.name;
      add_list add_string buffer a.args)
    buffer definition.fdannotations

let block_tag = function
  | Program.Parameters -> 0
  | TransformedParameters -> 1
  | GeneratedQuantities -> 2

let base64_alphabet =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"

let encode_envelope input =
  let length = String.length input in
  if length > 201_326_586 then
    invalid_arg "portable MIR: payload exceeds envelope limit";
  let output = Buffer.create (8 + ((length + 2) / 3 * 4)) in
  Buffer.add_string output "STANLI6:";
  let emit value = Buffer.add_char output base64_alphabet.[value] in
  let rec loop offset =
    if offset + 3 <= length then (
      let a = Char.code input.[offset] in
      let b = Char.code input.[offset + 1] in
      let c = Char.code input.[offset + 2] in
      emit (a lsr 2);
      emit (((a land 0x03) lsl 4) lor (b lsr 4));
      emit (((b land 0x0f) lsl 2) lor (c lsr 6));
      emit (c land 0x3f);
      loop (offset + 3))
    else if offset < length then (
      let a = Char.code input.[offset] in
      emit (a lsr 2);
      if offset + 1 < length then (
        let b = Char.code input.[offset + 1] in
        emit (((a land 0x03) lsl 4) lor (b lsr 4));
        emit ((b land 0x0f) lsl 2);
        Buffer.add_char output '=')
      else (
        emit ((a land 0x03) lsl 4);
        Buffer.add_string output "==")) in
  loop 0;
  Buffer.contents output

(* stanc3 separates write_array's three sections with top-level early-return
   guards on its emit flags, which it recognizes with these predicates
   (Transform_Mir's tparam_start and gq_start). The runtime always emits every
   section, so the guards are dropped and their positions kept: the statement
   indices where the transformed-parameter and generated-quantity sections
   begin. *)
let rec mentions name (expr : Expr.Typed.t) =
  match expr.pattern with
  | Var var -> String.equal var name
  | pattern ->
      Expr.Pattern.fold (fun found e -> found || mentions name e) false pattern

let write_array_sections stmts =
  let guard (stmt : Stmt.Located.t) =
    match stmt.pattern with
    | IfElse
        ( { pattern=
              FunApp (_, [{pattern= Var "emit_generated_quantities__"; _}])
          ; _ }
        , _
        , _ ) ->
        Some `Generated_quantities
    | IfElse (cond, _, _) when mentions "emit_transformed_parameters__" cond ->
        Some `Transformed_parameters
    | _ -> None in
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
  let base_ids = lazy (prepare_data_identifiers program) in
  let proc_names stmts =
    {taken= lazy (stmts_identifiers (Lazy.force base_ids) stmts)} in
  let buffer = Buffer.create 32768 in
  add_list
    (fun buffer (name, _, sized) ->
      add_string buffer name;
      write_sized buffer String.Map.empty sized)
    buffer program.input_vars;
  write_scoped_stmts buffer (proc_names program.prepare_data) String.Map.empty
    program.prepare_data;
  write_scoped_stmts buffer (proc_names program.log_prob) String.Map.empty
    program.log_prob;
  let write_array, tp_begin, gq_begin =
    write_array_sections program.generate_quantities in
  (* A declaration can become several statements, so each section is encoded
     on its own, the declarations of one staying visible in the next. *)
  let before_tp, rest = List.split_n write_array tp_begin in
  let tp, gq = List.split_n rest (gq_begin - tp_begin) in
  let gq_names = proc_names write_array in
  let gq_buf = Buffer.create 1024 in
  let env, n_before =
    write_stmts_into gq_buf gq_names String.Map.empty before_tp in
  let env, n_tp = write_stmts_into gq_buf gq_names env tp in
  let _, n_gq = write_stmts_into gq_buf gq_names env gq in
  add_u32 buffer (n_before + n_tp + n_gq);
  Buffer.add_buffer buffer gq_buf;
  add_u32 buffer n_before;
  add_u32 buffer (n_before + n_tp);
  add_list write_fun buffer program.functions_block;
  add_list
    (fun buffer
         ( name
         , _
         , Program.{out_block; out_constrained_st; out_annotations; _} ) ->
      add_string buffer name;
      add_u8 buffer (block_tag out_block);
      write_sized buffer String.Map.empty out_constrained_st;
      add_list
        (fun buffer (a : Annotation.t) -> add_string buffer a.name)
        buffer out_annotations)
    buffer program.output_vars;
  write_scoped_stmts buffer
    (proc_names program.transform_inits)
    String.Map.empty program.transform_inits;
  (* The leaves of each tuple input and output variable, depth first. Each slot
     records the array dimensions of the tuple variable before it and the
     component it selects. *)
  let leaves_buf = Buffer.create 0 in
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
            add_string leaves_buf (tuple_leaf_name name (List.map path ~f:snd));
            add_string leaves_buf name;
            add_list
              (fun b (before, component) ->
                add_u32 b before;
                add_u32 b component)
              leaves_buf path in
      leaves 0 [] sized in
  List.iter program.input_vars ~f:(fun (name, _, sized) ->
      emit_tuple_leaves name sized);
  List.iter program.output_vars
    ~f:(fun (name, _, Program.{out_constrained_st; _}) ->
      emit_tuple_leaves name out_constrained_st);
  add_u32 buffer !leaves_count;
  Buffer.add_buffer buffer leaves_buf;
  encode_envelope (Buffer.contents buffer)
