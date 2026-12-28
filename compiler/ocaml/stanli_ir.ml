open Std
open Middle

exception Not_supported of string

type leaf =
  | Unknown
  | Int
  | Real
  | Complex
  | Vector
  | RowVector
  | Matrix
  | ComplexVector
  | ComplexRowVector
  | ComplexMatrix

type unsized_view = {depth: int; leaf: leaf}

type fun_suffix =
  | FnPlain
  | FnRng
  | FnLpdf
  | FnLpmf
  | FnTarget
  | FnJacobian

type fun_kind =
  | StanLib of string * fun_suffix
  | Internal of string
  | UserDefined of string * fun_suffix

type fun_type = {args: unsized_view list; suffix: fun_suffix; propto: bool}

type expr_meta =
  {unsized: unsized_view; data_only: bool; promoted: bool; raw: string}

type expr_desc =
  | Var of string * fun_type option
  | LitInt of int32
  | LitReal of float
  | LitStr of string
  | FunApp of {kind: fun_kind; propto: bool; args: expr list}
  | Indexed of expr list
  | TernaryIf of expr * expr * expr
  | EOr of expr * expr
  | EAnd of expr * expr
  | Unsupported
  | IndexAll
  | IndexSingle of expr
  | IndexUpfrom of expr
  | IndexBetween of expr * expr
  | IndexMulti of expr

and expr = {desc: expr_desc; meta: expr_meta}

type transform =
  | Identity
  | Lower of expr
  | Upper of expr
  | LowerUpper of expr * expr
  | Offset of expr
  | Multiplier of expr
  | OffsetMultiplier of expr * expr
  | Simplex
  | Ordered
  | PositiveOrdered
  | CholeskyCorr
  | UnitVector
  | SumToZero
  | Correlation
  | Covariance
  | CholeskyCov
  | StochasticColumn
  | StochasticRow
  | Unsupported of string

type sized_type =
  { base: string
  ; dims: expr list
  ; elem_base: string
  ; raw: string
  ; components: sized_type list option }

type decl_type = Sized of sized_type | Unsized of unsized_view * string

type print_item = Print_arg | Print_tuple of int * print_item list

type stmt_payload =
  | Payload_none
  | Payload_check of {trans: transform; var_name: string; value: expr}
  | Payload_write_param of {unconstrain: transform option; value: expr}
  | Payload_print_layout of print_item list

type stmt =
  | Decl of
      { id: string
      ; typ: decl_type
      ; data_only: bool
      ; init: expr option
      ; read_transform: transform option
      ; read_dims: expr list }
  | Assignment of {lhs: string; indices: expr list; rhs: expr}
  | MultiAssign of {targets: string list; call: expr}
  | TargetPE of expr
  | JacobianPE of expr
  | Block of stmt list
  | SList of stmt list
  | For of {loopvar: string; lower: expr; upper: expr; body: stmt}
  | IfElse of {cond: expr; then_branch: stmt; else_branch: stmt option}
  | While of {cond: expr; body: stmt}
  | NRFunApp of {kind: fun_kind; args: expr list; payload: stmt_payload}
  | Return of expr list
  | Break
  | Continue
  | Skip
  | Unsupported of string

type fun_annotation = {name: string; args: string list}

type fun_def =
  { name: string
  ; arg_names: string list
  ; arg_views: unsized_view list
  ; arg_data_only: bool list
  ; results: unsized_view list
  ; body: stmt list
  ; annotations: fun_annotation list }

type input_var = {name: string; typ: sized_type}

type out_block = Parameters | TransformedParameters | GeneratedQuantities

type output_var =
  { name: string
  ; block: out_block
  ; constrained_type: sized_type
  ; annotations: string list }

type tuple_slot = {before: int; component: int}

type tuple_leaf = {variable: string; base: string; path: tuple_slot list}

type program =
  { input_vars: input_var list
  ; prepare_data: stmt list
  ; log_prob: stmt list
  ; wa_before_tp: stmt list
  ; wa_tp: stmt list
  ; wa_gq: stmt list
  ; fun_defs: fun_def list
  ; output_vars: output_var list
  ; transform_inits: stmt list
  ; tuple_leaves: tuple_leaf list }

(* Scoped map from tuple temporary name to its lowered leaf variable names. *)
type env = string list String.Map.t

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

let tuple_leaf_name base components =
  String.concat ~sep:""
    (base :: List.map components ~f:(fun c -> "." ^ Int.to_string c))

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

let is_propto = function
  | Fun_kind.FnDist (_, Unnormalized) -> true
  | FnPlain | FnRng | FnDist (_, Normalized) | FnTarget | FnJacobian -> false

let operator_name op = Sexplib0.Sexp.to_string (Operator.sexp_of_t op) ^ "__"

let lower_suffix : Fun_kind.suffix -> fun_suffix = function
  | Fun_kind.FnPlain -> FnPlain
  | FnRng -> FnRng
  | FnDist (Density, _) -> FnLpdf
  | FnDist (Mass, _) -> FnLpmf
  | FnTarget -> FnTarget
  | FnJacobian -> FnJacobian

let lower_leaf = function
  | UnsizedType.UInt -> Int
  | UReal -> Real
  | UComplex -> Complex
  | UVector -> Vector
  | URowVector -> RowVector
  | UMatrix -> Matrix
  | UComplexVector -> ComplexVector
  | UComplexRowVector -> ComplexRowVector
  | UComplexMatrix -> ComplexMatrix
  | UTuple _ | UFun _ | UMathLibraryFunction -> Unknown
  | UArray _ -> assert false

let rec is_complex_unsized = function
  | UnsizedType.UComplex | UComplexVector | UComplexRowVector | UComplexMatrix
    ->
      true
  | UArray inner -> is_complex_unsized inner
  | _ -> false

let is_unknown = function Unknown -> true | _ -> false

let lower_view typ =
  let rec unwind depth = function
    | UnsizedType.UArray inner ->
        if depth = 255 then
          invalid_arg "portable MIR: unsized array nesting exceeds 255";
        unwind (depth + 1) inner
    | leaf -> {depth; leaf= lower_leaf leaf} in
  unwind 0 typ

let default_meta =
  {unsized= {depth= 0; leaf= Unknown}; data_only= false; promoted= false; raw= ""}

let make_meta ~outer_meta ~promoted ~override_raw ~inner_type ~inner_adlevel
    ~base_raw =
  let inner_view = lower_view inner_type in
  let unsized, data_only =
    match outer_meta with
    | Some (meta : Expr.Typed.Meta.t) ->
        (lower_view meta.type_, is_data_only meta.adlevel)
    | None -> (inner_view, is_data_only inner_adlevel) in
  let raw =
    match override_raw with
    | Some r -> r
    | None -> if is_unknown inner_view.leaf then raw_unsized inner_type else base_raw
  in
  {unsized; data_only; promoted; raw}

let make_unsupported_expr ~outer_meta ~promoted ~override_raw
    (expr : Expr.Typed.t) =
  let inner_view = lower_view expr.meta.type_ in
  let unsized, data_only =
    match outer_meta with
    | Some (meta : Expr.Typed.Meta.t) ->
        (lower_view meta.type_, is_data_only meta.adlevel)
    | None -> (inner_view, is_data_only expr.meta.adlevel) in
  let raw =
    match override_raw with
    | Some r -> r
    | None -> raw_expr_pattern expr.pattern in
  {desc= Unsupported; meta= {unsized; data_only; promoted; raw}}

let lower_fun_kind = function
  | Fun_kind.StanLib (name, suffix) ->
      (StanLib (name, lower_suffix suffix), is_propto suffix, "")
  | Operator op -> (StanLib (operator_name op, FnPlain), false, "")
  | CompilerInternal internal ->
      ( Internal (internal_name internal)
      , false
      , if internal_has_payload internal then raw_internal internal else "" )
  | UserDefined (name, suffix) ->
      (UserDefined (name, lower_suffix suffix), is_propto suffix, "")

let flat_components = function
  | UnsizedType.UTuple (_ :: _ :: _ as components)
    when not (List.exists components ~f:has_tuple) ->
      Some components
  | _ -> None

let flat_decl_components = function
  | Type.Unsized typ ->
      Option.map (flat_components typ)
        ~f:(List.map ~f:(fun c -> Type.Unsized c))
  | Sized (SizedType.STuple (_ :: _ :: _ as components))
    when not (List.exists components ~f:SizedType.contains_tuple) ->
      Some (List.map components ~f:(fun c -> Type.Sized c))
  | Sized _ -> None

let return_values (expr : Expr.Typed.t) =
  match expr.pattern with
  | FunApp (CompilerInternal FnMakeTuple, values)
    when Option.is_some (flat_components expr.meta.type_) ->
      Some values
  | _ when has_tuple expr.meta.type_ -> None
  | _ -> Some [expr]

let rec strip_arrays depth = function
  | UnsizedType.UArray inner -> strip_arrays (depth + 1) inner
  | typ -> (depth, typ)

let is_tuple_item = function
  | Print_arg -> false
  | Print_tuple _ -> true

(* O(N) overload collision check keyed by (name, structural arg-type key) with
   exact UnsizedType.equal verification in each bucket. *)
let check_split_overloads (functions : Stmt.Located.t Program.fun_def list) =
  let seen : (string * string list, UnsizedType.t list) Stdlib.Hashtbl.t =
    Stdlib.Hashtbl.create (List.length functions) in
  List.iter functions ~f:(fun (fn : Stmt.Located.t Program.fun_def) ->
      match fn.fdbody with
      | None -> ()
      | Some _ ->
          let types = List.map fn.fdargs ~f:(fun (_, _, typ) -> typ) in
          let key = (fn.fdname, List.map types ~f:raw_unsized) in
          if
            List.exists (Stdlib.Hashtbl.find_all seen key)
              ~f:(List.equal ~eq:UnsizedType.equal types)
          then
            raise
              (Not_supported
                 ("user function " ^ fn.fdname
             ^ " has overloads that are the same once their tuple arguments \
                are split into components; rename one of them"))
          else Stdlib.Hashtbl.add seen key types)

let mk_var name ft = Var (name, ft)
let mk_fun_app kind propto args = FunApp {kind; propto; args}
let mk_ternary_if c t f = TernaryIf (c, t, f)
let mk_e_or l r = EOr (l, r)
let mk_e_and l r = EAnd (l, r)
let mk_indexed args = Indexed args

let rec lower_expr_inner (env : env) ~outer_meta ~promoted ~override_raw
    (expr : Expr.Typed.t) =
  let open Expr.Pattern in
  match expr.pattern with
  | TupleProjection ({pattern= Var name; _}, component) -> (
      match String.Map.find_opt name env with
      | Some leaves when component >= 1 && component <= List.length leaves ->
          let leaf_name = List.nth leaves (component - 1) in
          { desc= mk_var leaf_name None
          ; meta=
              make_meta ~outer_meta ~promoted ~override_raw
                ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
                ~base_raw:"" }
      | _ -> make_unsupported_expr ~outer_meta ~promoted ~override_raw expr)
  | TupleProjection _ ->
      make_unsupported_expr ~outer_meta ~promoted ~override_raw expr
  | _ when has_tuple expr.meta.type_ ->
      make_unsupported_expr ~outer_meta ~promoted ~override_raw expr
  | Promotion (inner, _, _)
    when is_complex_unsized expr.meta.type_
         && not (is_complex_unsized inner.meta.type_) ->
      let lowered_inner = lower_expr env inner in
      { desc=
          mk_fun_app (StanLib ("to_complex", FnPlain)) false [lowered_inner]
      ; meta=
          make_meta ~outer_meta ~promoted:true ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | Promotion (inner, _, _) ->
      let view = lower_view expr.meta.type_ in
      let outer_meta =
        match outer_meta with Some _ -> outer_meta | None -> Some expr.meta in
      let override_raw =
        match override_raw with
        | Some _ -> override_raw
        | None ->
            if is_unknown view.leaf then Some (raw_unsized expr.meta.type_)
            else None in
      lower_expr_inner env ~outer_meta ~promoted:true ~override_raw inner
  | Var name ->
      let desc =
        match expr.meta.type_ with
        | UnsizedType.UFun (args, _, suffix, _) ->
            let unnormalized = is_propto suffix in
            mk_var
              (if unnormalized then Utils.normalized_name name else name)
              (Some
                 { args= List.map args ~f:(fun (_, typ) -> lower_view typ)
                 ; suffix= lower_suffix suffix
                 ; propto= unnormalized })
        | UInt | UReal | UComplex | UVector | URowVector | UMatrix
         |UComplexVector | UComplexRowVector | UComplexMatrix | UArray _
         |UTuple _ | UMathLibraryFunction ->
            mk_var name None in
      { desc
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | Lit (Int, spelling) ->
      { desc= LitInt (parse_int32 spelling)
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | Lit (Real, spelling) ->
      { desc= LitReal (float_of_literal spelling)
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | Lit (Imaginary, spelling) ->
      let real_meta =
        { unsized= {depth= 0; leaf= Real}
        ; data_only= true
        ; promoted= false
        ; raw= "" } in
      let zero = {desc= LitReal 0.0; meta= real_meta} in
      let imag =
        {desc= LitReal (float_of_literal spelling); meta= real_meta} in
      { desc= mk_fun_app (StanLib ("to_complex", FnPlain)) false [zero; imag]
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | Lit (Str, spelling) ->
      { desc= LitStr spelling
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | FunApp (kind, args) ->
      let kind, propto, base_raw = lower_fun_kind kind in
      let args = List.map args ~f:(lower_expr env) in
      { desc= mk_fun_app kind propto args
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw }
  | TernaryIf (cond, if_true, if_false) ->
      { desc=
          mk_ternary_if
            (lower_expr env cond) (lower_expr env if_true)
            (lower_expr env if_false)
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | EOr (lhs, rhs) ->
      { desc= mk_e_or (lower_expr env lhs) (lower_expr env rhs)
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | EAnd (lhs, rhs) ->
      { desc= mk_e_and (lower_expr env lhs) (lower_expr env rhs)
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }
  | Indexed (base, indices) ->
      let base = lower_expr env base in
      let indices = List.map indices ~f:(lower_index env) in
      { desc= mk_indexed (base :: indices)
      ; meta=
          make_meta ~outer_meta ~promoted ~override_raw
            ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel
            ~base_raw:"" }

and lower_expr env expr =
  lower_expr_inner env ~outer_meta:None ~promoted:false ~override_raw:None expr

and lower_index env = function
  | Index.All -> {desc= IndexAll; meta= default_meta}
  | Single expr -> {desc= IndexSingle (lower_expr env expr); meta= default_meta}
  | Upfrom expr -> {desc= IndexUpfrom (lower_expr env expr); meta= default_meta}
  | Between (lower, upper) ->
      { desc= IndexBetween (lower_expr env lower, lower_expr env upper)
      ; meta= default_meta }
  | MultiIndex expr ->
      {desc= IndexMulti (lower_expr env expr); meta= default_meta}

let tuple_call_parts (expr : Expr.Typed.t) =
  match expr.pattern with
  | FunApp (((StanLib _ | UserDefined _) as kind), args)
    when has_tuple expr.meta.type_ ->
      Some (kind, args)
  | _ -> None

let lower_multi_assign env targets (expr : Expr.Typed.t) kind args =
  let kind, propto, base_raw = lower_fun_kind kind in
  let args = List.map args ~f:(lower_expr env) in
  let call =
    { desc= FunApp {kind; propto; args}
    ; meta=
        make_meta ~outer_meta:None ~promoted:false ~override_raw:None
          ~inner_type:expr.meta.type_ ~inner_adlevel:expr.meta.adlevel ~base_raw
    } in
  MultiAssign {targets; call}

let sized_leaf_parts = function
  | SizedType.SInt -> ("SInt", [], None, "")
  | SReal -> ("SReal", [], None, "")
  | SComplex -> ("SComplex", [], None, "")
  | SVector (_, dim) -> ("SVector", [dim], None, "")
  | SRowVector (_, dim) -> ("SRowVector", [dim], None, "")
  | SMatrix (_, rows, cols) -> ("SMatrix", [rows; cols], None, "")
  | STuple components -> ("STuple", [], Some components, "")
  | SComplexVector dim as t -> ("SComplexVector", [dim], None, raw_sized t)
  | SComplexRowVector dim as t -> ("SComplexRowVector", [dim], None, raw_sized t)
  | SComplexMatrix (rows, cols) as t ->
      ("SComplexMatrix", [rows; cols], None, raw_sized t)
  | SArray _ -> assert false

let rec lower_sized env sized =
  match sized with
  | SizedType.SArray (inner, dim) ->
      let rec unwind dims = function
        | SizedType.SArray (next, d) -> unwind (d :: dims) next
        | elem -> (List.rev dims, elem) in
      let array_dims, elem = unwind [dim] inner in
      let elem_base, elem_dims, elem_components, _ = sized_leaf_parts elem in
      { base= "SArray"
      ; dims= List.map (array_dims @ elem_dims) ~f:(lower_expr env)
      ; elem_base
      ; raw= ""
      ; components=
          Option.map elem_components ~f:(List.map ~f:(lower_sized env)) }
  | non_array ->
      let base, dims, components, raw = sized_leaf_parts non_array in
      { base
      ; dims= List.map dims ~f:(lower_expr env)
      ; elem_base= ""
      ; raw
      ; components= Option.map components ~f:(List.map ~f:(lower_sized env)) }

let lower_transform env transform =
  match transform with
  | Transformation.Identity -> Identity
  | Lower arg -> Lower (lower_expr env arg)
  | Upper arg -> Upper (lower_expr env arg)
  | LowerUpper (lower, upper) ->
      LowerUpper (lower_expr env lower, lower_expr env upper)
  | Offset arg -> Offset (lower_expr env arg)
  | Multiplier arg -> Multiplier (lower_expr env arg)
  | OffsetMultiplier (offset, multiplier) ->
      OffsetMultiplier (lower_expr env offset, lower_expr env multiplier)
  | Simplex -> Simplex
  | Ordered -> Ordered
  | PositiveOrdered -> PositiveOrdered
  | CholeskyCorr -> CholeskyCorr
  | UnitVector -> UnitVector
  | SumToZero -> SumToZero
  | Correlation -> Correlation
  | Covariance -> Covariance
  | CholeskyCov -> CholeskyCov
  | StochasticColumn -> StochasticColumn
  | StochasticRow -> StochasticRow
  | TupleTransformation _ -> Unsupported (raw_transform transform)

let read_param_fields (expr : Expr.Typed.t) =
  match expr.pattern with
  | Expr.Pattern.FunApp
      (Fun_kind.CompilerInternal (Internal_fun.FnReadParam fields), _) ->
      (Some fields.constrain, fields.dims)
  | _ -> (None, [])

(* Purely collect flattened leaves and print layout for an array of tuples,
   without touching any byte buffer. Visits every eligible leaf eagerly so
   invalid literals are rejected regardless of sibling order. *)
let rec collect_tuple_layout env typ (expr : Expr.Typed.t) =
  match (strip_arrays 0 typ, expr.pattern) with
  | (depth, UTuple types), FunApp (CompilerInternal FnMakeTuple, components)
    when List.length components = List.length types ->
      let ok = ref true in
      let rev_args = ref [] in
      let rev_items = ref [] in
      List.iter2 types components ~f:(fun component_type component ->
          if has_tuple component_type then
            match collect_tuple_layout env component_type component with
            | Some (args, item) ->
                rev_args := List.rev_append args !rev_args;
                rev_items := item :: !rev_items
            | None -> ok := false
          else (
            rev_args := lower_expr env component :: !rev_args;
            rev_items := Print_arg :: !rev_items));
      if !ok then
        Some (List.rev !rev_args, Print_tuple (depth, List.rev !rev_items))
      else None
  | _ -> None

let lower_print_value env (expr : Expr.Typed.t) =
  if not (has_tuple expr.meta.type_) then ([lower_expr env expr], [Print_arg])
  else
    let layout =
      if fst (strip_arrays 0 expr.meta.type_) > 0 then
        collect_tuple_layout env expr.meta.type_ expr
      else None in
    match layout with
    | Some (args, item) -> (args, [item])
    | None ->
        ( [ make_unsupported_expr ~outer_meta:None ~promoted:false
              ~override_raw:None expr ]
        , [Print_arg] )

let lower_decl_type env = function
  | Type.Sized sized -> Sized (lower_sized env sized)
  | Unsized unsized ->
      let view = lower_view unsized in
      let raw = if is_unknown view.leaf then raw_unsized unsized else "" in
      Unsized (view, raw)

let lower_nr_fun_app env kind args =
  let ir_kind, _, _ = lower_fun_kind kind in
  match kind with
  | Fun_kind.CompilerInternal (FnPrint | FnReject | FnFatalError) ->
      let rev_args, rev_layout =
        List.fold_left args ~init:([], [])
          ~f:(fun (rev_args, rev_layout) arg ->
            let a, layout = lower_print_value env arg in
            (List.rev_append a rev_args, List.rev_append layout rev_layout)) in
      let layout = List.rev rev_layout in
      let payload =
        if List.exists layout ~f:is_tuple_item then Payload_print_layout layout
        else Payload_none in
      NRFunApp {kind= ir_kind; args= List.rev rev_args; payload}
  | Fun_kind.CompilerInternal internal ->
      let args = List.map args ~f:(lower_expr env) in
      let payload =
        match internal with
        | Internal_fun.FnCheck {trans; var_name; var} ->
            Payload_check
              { trans= lower_transform env trans
              ; var_name
              ; value= lower_expr env var }
        | FnWriteParam {var; unconstrain_opt} ->
            Payload_write_param
              { unconstrain= Option.map unconstrain_opt ~f:(lower_transform env)
              ; value= lower_expr env var }
        | FnLength | FnMakeArray | FnMakeTuple | FnMakeRowVec | FnInf | FnNegInf
         |FnReadData | FnReadDeserializer | FnReadParam _ | FnValidateSize
         |FnValidateSizePositive | FnValidateSizeUnitVector | FnPrint | FnReject
         |FnFatalError | FnResizeToMatch | FnNaN | FnDeepCopy
         |FnReadWriteEventsOpenCL _ | FnToRef | FnReturnSoA _ ->
            Payload_none in
      NRFunApp {kind= ir_kind; args; payload}
  | StanLib _ | Operator _ | UserDefined _ ->
      NRFunApp
        { kind= ir_kind
        ; args= List.map args ~f:(lower_expr env)
        ; payload= Payload_none }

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

let rec lower_stmts_rev env stmts =
  List.fold_left stmts ~init:(env, []) ~f:(fun (env, rev_out) stmt ->
      let env, emitted = lower_stmt env stmt in
      (env, List.rev_append emitted rev_out))

and lower_stmts env stmts =
  let env, rev_out = lower_stmts_rev env stmts in
  (env, List.rev rev_out)

and lower_single_stmt env (stmt : Stmt.Located.t) =
  let _, emitted = lower_stmt env stmt in
  match emitted with
  | [single] -> single
  | many -> SList many

and lower_stmt (env : env) (stmt : Stmt.Located.t) : env * stmt list =
  match stmt.pattern with
  | Stmt.Pattern.Decl {decl_adtype; decl_id; decl_type; _}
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
          let decls =
            List.map2 leaves (List.combine components levels)
              ~f:(fun leaf (component, level) ->
                Decl
                  { id= leaf
                  ; typ= lower_decl_type env component
                  ; data_only= is_data_only level
                  ; init= None
                  ; read_transform= None
                  ; read_dims= [] }) in
          let emitted =
            match call with
            | None -> decls
            | Some (expr, (kind, args)) ->
                decls @ [lower_multi_assign env leaves expr kind args] in
          (String.Map.add ~key:decl_id ~data:leaves env, emitted)
      | None -> (env, [Unsupported (raw_stmt stmt)]))
  | Stmt.Pattern.Decl {decl_adtype; decl_id; decl_type; initialize; _} ->
      let init, read_transform, read_dims =
        match initialize with
        | Assign expr ->
            let read_transform, read_dims = read_param_fields expr in
            (Some expr, read_transform, read_dims)
        | Uninit | Default -> (None, None, []) in
      let lowered =
        Decl
          { id= decl_id
          ; typ= lower_decl_type env decl_type
          ; data_only= is_data_only decl_adtype
          ; init= Option.map init ~f:(lower_expr env)
          ; read_transform= Option.map read_transform ~f:(lower_transform env)
          ; read_dims= List.map read_dims ~f:(lower_expr env) } in
      (String.Map.remove decl_id env, [lowered])
  | Stmt.Pattern.Assignment ((LVariable lhs, []), _, rhs)
    when String.Map.mem lhs env ->
      let emitted =
        match tuple_call_parts rhs with
        | Some (kind, args) ->
            lower_multi_assign env (String.Map.find lhs env) rhs kind args
        | None -> Unsupported (raw_stmt stmt) in
      (env, [emitted])
  | Stmt.Pattern.Assignment ((LVariable _, _), lhs_type, rhs)
    when has_tuple lhs_type || has_tuple rhs.meta.type_ ->
      (env, [Unsupported (raw_stmt stmt)])
  | Stmt.Pattern.Assignment ((LVariable lhs, indices), _, rhs) ->
      ( env
      , [ Assignment
            { lhs
            ; indices= List.map indices ~f:(lower_index env)
            ; rhs= lower_expr env rhs } ] )
  | Stmt.Pattern.Assignment ((LTupleProjection _, _), _, _) ->
      (env, [Unsupported (raw_stmt stmt)])
  | Stmt.Pattern.TargetPE expr -> (env, [TargetPE (lower_expr env expr)])
  | Stmt.Pattern.JacobianPE expr -> (env, [JacobianPE (lower_expr env expr)])
  | Stmt.Pattern.Block body | Stmt.Pattern.Profile (_, body) ->
      let _, lowered = lower_stmts env body in
      (env, [Block lowered])
  | Stmt.Pattern.SList body ->
      (* An SList is not a scope: its declarations stay visible after it. *)
      let env, lowered = lower_stmts env body in
      (env, [SList lowered])
  | Stmt.Pattern.For {loopvar; lower; upper; body} ->
      let lowered =
        For
          { loopvar
          ; lower= lower_expr env lower
          ; upper= lower_expr env upper
          ; body= lower_single_stmt (String.Map.remove loopvar env) body } in
      (env, [lowered])
  | Stmt.Pattern.IfElse _ -> (env, [lower_if_chain env stmt])
  | Stmt.Pattern.While (cond, body) ->
      ( env
      , [While {cond= lower_expr env cond; body= lower_single_stmt env body}] )
  | Stmt.Pattern.Return None -> (env, [Return []])
  | Stmt.Pattern.Return (Some expr) ->
      let emitted =
        match return_values expr with
        | Some values -> Return (List.map values ~f:(lower_expr env))
        | None -> Unsupported (raw_stmt stmt) in
      (env, [emitted])
  | Stmt.Pattern.Break -> (env, [Break])
  | Stmt.Pattern.Continue -> (env, [Continue])
  | Stmt.Pattern.Skip -> (env, [Skip])
  | Stmt.Pattern.NRFunApp (kind, args) ->
      (env, [lower_nr_fun_app env kind args])

(* Walk else-if chains iteratively (tail-safe) so deep chains never overflow
   QuickJS's or the native thread's call stack. *)
and lower_if_chain env (stmt : Stmt.Located.t) =
  let frames = ref [] in
  let tail = ref None in
  let current = ref stmt in
  let more = ref true in
  while !more do
    more := false;
    let stmt = !current in
    match stmt.pattern with
    | IfElse (cond, if_true, if_false) -> (
        let cond = lower_expr env cond in
        let then_branch = lower_single_stmt env if_true in
        match if_false with
        | None -> frames := (cond, then_branch, false) :: !frames
        | Some next -> (
            match next.pattern with
            | IfElse _ ->
                frames := (cond, then_branch, false) :: !frames;
                current := next;
                more := true
            | Block [inner] when is_if_else inner ->
                frames := (cond, then_branch, true) :: !frames;
                current := inner;
                more := true
            | _ ->
                frames := (cond, then_branch, false) :: !frames;
                tail := Some (lower_single_stmt env next)))
    | _ -> tail := Some (lower_single_stmt env stmt)
  done;
  let result =
    List.fold_left !frames ~init:!tail
      ~f:(fun else_branch (cond, then_branch, wrap_block) ->
        let else_branch =
          if wrap_block then
            match else_branch with
            | Some inner -> Some (Block [inner])
            | None -> None
          else else_branch in
        Some (IfElse {cond; then_branch; else_branch})) in
  match result with Some s -> s | None -> assert false

let lower_fun (definition : Stmt.Located.t Program.fun_def) =
  let results =
    match definition.fdrt with
    | Void -> []
    | ReturnType typ ->
        List.map (Option.value (flat_components typ) ~default:[typ])
          ~f:lower_view in
  let body =
    match definition.fdbody with
    | None -> []
    | Some body -> [lower_single_stmt String.Map.empty body] in
  { name= definition.fdname
  ; arg_names= List.map definition.fdargs ~f:(fun (_, name, _) -> name)
  ; arg_views=
      List.map definition.fdargs ~f:(fun (_, _, typ) -> lower_view typ)
  ; arg_data_only=
      List.map definition.fdargs ~f:(fun (adlevel, _, _) ->
          is_data_only adlevel)
  ; results
  ; body
  ; annotations=
      List.map definition.fdannotations ~f:(fun (a : Annotation.t) ->
          {name= a.name; args= a.args}) }

let lower_block = function
  | Program.Parameters -> Parameters
  | TransformedParameters -> TransformedParameters
  | GeneratedQuantities -> GeneratedQuantities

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
  let kept, length, tp_begin, gq_begin =
    List.fold_left stmts ~init:([], 0, None, None)
      ~f:(fun (kept, length, tp_begin, gq_begin) stmt ->
        match write_array_section stmt with
        | Some `Transformed_parameters when Option.is_none tp_begin ->
            (kept, length, Some length, gq_begin)
        | Some `Generated_quantities when Option.is_none gq_begin ->
            (kept, length, tp_begin, Some length)
        | _ -> (stmt :: kept, length + 1, tp_begin, gq_begin)) in
  let gq_begin = Option.value gq_begin ~default:length in
  let tp_begin = Option.value tp_begin ~default:gq_begin in
  let kept = List.rev kept in
  let before_tp, rest = List.split_n kept tp_begin in
  let tp, gq = List.split_n rest (gq_begin - tp_begin) in
  (before_tp, tp, gq)

let collect_tuple_leaves input_vars output_vars =
  let rev_leaves = ref [] in
  let emit name sized =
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
            rev_leaves :=
              { variable= tuple_leaf_name name (List.map path ~f:snd)
              ; base= name
              ; path=
                  List.map path ~f:(fun (before, component) ->
                      {before; component}) }
              :: !rev_leaves in
      leaves 0 [] sized in
  List.iter input_vars ~f:(fun (name, _, sized) -> emit name sized);
  List.iter output_vars
    ~f:(fun (name, _, Program.{out_constrained_st; _}) ->
      emit name out_constrained_st);
  List.rev !rev_leaves

(* Alpha-rename nested declarations and loop variables that shadow a visible
   name in an enclosing block, matching the flat binding discipline expected by
   runtime lowering and evaluation. Handles else-if chains iteratively to avoid
   deep recursion on JavaScript runtimes. *)
let rename_shadowed (program : program) : program =
  let fresh = ref 0 in
  let rec lookup frames name =
    match frames with
    | [] -> None
    | frame :: rest -> (
        match String.Map.find_opt name frame with
        | Some mapped -> Some mapped
        | None -> lookup rest name) in
  let declare frames name =
    match frames with
    | [] -> assert false
    | frame :: rest ->
        let mapped =
          match lookup frames name with
          | None -> name
          | Some _ ->
              incr fresh;
              name ^ "shadow" ^ Int.to_string !fresh ^ "__" in
        (String.Map.add ~key:name ~data:mapped frame :: rest, mapped) in
  let rec r_expr frames (e : expr) : expr =
    let desc =
      match e.desc with
      | Var (name, ft) -> (
          match lookup frames name with
          | Some mapped -> Var (mapped, ft)
          | None -> e.desc)
      | FunApp {kind; propto; args} ->
          FunApp {kind; propto; args= List.map args ~f:(r_expr frames)}
      | Indexed args -> Indexed (List.map args ~f:(r_expr frames))
      | TernaryIf (c, t, f) ->
          TernaryIf (r_expr frames c, r_expr frames t, r_expr frames f)
      | EOr (a, b) -> EOr (r_expr frames a, r_expr frames b)
      | EAnd (a, b) -> EAnd (r_expr frames a, r_expr frames b)
      | IndexSingle a -> IndexSingle (r_expr frames a)
      | IndexUpfrom a -> IndexUpfrom (r_expr frames a)
      | IndexBetween (a, b) -> IndexBetween (r_expr frames a, r_expr frames b)
      | IndexMulti a -> IndexMulti (r_expr frames a)
      | LitInt _ | LitReal _ | LitStr _ | Unsupported | IndexAll -> e.desc in
    {e with desc} in
  let rec r_sized frames (st : sized_type) : sized_type =
    { st with
      dims= List.map st.dims ~f:(r_expr frames)
    ; components= Option.map st.components ~f:(List.map ~f:(r_sized frames)) } in
  let r_trans frames = function
    | Lower e -> Lower (r_expr frames e)
    | Upper e -> Upper (r_expr frames e)
    | LowerUpper (a, b) -> LowerUpper (r_expr frames a, r_expr frames b)
    | Offset e -> Offset (r_expr frames e)
    | Multiplier e -> Multiplier (r_expr frames e)
    | OffsetMultiplier (a, b) ->
        OffsetMultiplier (r_expr frames a, r_expr frames b)
    | other -> other in
  let r_payload frames = function
    | Payload_check {trans; var_name; value} ->
        Payload_check
          { trans= r_trans frames trans
          ; var_name= Option.value (lookup frames var_name) ~default:var_name
          ; value= r_expr frames value }
    | Payload_write_param {unconstrain; value} ->
        Payload_write_param
          { unconstrain= Option.map unconstrain ~f:(r_trans frames)
          ; value= r_expr frames value }
    | (Payload_none | Payload_print_layout _) as p -> p in
  let rec r_stmts frames acc = function
    | [] -> (frames, List.rev acc)
    | s :: rest ->
        let frames, s = r_stmt frames s in
        r_stmts frames (s :: acc) rest
  and r_stmt frames (s : stmt) : _ * stmt =
    match s with
    | Decl {id; typ; data_only; init; read_transform; read_dims} ->
        let typ =
          match typ with
          | Sized st -> Sized (r_sized frames st)
          | Unsized _ as u -> u in
        let init = Option.map init ~f:(r_expr frames) in
        let read_transform = Option.map read_transform ~f:(r_trans frames) in
        let read_dims = List.map read_dims ~f:(r_expr frames) in
        let frames, id = declare frames id in
        (frames, Decl {id; typ; data_only; init; read_transform; read_dims})
    | Assignment {lhs; indices; rhs} ->
        let indices = List.map indices ~f:(r_expr frames) in
        let rhs = r_expr frames rhs in
        let lhs = Option.value (lookup frames lhs) ~default:lhs in
        (frames, Assignment {lhs; indices; rhs})
    | MultiAssign {targets; call} ->
        let call = r_expr frames call in
        let targets =
          List.map targets ~f:(fun t ->
              Option.value (lookup frames t) ~default:t) in
        (frames, MultiAssign {targets; call})
    | TargetPE e -> (frames, TargetPE (r_expr frames e))
    | JacobianPE e -> (frames, JacobianPE (r_expr frames e))
    | NRFunApp {kind; args; payload} ->
        let args = List.map args ~f:(r_expr frames) in
        let payload = r_payload frames payload in
        (frames, NRFunApp {kind; args; payload})
    | Return es -> (frames, Return (List.map es ~f:(r_expr frames)))
    | SList body ->
        let frames, body = r_stmts frames [] body in
        (frames, SList body)
    | IfElse _ | Block [_] ->
        (* Walk else-if chains (including Block/SList wrappers) iteratively to
           avoid deep recursion on JavaScript runtimes. *)
        let rec descend cur_frames links = function
          | IfElse {cond; then_branch; else_branch= Some next} ->
              let cond = r_expr cur_frames cond in
              let _, then_branch =
                r_stmt (String.Map.empty :: cur_frames) then_branch in
              descend (String.Map.empty :: cur_frames)
                (`Else (cond, then_branch) :: links) next
          | IfElse {cond; then_branch; else_branch= None} ->
              let cond = r_expr cur_frames cond in
              let _, then_branch =
                r_stmt (String.Map.empty :: cur_frames) then_branch in
              (IfElse {cond; then_branch; else_branch= None}, links)
          | Block [inner] ->
              descend (String.Map.empty :: cur_frames) (`Block :: links) inner
          | SList [inner] -> descend cur_frames (`SList :: links) inner
          | other ->
              let _, other = r_stmt cur_frames other in
              (other, links) in
        let tail, links = descend frames [] s in
        let rebuilt =
          List.fold_left links ~init:tail ~f:(fun els -> function
            | `Else (cond, then_branch) ->
                IfElse {cond; then_branch; else_branch= Some els}
            | `Block -> Block [els]
            | `SList -> SList [els]) in
        (frames, rebuilt)
    | Block body ->
        let _, body = r_stmts (String.Map.empty :: frames) [] body in
        (frames, Block body)
    | For {loopvar; lower; upper; body} ->
        let lower = r_expr frames lower in
        let upper = r_expr frames upper in
        let inner, loopvar = declare (String.Map.empty :: frames) loopvar in
        let _, body = r_stmt inner body in
        (frames, For {loopvar; lower; upper; body})
    | While {cond; body} ->
        let cond = r_expr frames cond in
        let _, body = r_stmt (String.Map.empty :: frames) body in
        (frames, While {cond; body})
    | (Break | Continue | Skip | Unsupported _) as leaf -> (frames, leaf) in
  let section ?(visible = []) body =
    let base =
      List.fold_left visible ~init:String.Map.empty ~f:(fun m name ->
          String.Map.add ~key:name ~data:name m) in
    snd (r_stmts [base] [] body) in
  let wa_frames, wa_before_tp = r_stmts [String.Map.empty] [] program.wa_before_tp in
  let wa_frames, wa_tp = r_stmts wa_frames [] program.wa_tp in
  let _, wa_gq = r_stmts wa_frames [] program.wa_gq in
  { program with
    prepare_data= section program.prepare_data
  ; log_prob= section program.log_prob
  ; wa_before_tp
  ; wa_tp
  ; wa_gq
  ; fun_defs=
      List.map program.fun_defs ~f:(fun f ->
          {f with body= section ~visible:f.arg_names f.body})
  ; transform_inits= section program.transform_inits }

let of_mir (program : Program.Typed.t) : program =
  check_split_overloads program.functions_block;
  let input_vars =
    List.map program.input_vars ~f:(fun (name, _, sized) ->
        {name; typ= lower_sized String.Map.empty sized}) in
  let _, prepare_data = lower_stmts String.Map.empty program.prepare_data in
  let _, log_prob = lower_stmts String.Map.empty program.log_prob in
  let raw_before_tp, raw_tp, raw_gq =
    write_array_sections program.generate_quantities in
  let env, wa_before_tp = lower_stmts String.Map.empty raw_before_tp in
  let env, wa_tp = lower_stmts env raw_tp in
  let _, wa_gq = lower_stmts env raw_gq in
  let fun_defs = List.map program.functions_block ~f:lower_fun in
  let output_vars =
    List.map program.output_vars
      ~f:(fun
           ( name
           , _
           , Program.{out_block; out_constrained_st; out_annotations; _} ) ->
        { name
        ; block= lower_block out_block
        ; constrained_type= lower_sized String.Map.empty out_constrained_st
        ; annotations=
            List.map out_annotations ~f:(fun (a : Annotation.t) -> a.name) })
  in
  let _, transform_inits =
    lower_stmts String.Map.empty program.transform_inits in
  let tuple_leaves =
    collect_tuple_leaves program.input_vars program.output_vars in
  rename_shadowed
    { input_vars
    ; prepare_data
    ; log_prob
    ; wa_before_tp
    ; wa_tp
    ; wa_gq
    ; fun_defs
    ; output_vars
    ; transform_inits
    ; tuple_leaves }
