(** Explicit pre-wire IR mirroring [compiler/portable_ir/SCHEMA.md].

    [of_mir] runs once after stanc3 optimization to finish flat-tuple lowering,
    compute print layouts without buffer rewinding, split [write_array]
    sections into explicit lists, and check split overloads in O(N) time.
    [Portable_mir.encode] then writes this IR in a single stateless pass with
    no [env] threading or backpatching. *)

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

val of_mir : Middle.Program.Typed.t -> program
(** Lower optimized MIR (after [Stanli_tuples.scalarize]) to pre-wire IR.
    Raises [Not_supported] if two user-function overloads collide after their
    tuple arguments are split into components. *)

val tuple_leaf_name : string -> int list -> string
val scalar_ad : Middle.UnsizedType.autodifftype -> Middle.UnsizedType.autodifftype
val strip_arrays : int -> Middle.UnsizedType.t -> int * Middle.UnsizedType.t

val write_array_section :
     Middle.Stmt.Located.t
  -> [`Transformed_parameters | `Generated_quantities] option
