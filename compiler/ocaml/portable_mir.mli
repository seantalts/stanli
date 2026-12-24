exception Not_supported of string
(** A construct the compiler cannot give the runtime, with a message for the
    user. Re-exported from [Stanli_ir.Not_supported]. *)

val encode : Stanli_ir.program -> string
(** Pure, stateless single-pass binary/base64 encoder for portable MIR v6
    ([compiler/portable_ir/SCHEMA.md]). *)

val tuple_leaf_name : string -> int list -> string
val scalar_ad : Middle.UnsizedType.autodifftype -> Middle.UnsizedType.autodifftype
val strip_arrays : int -> Middle.UnsizedType.t -> int * Middle.UnsizedType.t

val write_array_section :
     Middle.Stmt.Located.t
  -> [`Transformed_parameters | `Generated_quantities] option
