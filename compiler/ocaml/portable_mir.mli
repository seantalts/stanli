exception Not_supported of string
(** A construct the compiler cannot give the runtime, with a message for the
    user. *)

val encode : Middle.Program.Typed.t -> string
(** Encode the optimized MIR that stanli's pipeline produces as compact
    portable MIR v6 (compiler/portable_ir/SCHEMA.md). The canonical result is a
    C-string-safe ASCII envelope containing a length-delimited binary payload.
    The MIR must have passed through [Stanli_tuples.scalarize]: a tuple left in
    any shape that the split does not produce is written as an unsupported
    node, for the runtime to refuse. Raises [Not_supported] when two
    user-function overloads take the same arguments once their tuple arguments
    are split into components. *)

val tuple_leaf_name : string -> int list -> string
(** [tuple_leaf_name base components] is the variable holding one leaf of the
    tuple variable [base], selected by each 1-based component index from the
    outermost tuple level: [tuple_leaf_name "x" [2; 1]] is ["x.2.1"], the
    CmdStan name of that leaf. *)

val scalar_ad : Middle.UnsizedType.autodifftype -> Middle.UnsizedType.autodifftype
(** The autodiff level of one leaf variable of a tuple with the given level:
    autodiffable when any component is. *)

val strip_arrays : int -> Middle.UnsizedType.t -> int * Middle.UnsizedType.t
(** [strip_arrays 0 t] is the array depth of [t] and the type of its
    elements. *)

val write_array_section :
     Middle.Stmt.Located.t
  -> [`Transformed_parameters | `Generated_quantities] option
(** Whether a statement of generate_quantities is the frontend's guard that
    starts the transformed parameters or the generated quantities of
    write_array. *)
