val trans_prog : Middle.Program.Typed.t -> Middle.Program.Typed.t
(** Add what a compiled model runs beyond the frontend's MIR: the data reads
    in prepare_data, each parameter's read and constraint in log_prob and
    generate_quantities, the writes of write_array, and transform_inits. A
    tuple parameter's declaration is left without a read, for
    [Stanli_tuples.scalarize] to read each leaf with {!param_read}. Every
    SList in a statement list is spliced into it. *)

val param_read :
     Middle.Location_span.t
  -> Middle.Expr.Typed.t Middle.Transformation.t
  -> Middle.Expr.Typed.t Middle.SizedType.t
  -> Middle.Expr.Typed.t
(** [param_read loc constrain st] reads a parameter of the non-tuple type
    [st] and constrains it by [constrain]. *)

val leaf_transforms :
     Middle.Expr.Typed.t Middle.SizedType.t
  -> Middle.Expr.Typed.t Middle.Transformation.t
  -> Middle.Expr.Typed.t Middle.Transformation.t list
(** The transformation of each leaf of a tuple-typed parameter, depth first,
    in the order that [Stanli_tuples] names the leaves. *)
