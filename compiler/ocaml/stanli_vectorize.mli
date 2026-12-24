(** Expand calls of [@vectorize] user functions with container arguments into
    generated loop overloads (or in-place [target +=] loops for densities),
    using [Middle.UnsizedType] and [Fun_kind.suffix] directly. *)

val expand : Middle.Program.Typed.t -> Middle.Program.Typed.t
(** Raises [Stanli_ir.Not_supported] on malformed [@vectorize] definitions or
    calls. *)
