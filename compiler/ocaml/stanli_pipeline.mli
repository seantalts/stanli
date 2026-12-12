type error =
  | Frontend_error of Frontend.Errors.t
  | Internal_error of string
  | Unsupported of string
      (** a construct stanli's compiler does not support *)

type 'a compilation =
  { result: ('a, error) result
  ; warnings: Frontend.Warnings.t list }

(** Source-level MIR passes added to upstream's stability-preserving O1 policy. *)
type pass_selection = {vectorize_loops: bool; partial_evaluation: bool}

val default_pass_selection : pass_selection
(** The shipping selection: upstream O1 with stability preservation, without
    partial evaluation or function inlining, plus loop vectorization. *)

val production_settings :
  pass_selection -> Analysis_and_optimization.Optimize.optimization_settings
(** The upstream optimizer settings that the shipping selection runs. *)

(** An explicit pass set that replaces the shipping policy, for testing the
    optimizer against unoptimized output. *)
type pass_override =
  | No_passes  (** The transformed O0 MIR. *)
  | Shipping  (** The shipping selection, as if no override were given. *)
  | Only of Analysis_and_optimization.Optimize.optimization_settings
      (** These upstream settings with stability preserved. *)

val pass_names : string list
(** The [optimization_settings] field names that {!parse_pass_override}
    accepts, in the order [optimization_suite] first applies each one. *)

val parse_pass_override : string -> (pass_override, string) result
(** [none], [o1], or a comma-separated list of {!pass_names}. *)

val compile_mir :
     ?include_source:Frontend.Include_files.t
  -> ?stdlib_mode:bool
  -> ?model_only:bool
  -> ?passes:pass_override
  -> model_name:string
  -> string
  -> Middle.Program.Typed.t compilation
(** Parse, typecheck, apply the Stan Math MIR transform, and run the exact
    optimization policy selected by stanli, or [passes] when given.
    [stdlib_mode] is stanc3's [--stdlib], for compiling stanli's Stan standard
    library: it defaults to false, as for every user model. *)

val compile_mir_with_passes :
     ?include_source:Frontend.Include_files.t
  -> ?stdlib_mode:bool
  -> ?cache_signatures:bool
  -> ?prune_unused_sections:bool
  -> ?model_only:bool
  -> passes:pass_selection
  -> model_name:string
  -> string
  -> Middle.Program.Typed.t compilation
(** Internal pass-selection entrypoint. It obtains backend-transformed MIR at
    O0, then applies the stability-preserving O1 selection described above. *)

val compile_portable :
     ?include_source:Frontend.Include_files.t
  -> ?stdlib_mode:bool
  -> ?model_only:bool
  -> ?passes:pass_override
  -> model_name:string
  -> string
  -> string compilation
(** Compile Stan source and encode canonical compact portable MIR v6.
    [model_only] permits removal of functions unreachable from the model's
    entry points, keeping the pullback that a reached function's [@vjp] names.
    The default preserves every exported function for the public function
    API. *)
