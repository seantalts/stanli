type error =
  | Frontend_error of Frontend.Errors.t
  | Internal_error of string
  | Unsupported of string
      (** a construct stanli's compiler does not support *)

type 'a compilation =
  { result: ('a, error) result
  ; warnings: Frontend.Warnings.t list }

val production_settings :
  Analysis_and_optimization.Optimize.optimization_settings
(** The upstream optimizer settings that the shipping selection runs: upstream
    O1 with stability preservation, without partial evaluation or function
    inlining, plus loop vectorization. *)

(** An explicit pass set that replaces the shipping policy, for testing the
    optimizer against unoptimized output. *)
type pass_override =
  | No_passes  (** The split MIR, unoptimized. *)
  | Shipping  (** The shipping selection, as if no override were given. *)
  | Only of Analysis_and_optimization.Optimize.optimization_settings
      (** These upstream settings with stability preserved. *)

val pass_names : string list
(** The [optimization_settings] field names that {!parse_pass_override}
    accepts, in the order [optimization_suite] first applies each one. *)

val parse_pass_override : string -> (pass_override, string) result
(** [none], [o1], or a comma-separated list of {!pass_names} (optionally
    starting with [o1] and using [-<pass>] to disable individual passes). *)

val lower_mir :
     ?include_source:Frontend.Include_files.t
  -> ?stdlib_mode:bool
  -> model_name:string
  -> string
  -> Middle.Program.Typed.t compilation
(** Parse, typecheck, translate to MIR and add the reads and writes that a
    model runs ({!Stanli_transform_mir}), before tuples are split or anything
    is optimized. Exposed for tests. *)

val compile_mir :
     ?include_source:Frontend.Include_files.t
  -> ?stdlib_mode:bool
  -> ?cache_signatures:bool
  -> ?model_only:bool
  -> ?passes:pass_override
  -> model_name:string
  -> string
  -> Middle.Program.Typed.t compilation
(** {!lower_mir}, split tuples, and run the exact optimization policy
    selected by stanli, or [passes] when given.
    [stdlib_mode] is stanc3's [--stdlib], for compiling stanli's Stan standard
    library: it defaults to false, as for every user model. *)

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
    entry points, keeping the function that a reached function's [@vjp] or
    [@grad] names.
    The default preserves every exported function for the public function
    API. *)

val prune_portable_procedures : Middle.Program.Typed.t -> Middle.Program.Typed.t
(** What [model_only] keeps: the functions reachable from the model's entry
    points, following calls, function-valued arguments, and the functions
    that [@vjp] and [@grad] name. Exposed for tests. *)

val guard : (unit -> 'a) -> ('a, error) result
(** Run a compiler pass. [Portable_mir.Not_supported] becomes [Unsupported],
    and any other exception, [Stack_overflow] included, becomes
    [Internal_error]. Exposed for tests. *)
