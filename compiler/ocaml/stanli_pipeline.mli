type error =
  | Frontend_error of Frontend.Errors.t
  | Internal_error of string
  | Unsupported of string
      (** a construct stanli's compiler does not support *)

type 'a compilation =
  { result: ('a, error) result
  ; warnings: Frontend.Warnings.t list }

(** An explicit pass selection accepted for CLI compatibility. The upstream
    stanc3 O1 optimizer has been retired; both selections emit the split MIR
    before runtime optimization. *)
type pass_override =
  | No_passes  (** The split MIR, unoptimized. *)
  | Shipping  (** Compatibility alias for the retired O1 selection. *)

val parse_pass_override : string -> (pass_override, string) result
(** Accepts [none] or [o1] (compatibility alias for the retired stanc3 O1
    passes). *)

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
(** Run a compiler pass. [Stanli_ir.Not_supported] becomes [Unsupported],
    and any other exception, [Stack_overflow] included, becomes
    [Internal_error]. Exposed for tests. *)
