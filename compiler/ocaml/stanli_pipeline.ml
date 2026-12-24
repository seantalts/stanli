type error =
  | Frontend_error of Frontend.Errors.t
  | Internal_error of string
  | Unsupported of string

type 'a compilation =
  { result: ('a, error) result
  ; warnings: Frontend.Warnings.t list }

module Function_names = Set.Make (String)

let referenced_kind names = function
  | Middle.Fun_kind.UserDefined (name, _)
   |Middle.Fun_kind.StanLib (name, _) -> Function_names.add name names
  | Operator _ | CompilerInternal _ -> names

let rec referenced_expr names (expr : Middle.Expr.Typed.t) =
  let names =
    match expr.pattern with
    | Var name ->
        (* A density passed as `foo_lupdf` names the definition foo_lpdf. *)
        Function_names.add name names
        |> Function_names.add (Middle.Utils.normalized_name name)
    | FunApp (kind, _) -> referenced_kind names kind
    | _ -> names in
  Middle.Expr.Pattern.fold referenced_expr names expr.pattern

(* Statements are walked from a worklist rather than by recursion, since an
   else-if chain nests one statement per branch and a long chain would
   overflow a small (JavaScript) stack. The result is a set, so the visiting
   order does not matter. *)
let referenced_stmt names (stmt : Middle.Stmt.Located.t) =
  let rec walk names = function
    | [] -> names
    | (stmt : Middle.Stmt.Located.t) :: rest ->
        let names =
          match stmt.pattern with
          | NRFunApp (kind, _) -> referenced_kind names kind
          | _ -> names in
        let names, rest =
          Middle.Stmt.Pattern.fold
            (fun (names, pending) expr -> (referenced_expr names expr, pending))
            (fun (names, pending) child -> (names, child :: pending))
            (names, rest) stmt.pattern in
        walk names rest in
  walk names [stmt]

let prune_portable_procedures (mir : Middle.Program.Typed.t) =
  (* Function-valued variables passed to higher-order functions are roots
     too. Keep all overloads of every reached name and follow their bodies
     transitively, including recursion and void/effectful calls. A local
     variable sharing a function name can conservatively retain extra code. *)
  let roots =
    List.fold_left (List.fold_left referenced_stmt) Function_names.empty
      [mir.prepare_data; mir.log_prob; mir.generate_quantities; mir.transform_inits] in
  let bodies = Hashtbl.create 16 in
  (* A function with @vjp(g) or @grad(g) reaches g, which the runtime calls
     in its place, though no body need name g. *)
  let pullbacks = Hashtbl.create 16 in
  List.iter
    (fun (fn : Middle.Stmt.Located.t Middle.Program.fun_def) ->
      Option.iter (Hashtbl.add bodies fn.fdname) fn.fdbody;
      List.iter
        (fun (a : Middle.Annotation.t) ->
          if String.equal a.name "vjp" || String.equal a.name "grad" then
            List.iter
              (Hashtbl.add pullbacks fn.fdname)
              a.args)
        fn.fdannotations)
    mir.functions_block;
  (* Each reached name's bodies are read once. *)
  let rec closure reached = function
    | [] -> reached
    | name :: rest when Function_names.mem name reached -> closure reached rest
    | name :: rest ->
        let found =
          List.fold_left referenced_stmt
            (Function_names.of_list (Hashtbl.find_all pullbacks name))
            (Hashtbl.find_all bodies name) in
        closure
          (Function_names.add name reached)
          (List.rev_append (Function_names.elements found) rest) in
  let reachable = closure Function_names.empty (Function_names.elements roots) in
  { mir with
    functions_block=
      List.filter
        (fun (fn : Middle.Stmt.Located.t Middle.Program.fun_def) ->
          Function_names.mem fn.fdname reachable)
        mir.functions_block }

(* The annotations that stanli acts on, with the types that each may
   annotate; the frontend warns about any other. *)
let recognized_annotation name args (target : Middle.Annotation.target) =
  let wrong_kind expected =
    Error
      (Some
         (fun ppf () ->
           Fmt.pf ppf "Annotation '%@%s' can only be applied to %s."
             name expected)) in
  match (name, args) with
  | "extern", [] -> (
      match target with
      | Function {has_body= false; _} -> Ok ()
      | Function {has_body= true; _} ->
          wrong_kind "functions without a body"
      | Variable _ -> wrong_kind "functions")
  | ("vjp" | "grad" | "vectorize"), _ -> (
      match target with
      | Function {has_body= true; _} -> Ok ()
      | Function {has_body= false; _} ->
          wrong_kind "functions with a body"
      | Variable _ -> wrong_kind "functions")
  | "latent", [] -> (
      match target with
      | Variable _ -> Ok ()
      | Function _ -> wrong_kind "variables")
  | _ -> Error None

(* stanc3's per-compilation state: the fresh-name counter, where #include
   reads from, and the model name that the typechecker reserves. A name
   that looks like a file path, such as "dir/name.stan", names the model
   name_model, as stanc3 does. *)
let reset_frontend_state ~include_source model_name =
  Common.Gensym.reset_danger_use_cautiously ();
  Frontend.Include_files.include_provider := include_source;
  let base =
    Common.Files.remove_dotstan
      (List.hd (List.rev (String.split_on_char '/' model_name))) in
  Frontend.Typechecker.model_name :=
    if String.equal model_name base then model_name else base ^ "_model"

(* Parse, typecheck and translate to MIR, passing the parser, annotation,
   type and deprecation warnings to [warn] in that order. *)
let frontend_mir ~warn ~stdlib_mode ~model_name code =
  let ast, parser_warnings = Frontend.Parse.parse_program (`Code code) in
  warn parser_warnings;
  Result.bind ast (fun ast ->
      match
        Frontend.Typechecker.check_program ~allow_undefined_functions:false
          ~allowed_annotations:recognized_annotation ~stdlib_mode ast
      with
      | Error error -> Error (Frontend.Errors.Semantic_error error)
      | Ok (typed, type_warnings) ->
          warn type_warnings;
          warn (Frontend.Deprecation_analysis.collect_warnings typed);
          Ok (Frontend.Ast_to_Mir.trans_prog model_name typed))

let lower_mir ?(include_source = Frontend.Include_files.FileSystemPaths [])
    ?(stdlib_mode = false) ~model_name (code : string) =
  let warnings = ref [] in
  let warn emitted = warnings := !warnings @ emitted in
  let result =
    match
      Common.ICE.with_exn_message (fun () ->
          reset_frontend_state ~include_source model_name;
          Result.map Stanli_transform_mir.trans_prog
            (frontend_mir ~warn ~stdlib_mode ~model_name code))
    with
    | Error internal -> Error (Internal_error internal)
    | Ok (Error error) -> Error (Frontend_error error)
    | Ok (Ok mir) -> Ok mir in
  {result; warnings= !warnings}

(* Run one compiler pass, reporting a construct it cannot handle as a compile
   error and any other exception (a Stack_overflow included) as an internal
   one, so that no OCaml exception escapes to the embedding C or JavaScript
   caller. *)
let guard f =
  match
    Common.ICE.with_exn_message (fun () ->
        try Ok (f ()) with Portable_mir.Not_supported message -> Error message)
  with
  | Error internal -> Error (Internal_error internal)
  | Ok (Error message) -> Error (Unsupported message)
  | Ok (Ok value) -> Ok value

(* Split tuples and expand @vectorize calls into loop overloads. *)
let split mir =
  guard (fun () ->
      try Stanli_vectorize.expand (Stanli_tuples.scalarize mir)
      with Stanli_ir.Not_supported message ->
        raise (Portable_mir.Not_supported message))

(* Upstream O1 with stability preserved and loop vectorization, but without
   function inlining: the runtime inlines every call itself when it lowers
   the model, with the data in hand.

   Two O1 passes are off. Turning them off changed no byte of portable MIR
   for any of the 2,873 corpus and test models, in the default
   and model-only modes. optimize_soa rewrites only reverse_mode_log_prob,
   which stanli's transform never writes. For block_fixing the evidence is
   only that sweep. *)
let production_settings =
  { (Analysis_and_optimization.Optimize.level_optimizations O1) with
    function_inlining= false
  ; vectorize_loops= true
  ; preserve_stability= true
  ; partial_evaluation= false
  ; optimize_soa= false
  ; block_fixing= false }

(* [settings = None] returns the split, unoptimized MIR. *)
let compile_with_settings ?include_source ?stdlib_mode ?(model_only = false)
    ~settings ~model_name code =
  let compiled = lower_mir ?include_source ?stdlib_mode ~model_name code in
  let result =
    match (compiled.result, settings) with
    | Error error, _ -> Error error
    | Ok mir, None -> split mir
    | Ok mir, Some settings -> (
        let pruned =
          if model_only then guard (fun () -> prune_portable_procedures mir)
          else Ok mir in
        match Result.bind pruned split with
        | Error error -> Error error
        | Ok candidate -> (
            match
              Common.ICE.with_exn_message (fun () ->
                  Analysis_and_optimization.Optimize.optimization_suite
                    ~settings candidate)
            with
            | Error internal -> Error (Internal_error internal)
            | Ok optimized -> Ok optimized ) ) in
  {result; warnings= compiled.warnings}

type pass_override =
  | No_passes
  | Shipping
  | Only of Analysis_and_optimization.Optimize.optimization_settings

let pass_setters :
    (string
    * (   bool
       -> Analysis_and_optimization.Optimize.optimization_settings
       -> Analysis_and_optimization.Optimize.optimization_settings))
    list =
  [ ("function_inlining", fun v s -> {s with function_inlining= v})
  ; ("constant_propagation", fun v s -> {s with constant_propagation= v})
  ; ("copy_propagation", fun v s -> {s with copy_propagation= v})
  ; ("dead_code_elimination", fun v s -> {s with dead_code_elimination= v})
  ; ("vectorize_loops", fun v s -> {s with vectorize_loops= v})
  ; ("one_step_loop_unrolling", fun v s -> {s with one_step_loop_unrolling= v})
  ; ("expression_propagation", fun v s -> {s with expression_propagation= v})
  ; ("partial_evaluation", fun v s -> {s with partial_evaluation= v})
  ; ("lazy_code_motion", fun v s -> {s with lazy_code_motion= v})
  ; ("static_loop_unrolling", fun v s -> {s with static_loop_unrolling= v})
  ; ("list_collapsing", fun v s -> {s with list_collapsing= v})
  ; ("optimize_ad_levels", fun v s -> {s with optimize_ad_levels= v})
  ; ("optimize_soa", fun v s -> {s with optimize_soa= v})
  ; ("block_fixing", fun v s -> {s with block_fixing= v})
  ; ("preserve_stability", fun v s -> {s with preserve_stability= v}) ]

let pass_names = List.map fst pass_setters

let parse_pass_override = function
  | "none" -> Ok No_passes
  | "o1" -> Ok Shipping
  | spec ->
      let start, items =
        match String.split_on_char ',' spec with
        | "o1" :: rest -> (production_settings, rest)
        | items ->
            ( { Analysis_and_optimization.Optimize.no_optimizations with
                preserve_stability= true }
            , items ) in
      List.fold_left
        (fun settings item ->
          Result.bind settings (fun settings ->
              let value, name =
                if String.starts_with ~prefix:"-" item then
                  (false, String.sub item 1 (String.length item - 1))
                else (true, item) in
              match (value, name) with
              | false, "preserve_stability" ->
                  Error "preserve_stability cannot be disabled"
              | _ -> (
                  match List.assoc_opt name pass_setters with
                  | Some set -> Ok (set value settings)
                  | None ->
                      Error
                        (Fmt.str
                           "unknown pass '%s'; expected none, o1, or a \
                            comma-separated list of (optionally negated with -): %s"
                           item
                           (String.concat ", " pass_names)))))
        (Ok start) items
      |> Result.map (fun settings -> Only settings)

let compile_mir ?include_source ?stdlib_mode ?(cache_signatures = true)
    ?model_only ?passes ~model_name code =
  let settings =
    match passes with
    | None | Some Shipping -> Some production_settings
    | Some No_passes -> None
    | Some (Only settings) -> Some {settings with preserve_stability= true} in
  let compile () =
    compile_with_settings ?include_source ?stdlib_mode ?model_only ~settings
      ~model_name code in
  if cache_signatures then
    Frontend.SignatureMismatch.with_stanlib_cache compile
  else compile ()

let compile_portable ?include_source ?stdlib_mode ?model_only ?passes
    ~model_name code =
  let compiled =
    compile_mir ?include_source ?stdlib_mode ?model_only ?passes ~model_name
      code in
  let result =
    match compiled.result with
    | Error error -> Error error
    | Ok mir -> guard (fun () -> Portable_mir.encode (Stanli_ir.of_mir mir)) in
  {result; warnings= compiled.warnings}
