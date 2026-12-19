(* The browser compiler: stanli_compile(name, code, includes, filename) and
   stanli_compile_model(...) return {result, warnings} with the portable MIR,
   or {errors, warnings, missingInclude?}. `includes` accepts either a static
   {"file.stan": "code", ...} map or a lookup callback function(filename)
   returning the source string (or null/undefined when absent). *)

open Std
open Js_of_ocaml

class type stancReturn = object
  method result : Js.js_string Js.t Js.optdef_prop
  method errors : Js.js_string Js.t Js.js_array Js.t Js.optdef_prop
  method warnings : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method missingInclude : Js.js_string Js.t Js.optdef_prop
end

let bad_arg_message ~name ~expected value =
  Fmt.str
    "Failed to convert stanc.js argument '%s'!@ It had type '%s' instead of \
     '%s'."
    name
    (Js.to_string (Js.typeof value))
    expected

let is_type typ value = String.equal (Js.to_string (Js.typeof value)) typ

let to_string ~name value =
  if is_type "string" value then Ok (Js.to_string (Js.Unsafe.coerce value))
  else Error (bad_arg_message ~name ~expected:"string" value)

type include_input =
  | Static of string String.Map.t
  | Resolver of (string -> string option)

(* The includes argument: either a {"file.stan": "code", ...} object (with a
   warning for each entry that is not a string) or a callback function(name)
   returning a source string or null/undefined. *)
let includes_of_js includes =
  match Js.Opt.to_option includes with
  | None -> (Static String.Map.empty, [])
  | Some includes when is_type "function" includes ->
      let resolve fname =
        let res =
          Js.Unsafe.fun_call includes [|Js.Unsafe.inject (Js.string fname)|]
        in
        if is_type "string" res then Some (Js.to_string (Js.Unsafe.coerce res))
        else None in
      (Resolver resolve, [])
  | Some includes when not (is_type "object" includes) ->
      ( Static String.Map.empty
      , [ Frontend.Warnings.stancjs_bad_include
            (bad_arg_message ~name:"includes" ~expected:"object or function"
               includes) ] )
  | Some includes ->
      let files, bad =
        Js.object_keys includes |> Js.to_array |> Array.to_list
        |> List.partition_map ~f:(fun key ->
            let key = Js.to_string key in
            to_string
              ~name:("includes[\"" ^ key ^ "\"]")
              (Js.Unsafe.get includes (Js.string key))
            |> Result.map ~f:(fun code -> (key, code))
            |> Result.to_either) in
      ( Static (String.Map.of_list files)
      , List.map ~f:Frontend.Warnings.stancjs_bad_include bad )

let render pp value =
  let buffer = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer buffer in
  Fmt.set_style_renderer ppf `None;
  Format.fprintf ppf "%a@?" pp value;
  Buffer.contents buffer

let missing_include_of_error ~code = function
  | Frontend.Errors.Syntax_error err ->
      let diag = Frontend.Syntax_error.to_grace ~code err in
      let msg =
        String.chop_suffix_if_exists ~suffix:"\n"
          (render (fun ppf m -> m ppf) diag.message) in
      Option.bind
        (String.chop_prefix ~prefix:"Could not find include file '" msg)
        ~f:(String.chop_suffix ~suffix:"'.")
      |> Option.bind ~f:(fun name -> if String.is_empty name then None else Some name)
  | _ -> None

(* The filename to print in messages, or None if the argument is undefined or
   null. As in stanc.js, a value that is not a string is converted with
   JavaScript's String(), so 42 prints as "42". *)
let printed_filename_of_js filename =
  (* JavaScript's loose equality: true for undefined as well as null. *)
  if Js.Unsafe.equals filename Js.null then None
  else
    Some
      (Js.to_string
         (Js.Unsafe.fun_call
            (Js.Unsafe.pure_js_expr "String")
            [|Js.Unsafe.inject filename|]))

let js_warnings ?printed_filename ?code warnings =
  Js.array
    (Array.of_list
       (List.map warnings ~f:(fun warning ->
            Js.string
              (render (Frontend.Warnings.pp ?printed_filename ?code) warning))))

let js_error ?printed_filename ?code ?missing_include ~warnings message :
    stancReturn Js.t =
  (* stanc.js has always put "0" before the message, and its users expect
     it. *)
  object%js
    val result = Js.undefined [@@optdef]
    val errors = Js.def (Js.array [|Js.string "0"; Js.string message|]) [@@optdef]
    val warnings = js_warnings ?printed_filename ?code warnings
    val missingInclude =
      match missing_include with
      | None -> Js.undefined
      | Some name -> Js.def (Js.string name)
      [@@optdef]
  end

(* Pre-scan includes with stanc3's own lexer/preprocessor so that a callback
   resolver fills the in-memory include map in a single pass instead of
   re-parsing the program once per missing include. *)
let collect_includes code resolve =
  Frontend.Input_warnings.init ();
  let lexbuf = Lexing.from_string code in
  Frontend.Preprocessor.init lexbuf "string";
  let cache = ref String.Map.empty in
  Frontend.Include_files.include_provider :=
    Frontend.Include_files.InMemory !cache;
  let rec drain () =
    match
      Frontend.Syntax_error.try_with (fun () ->
          Frontend.Lexer.token (Frontend.Preprocessor.current_buffer ()))
    with
    | Ok Frontend.Parser.EOF -> ()
    | Ok _ -> drain ()
    | Error err -> (
        match
          missing_include_of_error ~code (Frontend.Errors.Syntax_error err)
        with
        | Some fname when not (String.Map.mem fname !cache) -> (
            match resolve fname with
            | Some source -> (
                cache := String.Map.add !cache ~key:fname ~data:source;
                Frontend.Include_files.include_provider :=
                  Frontend.Include_files.InMemory !cache;
                (* Push the resolved buffer onto include_stack and continue
                   lexing; recursive include errors stop the pre-scan so the
                   real compilation reports them. *)
                match
                  Frontend.Syntax_error.try_with (fun () ->
                      Frontend.Preprocessor.try_get_new_lexbuf fname)
                with
                | Ok _ -> drain ()
                | Error _ -> ())
            | None -> ())
        | _ -> ()) in
  drain ();
  !cache

let compile_with_includes ~model_only ~model_name code include_input =
  let includes =
    match include_input with
    | Static includes -> includes
    | Resolver resolve -> collect_includes code resolve in
  Stanli_pipeline.compile_portable ~model_only ~model_name code
    ~include_source:(Frontend.Include_files.InMemory includes)

let compile_portable ~model_only name code includes filename : stancReturn Js.t
    =
  let include_input, include_warnings = includes_of_js includes in
  match (to_string ~name:"name" name, to_string ~name:"code" code) with
  | Error message, _ | _, Error message ->
      js_error ~warnings:include_warnings message
  | Ok name, Ok code -> (
      let printed_filename = printed_filename_of_js filename in
      let compilation =
        compile_with_includes ~model_only ~model_name:name code include_input in
      let warnings = include_warnings @ compilation.warnings in
      match compilation.result with
      | Ok encoded ->
          object%js
            val result = Js.def (Js.string encoded) [@@optdef]
            val errors = Js.undefined [@@optdef]
            val warnings = js_warnings ?printed_filename ~code warnings
            val missingInclude = Js.undefined [@@optdef]
          end
      | Error (Stanli_pipeline.Frontend_error error) ->
          js_error ?printed_filename ~code
            ?missing_include:(missing_include_of_error ~code error)
            ~warnings
            (render (Frontend.Errors.pp ?printed_filename ~code) error)
      | Error (Internal_error message | Unsupported message) ->
          js_error ?printed_filename ~code ~warnings message)

let () =
  let export_portable js_name ~model_only =
    Js.export js_name
      (Js.Unsafe.callback_with_arity 4 (compile_portable ~model_only)) in
  export_portable "stanli_compile" ~model_only:false;
  export_portable "stanli_compile_model" ~model_only:true
