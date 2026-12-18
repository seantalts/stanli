(* The browser compiler: stanli_compile(name, code, includes, filename) and
   stanli_compile_model(...) return {result, warnings} with the portable MIR,
   or {errors, warnings}. The return value and the messages for bad arguments
   are those of stanc.js. *)

open Std
open Js_of_ocaml

class type stancReturn = object
  method result : Js.js_string Js.t Js.optdef_prop
  method errors : Js.js_string Js.t Js.js_array Js.t Js.optdef_prop
  method warnings : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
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

(* The includes object, {"file.stan": "code", ...}, with a warning for each
   entry that is not a string. *)
let includes_of_js includes =
  let files, bad =
    match Js.Opt.to_option includes with
    | None -> ([], [])
    | Some includes when not (is_type "object" includes) ->
        ([], [bad_arg_message ~name:"includes" ~expected:"object" includes])
    | Some includes ->
        Js.object_keys includes |> Js.to_array |> Array.to_list
        |> List.partition_map ~f:(fun key ->
            let key = Js.to_string key in
            to_string
              ~name:("includes[\"" ^ key ^ "\"]")
              (Js.Unsafe.get includes (Js.string key))
            |> Result.map ~f:(fun code -> (key, code))
            |> Result.to_either) in
  ( String.Map.of_list files
  , List.map ~f:Frontend.Warnings.stancjs_bad_include bad )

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

let render pp value =
  let buffer = Buffer.create 64 in
  let ppf = Format.formatter_of_buffer buffer in
  Fmt.set_style_renderer ppf `None;
  Format.fprintf ppf "%a@?" pp value;
  Buffer.contents buffer

let js_warnings ?printed_filename ?code warnings =
  Js.array
    (Array.of_list
       (List.map warnings ~f:(fun warning ->
            Js.string
              (render (Frontend.Warnings.pp ?printed_filename ?code) warning))))

let js_error ?printed_filename ?code ~warnings message : stancReturn Js.t =
  (* stanc.js has always put "0" before the message, and its users expect
     it. *)
  object%js
    val result = Js.undefined [@@optdef]
    val errors = Js.def (Js.array [|Js.string "0"; Js.string message|]) [@@optdef]
    val warnings = js_warnings ?printed_filename ?code warnings
  end

let compile_portable ~model_only name code includes filename : stancReturn Js.t
    =
  let includes, include_warnings = includes_of_js includes in
  match (to_string ~name:"name" name, to_string ~name:"code" code) with
  | Error message, _ | _, Error message ->
      js_error ~warnings:include_warnings message
  | Ok name, Ok code -> (
      let printed_filename = printed_filename_of_js filename in
      let compilation =
        Stanli_pipeline.compile_portable ~model_only ~model_name:name code
          ~include_source:(Frontend.Include_files.InMemory includes) in
      let warnings = include_warnings @ compilation.warnings in
      match compilation.result with
      | Ok encoded ->
          object%js
            val result = Js.def (Js.string encoded) [@@optdef]
            val errors = Js.undefined [@@optdef]
            val warnings = js_warnings ?printed_filename ~code warnings
          end
      | Error (Stanli_pipeline.Frontend_error error) ->
          js_error ?printed_filename ~code ~warnings
            (render (Frontend.Errors.pp ?printed_filename ~code) error)
      | Error (Internal_error message | Unsupported message) ->
          js_error ?printed_filename ~code ~warnings message)

let () =
  let export_portable js_name ~model_only =
    Js.export js_name
      (Js.Unsafe.callback_with_arity 4 (compile_portable ~model_only)) in
  export_portable "stanli_compile" ~model_only:false;
  export_portable "stanli_compile_model" ~model_only:true
