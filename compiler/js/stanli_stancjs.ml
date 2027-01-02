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

let missing_include_of_error = function
  | Frontend.Errors.Syntax_error err -> Frontend.Syntax_error.missing_include err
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

let compile_with_includes ~model_only ~model_name code include_input =
  let include_source =
    match include_input with
    | Static includes -> Frontend.Include_files.InMemory includes
    | Resolver resolve -> Frontend.Include_files.Resolver resolve in
  Stanli_pipeline.compile_portable ~model_only ~model_name code ~include_source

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
            ?missing_include:(missing_include_of_error error)
            ~warnings
            (render (Frontend.Errors.pp ?printed_filename ~code) error)
      | Error (Internal_error message | Unsupported message) ->
          js_error ?printed_filename ~code ~warnings message)

let install_fast_portable_hooks () =
  (* Avoid Int64.bits_of_float + 16 boxed Int64 ops per float literal on JS.
     Read both 32-bit words via DataView.getInt32(..., true) so byte order is
     strictly little-endian regardless of host endianness. *)
  let f64_pair =
    Js.Unsafe.eval_string
      {|(function(){
          var b = new ArrayBuffer(8);
          var dv = new DataView(b);
          var out = {lo: 0, hi: 0};
          return {
            set: function(x) {
              dv.setFloat64(0, x, true);
              out.lo = dv.getInt32(0, true);
              out.hi = dv.getInt32(4, true);
            },
            out: out
          };
        })()|}
  in
  let f64_set = Js.Unsafe.get f64_pair (Js.string "set") in
  let f64_out = Js.Unsafe.get f64_pair (Js.string "out") in
  Portable_mir.write_f64_le_hook :=
    Some
      (fun buf pos value ->
        ignore (Js.Unsafe.fun_call f64_set [|Js.Unsafe.inject value|]);
        let lo : int = Js.Unsafe.get f64_out (Js.string "lo") in
        let hi : int = Js.Unsafe.get f64_out (Js.string "hi") in
        Stdlib.Bytes.unsafe_set buf pos (Stdlib.Char.unsafe_chr (lo land 0xff));
        Stdlib.Bytes.unsafe_set buf (pos + 1)
          (Stdlib.Char.unsafe_chr ((lo lsr 8) land 0xff));
        Stdlib.Bytes.unsafe_set buf (pos + 2)
          (Stdlib.Char.unsafe_chr ((lo lsr 16) land 0xff));
        Stdlib.Bytes.unsafe_set buf (pos + 3)
          (Stdlib.Char.unsafe_chr ((lo lsr 24) land 0xff));
        Stdlib.Bytes.unsafe_set buf (pos + 4)
          (Stdlib.Char.unsafe_chr (hi land 0xff));
        Stdlib.Bytes.unsafe_set buf (pos + 5)
          (Stdlib.Char.unsafe_chr ((hi lsr 8) land 0xff));
        Stdlib.Bytes.unsafe_set buf (pos + 6)
          (Stdlib.Char.unsafe_chr ((hi lsr 16) land 0xff));
        Stdlib.Bytes.unsafe_set buf (pos + 7)
          (Stdlib.Char.unsafe_chr ((hi lsr 24) land 0xff)));
  (* Use native btoa() when present (QuickJSR, browsers, Node >= 16), with a
     chunked JS fallback for V8::v8() which lacks btoa. *)
  let b64_encode =
    Js.Unsafe.eval_string
      {|(function(){
          var alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
          return function(raw, magic) {
            if (typeof btoa === "function") return magic + btoa(raw);
            var n = raw.length;
            var out = new Array((n + 2) / 3 | 0);
            var k = 0;
            var i = 0;
            while (i + 3 <= n) {
              var a = raw.charCodeAt(i);
              var b = raw.charCodeAt(i + 1);
              var c = raw.charCodeAt(i + 2);
              out[k++] = alpha.charAt(a >> 2)
                + alpha.charAt(((a & 3) << 4) | (b >> 4))
                + alpha.charAt(((b & 15) << 2) | (c >> 6))
                + alpha.charAt(c & 63);
              i += 3;
            }
            if (i < n) {
              var a = raw.charCodeAt(i);
              if (i + 1 < n) {
                var b = raw.charCodeAt(i + 1);
                out[k++] = alpha.charAt(a >> 2)
                  + alpha.charAt(((a & 3) << 4) | (b >> 4))
                  + alpha.charAt((b & 15) << 2)
                  + "=";
              } else {
                out[k++] = alpha.charAt(a >> 2)
                  + alpha.charAt((a & 3) << 4)
                  + "==";
              }
            }
            return magic + out.join("");
          };
        })()|}
  in
  Portable_mir.encode_envelope_hook :=
    Some
      (fun buf len magic ->
        let raw = Js.bytestring (Stdlib.Bytes.sub_string buf 0 len) in
        let res =
          Js.Unsafe.fun_call b64_encode
            [|Js.Unsafe.inject raw; Js.Unsafe.inject (Js.bytestring magic)|]
        in
        Js.to_bytestring res)

let () =
  install_fast_portable_hooks ();
  let export_portable js_name ~model_only =
    Js.export js_name
      (Js.Unsafe.callback_with_arity 4 (compile_portable ~model_only)) in
  export_portable "stanli_compile" ~model_only:false;
  export_portable "stanli_compile_model" ~model_only:true
