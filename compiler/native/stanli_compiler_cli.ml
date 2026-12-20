let () =
  let model_only = ref false in
  let stdlib_mode = ref false in
  let dump_stan_math_signatures = ref false in
  let print_version = ref false in
  let include_paths = ref [] in
  let filename = ref None in
  let messages_json = ref None in
  let output = ref None in
  let model = ref None in
  let passes = ref None in
  let usage =
    "usage: stanli-compile [--version] [--dump-stan-math-signatures] \
     [--model-only] [--stdlib] [--passes SPEC] [--include-path DIR]... \
     [--filename NAME] [--messages-json PATH] [-o|--output PATH] MODEL.stan" in
  let set_passes spec =
    match Stanli_pipeline.parse_pass_override spec with
    | Ok selected -> passes := Some selected
    | Error message -> raise (Arg.Bad ("--passes: " ^ message)) in
  let set_output path = output := Some path in
  Arg.parse
    [ ("--version", Arg.Set print_version, "print compiler version and exit")
    ; ( "--dump-stan-math-signatures"
      , Arg.Set dump_stan_math_signatures
      , "dump Stan Math function signatures to stdout and exit" )
    ; ("--model-only", Arg.Set model_only, "compile only model entry points")
    ; ( "--stdlib"
      , Arg.Set stdlib_mode
      , "compile stanli's Stan standard library (stanc3's --stdlib)" )
    ; ( "--passes"
      , Arg.String set_passes
      , "none, o1 (the shipping passes), or a comma-separated list of \
         optimization_settings field names (optionally starting with o1 and \
         using -<pass> to disable passes; preserve_stability cannot be \
         disabled)" )
    ; ( "--include-path"
      , Arg.String (fun path -> include_paths := path :: !include_paths)
      , "directory to search for Stan includes (repeatable)" )
    ; ( "--filename"
      , Arg.String (fun name -> filename := Some name)
      , "file name to print in diagnostics instead of 'string'" )
    ; ( "--messages-json"
      , Arg.String (fun path -> messages_json := Some path)
      , "also write the warnings to PATH as JSON" )
    ; ( "-o"
      , Arg.String set_output
      , "write portable MIR to PATH instead of stdout" )
    ; ( "--output"
      , Arg.String set_output
      , "write portable MIR to PATH instead of stdout" )
    ]
    (fun path ->
      match !model with
      | None -> model := Some path
      | Some _ -> raise (Arg.Bad "expected exactly one Stan source file"))
    usage;
  if !print_version then (
    let version =
      if String.equal Stanc_version.version "" then "stanc3"
      else "stanc3 " ^ Stanc_version.version in
    Printf.printf "%s (%s)\n" version Sys.os_type;
    exit 0);
  if !dump_stan_math_signatures then (
    Stan_math_signatures.pretty_print_all_math_sigs Format.std_formatter ();
    Format.pp_print_flush Format.std_formatter ();
    exit 0);
  if Option.is_none !model then (
    prerr_endline usage;
    exit 2);
  let path = Option.get !model in
  let code =
    try In_channel.with_open_bin path In_channel.input_all
    with Sys_error message ->
      prerr_endline message;
      exit 1 in
  let compilation =
    Stanli_pipeline.compile_portable ~model_only:!model_only
      ~stdlib_mode:!stdlib_mode ?passes:!passes ~model_name:"embedded_model" code
      ~include_source:
        (Frontend.Include_files.FileSystemPaths
           (List.rev !include_paths @ [Filename.dirname path]))
  in
  List.iter
    (fun warning ->
      Fmt.epr "%a@." (Frontend.Warnings.pp ?printed_filename:!filename ~code) warning)
    compilation.warnings;
  let write_file path writer =
    let channel =
      try open_out_bin path
      with Sys_error message ->
        prerr_endline message;
        exit 1 in
    try
      writer channel;
      close_out channel
    with Sys_error message ->
      close_out_noerr channel;
      prerr_endline message;
      exit 1 in
  Option.iter
    (fun path ->
      let warning w =
        `String
          (String.trim
             (Fmt.str "%a"
                (Frontend.Warnings.pp ?printed_filename:!filename ~code)
                w)) in
      let json =
        `Assoc [("warnings", `List (List.map warning compilation.warnings))]
      in
      write_file path (fun out ->
          Yojson.Basic.to_channel out json;
          output_char out '\n'))
    !messages_json;
  match compilation.result with
  | Ok encoded -> (
      match !output with
      | None -> print_string encoded
      | Some out_path ->
          write_file out_path (fun channel -> output_string channel encoded))
  | Error (Stanli_pipeline.Internal_error message)
   |Error (Stanli_pipeline.Unsupported message) ->
      prerr_endline message;
      exit 1
  | Error (Stanli_pipeline.Frontend_error error) ->
      Fmt.epr "%a@."
        (Frontend.Errors.pp ?printed_filename:!filename ~code)
        error;
      exit 1
