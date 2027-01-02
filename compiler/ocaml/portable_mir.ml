open Std

(* Stateless, single-pass binary/base64 encoder for portable MIR v6
   (compiler/portable_ir/SCHEMA.md) from explicit Stanli_ir.program values.
   Record/variant wire layouts are generated in Portable_mir_gen from
   compiler/portable_ir/wire_spec.json; this file owns only the byte buffer,
   UTF-8 validation, base64 envelope, and iterative stack-safe else-if chain
   emitter. *)

let write_f64_le_hook : (bytes -> int -> float -> unit) option ref = ref None
let encode_envelope_hook : (bytes -> int -> string -> string) option ref =
  ref None

module Buffer_writer = struct
  type t =
    { mutable buf: bytes
    ; mutable len: int
    ; mutable total_string_bytes: int
    ; mutable total_list_items: int }

  let create capacity =
    { buf= Stdlib.Bytes.create (Int.max 16 capacity)
    ; len= 0
    ; total_string_bytes= 0
    ; total_list_items= 0 }

  let ensure_space w extra =
    let max_len = Sys.max_string_length in
    if extra < 0 || extra > max_len - w.len then
      invalid_arg "portable MIR: payload exceeds maximum buffer size";
    let needed = w.len + extra in
    let cap = Stdlib.Bytes.length w.buf in
    if needed > cap then (
      let half_max = max_len / 2 in
      let new_cap = ref cap in
      while !new_cap < needed do
        new_cap := if !new_cap >= half_max then max_len else !new_cap * 2
      done;
      let next = Stdlib.Bytes.create !new_cap in
      Stdlib.Bytes.blit w.buf 0 next 0 w.len;
      w.buf <- next)

  let add_u8 w value =
    if value < 0 || value > 0xff then invalid_arg "portable MIR: invalid u8";
    ensure_space w 1;
    Stdlib.Bytes.set w.buf w.len (Stdlib.Char.chr value);
    w.len <- w.len + 1

  let add_u32 w value =
    if value < 0 || (Sys.int_size > 32 && Int64.of_int value > 0xffff_ffffL)
    then invalid_arg "portable MIR: invalid u32";
    ensure_space w 4;
    let pos = w.len in
    Stdlib.Bytes.unsafe_set w.buf pos (Stdlib.Char.unsafe_chr (value land 0xff));
    Stdlib.Bytes.unsafe_set w.buf (pos + 1)
      (Stdlib.Char.unsafe_chr ((value lsr 8) land 0xff));
    Stdlib.Bytes.unsafe_set w.buf (pos + 2)
      (Stdlib.Char.unsafe_chr ((value lsr 16) land 0xff));
    Stdlib.Bytes.unsafe_set w.buf (pos + 3)
      (Stdlib.Char.unsafe_chr ((value lsr 24) land 0xff));
    w.len <- pos + 4

  let add_i32 w value =
    ensure_space w 4;
    let pos = w.len in
    (* Preserves all 32 bits on 63-bit native OCaml and 32-bit JS. *)
    let v = Int32.to_int value in
    Stdlib.Bytes.unsafe_set w.buf pos (Stdlib.Char.unsafe_chr (v land 0xff));
    Stdlib.Bytes.unsafe_set w.buf (pos + 1)
      (Stdlib.Char.unsafe_chr ((v lsr 8) land 0xff));
    Stdlib.Bytes.unsafe_set w.buf (pos + 2)
      (Stdlib.Char.unsafe_chr ((v lsr 16) land 0xff));
    Stdlib.Bytes.unsafe_set w.buf (pos + 3)
      (Stdlib.Char.unsafe_chr ((v lsr 24) land 0xff));
    w.len <- pos + 4

  let add_i64_bits w value =
    ensure_space w 8;
    let pos = w.len in
    (match !write_f64_le_hook with
    | Some write -> write w.buf pos value
    | None ->
        let bits = Int64.bits_of_float value in
        for shift = 0 to 7 do
          Stdlib.Bytes.unsafe_set w.buf (pos + shift)
            (Stdlib.Char.unsafe_chr
               Int64.(
                 to_int (logand (shift_right_logical bits (shift * 8)) 0xffL)))
        done);
    w.len <- pos + 8

  let validate_utf8 string =
    let length = String.length string in
    let continuation byte = byte land 0xc0 = 0x80 in
    let require condition =
      if not condition then
        raise (Stanli_ir.Not_supported "string literals must be valid UTF-8") in
    let rec loop i =
      if i < length then
        let byte = Char.code string.[i] in
        if byte < 0x80 then loop (i + 1)
        else if byte >= 0xc2 && byte <= 0xdf then (
          require (i + 1 < length && continuation (Char.code string.[i + 1]));
          loop (i + 2))
        else if byte >= 0xe0 && byte <= 0xef then (
          require (i + 2 < length);
          let second = Char.code string.[i + 1] in
          let third = Char.code string.[i + 2] in
          require (continuation third);
          require
            (if byte = 0xe0 then second >= 0xa0 && second <= 0xbf
             else if byte = 0xed then second >= 0x80 && second <= 0x9f
             else continuation second);
          loop (i + 3))
        else if byte >= 0xf0 && byte <= 0xf4 then (
          require (i + 3 < length);
          let second = Char.code string.[i + 1] in
          let third = Char.code string.[i + 2] in
          let fourth = Char.code string.[i + 3] in
          require (continuation third && continuation fourth);
          require
            (if byte = 0xf0 then second >= 0x90 && second <= 0xbf
             else if byte = 0xf4 then second >= 0x80 && second <= 0x8f
             else continuation second);
          loop (i + 4))
        else raise (Stanli_ir.Not_supported "string literals must be valid UTF-8") in
    loop 0

  let add_string w string =
    validate_utf8 string;
    let n = String.length string in
    if n > Portable_mir_tags.max_string_bytes then
      raise (Stanli_ir.Not_supported "portable MIR: model is too large (string limit)");
    if n > Portable_mir_tags.max_total_string_bytes - w.total_string_bytes then
      raise
        (Stanli_ir.Not_supported "portable MIR: model is too large (total string limit)");
    add_u32 w n;
    if n > 0 then (
      ensure_space w n;
      Stdlib.Bytes.blit_string string 0 w.buf w.len n;
      w.len <- w.len + n;
      w.total_string_bytes <- w.total_string_bytes + n)

  let add_empty_string w = add_u32 w 0
  let add_bool w value = add_u8 w (if value then 1 else 0)

  let add_list add_item w items =
    let n = List.length items in
    if n > Portable_mir_tags.max_list_items then
      raise (Stanli_ir.Not_supported "portable MIR: model is too large (list item limit)");
    if n > Portable_mir_tags.max_total_list_items - w.total_list_items then
      raise
        (Stanli_ir.Not_supported
           "portable MIR: model is too large (total list item limit)");
    w.total_list_items <- w.total_list_items + n;
    add_u32 w n;
    List.iter items ~f:(add_item w)

  let add_optional add_value w = function
    | None -> add_u8 w 0
    | Some value ->
        add_u8 w 1;
        add_value w value

  (* Iterative else-if chain emission: zero recursion down the chain and zero
     backpatching (every wrapped single-statement Block has count 1). *)
  let write_if_chain ~write_expr ~write_stmt w (stmt : Stanli_ir.stmt) =
    let open_count = ref 0 in
    let current = ref stmt in
    let more = ref true in
    while !more do
      more := false;
      match !current with
      | Stanli_ir.IfElse {cond; then_branch; else_branch} -> (
          add_u8 w Portable_mir_tags.stmt_if_else;
          write_expr w cond;
          add_u32 w (if Option.is_some else_branch then 2 else 1);
          write_stmt w then_branch;
          incr open_count;
          match else_branch with
          | None -> ()
          | Some (IfElse _ as next) ->
              current := next;
              more := true
          | Some (Block [IfElse _ as next]) ->
              add_u8 w Portable_mir_tags.stmt_block;
              add_u32 w 1;
              incr open_count;
              current := next;
              more := true
          | Some other -> write_stmt w other)
      | other -> write_stmt w other
    done;
    for _ = 1 to !open_count do
      add_empty_string w
    done
end

module Codec = Portable_mir_gen.Make (Buffer_writer)

let base64_alphabet =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"

let encode_envelope (w : Buffer_writer.t) =
  let length = w.len in
  if length > Portable_mir_tags.envelope_max_payload_bytes then
    raise (Stanli_ir.Not_supported "portable MIR: model is too large (envelope limit)");
  let input = w.buf in
  let magic = Portable_mir_tags.magic_v6 in
  match !encode_envelope_hook with
  | Some fn -> fn input length magic
  | None ->
  let magic_len = Portable_mir_tags.magic_size in
  let out_len = magic_len + ((length + 2) / 3 * 4) in
  let output = Stdlib.Bytes.create out_len in
  Stdlib.Bytes.blit_string magic 0 output 0 magic_len;
  let pos = ref magic_len in
  let emit value =
    Stdlib.Bytes.set output !pos base64_alphabet.[value];
    incr pos in
  let rec loop offset =
    if offset + 3 <= length then (
      let a = Char.code (Stdlib.Bytes.get input offset) in
      let b = Char.code (Stdlib.Bytes.get input (offset + 1)) in
      let c = Char.code (Stdlib.Bytes.get input (offset + 2)) in
      emit (a lsr 2);
      emit (((a land 0x03) lsl 4) lor (b lsr 4));
      emit (((b land 0x0f) lsl 2) lor (c lsr 6));
      emit (c land 0x3f);
      loop (offset + 3))
    else if offset < length then (
      let a = Char.code (Stdlib.Bytes.get input offset) in
      emit (a lsr 2);
      if offset + 1 < length then (
        let b = Char.code (Stdlib.Bytes.get input (offset + 1)) in
        emit (((a land 0x03) lsl 4) lor (b lsr 4));
        emit ((b land 0x0f) lsl 2);
        Stdlib.Bytes.set output !pos '=')
      else (
        emit ((a land 0x03) lsl 4);
        Stdlib.Bytes.set output !pos '=';
        Stdlib.Bytes.set output (!pos + 1) '=')) in
  loop 0;
  Stdlib.Bytes.unsafe_to_string output

let encode (program : Stanli_ir.program) =
  let w = Buffer_writer.create 32768 in
  Codec.write_program_payload w program;
  encode_envelope w
