val encode : Stanli_ir.program -> string
(** Pure, stateless single-pass binary/base64 encoder for portable MIR v6
    ([compiler/portable_ir/SCHEMA.md]). *)

val write_f64_le_hook : (bytes -> int -> float -> unit) option ref
(** Optional target-specific hook writing the IEEE-754 little-endian bytes of a
    float into [buf] starting at [pos] (used by the JavaScript target to avoid
    [Int64] allocations). *)

val encode_envelope_hook : (bytes -> int -> string -> string) option ref
(** Optional target-specific hook returning [magic ^ base64(buf[0..len-1])]
    (used by the JavaScript target to route through native [btoa]). *)
