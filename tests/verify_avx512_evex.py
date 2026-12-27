#!/usr/bin/env python3
"""Verify veclift x64-avx512 EVEX encodings against GNU as + objdump.

Reads an oracle TSV emitted by `test_veclift_avx512 --emit-oracle <path>` and:
  1. For every INST entry:
       - Assembles the GAS Intel-syntax line with GNU `as --64` (using `{evex}`
         where requested) and verifies EXACT byte-for-byte match against
         veclift's emitted bytes.
       - Disassembles veclift's emitted bytes with GNU `objdump -D -b binary
         -m i386:x86-64 -M intel` and asserts zero `(bad)` decodings and
         exact instruction count == 1.
  2. For every FUNC entry:
       - Strips the trailing 64-byte aligned literal pool of known splat
         constants (and preceding 0xCC int3 alignment padding).
       - Disassembles the full function body with GNU `objdump` and asserts:
           * ZERO `(bad)` / `(invalid)` / unknown decodings
           * ZERO legacy/VEX-only AVX2 ops (vblendvpd, vroundpd, vroundsd,
             vmovmskpd, vblendpd, vextractf128)
           * Every instruction decodes cleanly to valid x86-64 / AVX-512.

Can run locally on Linux x86-64 or remotely via `--ssh <host>`.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile


FORBIDDEN_MNEMS = {
    "vblendvpd",
    "vroundpd",
    "vroundsd",
    "vmovmskpd",
    "vblendpd",
    "vextractf128",
}

OBJDUMP_LINE_RE = re.compile(
    r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2}\s+)+)\s*(.*)$"
)


def parse_objdump(text: str):
    insns = []
    for line in text.splitlines():
        m = OBJDUMP_LINE_RE.match(line)
        if not m:
            continue
        hex_bytes = "".join(m.group(1).split())
        asm = m.group(2).strip()
        if not asm and insns:
            prev_hex, prev_asm = insns[-1]
            insns[-1] = (prev_hex + hex_bytes, prev_asm)
        else:
            insns.append((hex_bytes, asm))
    return insns


def strip_literal_pool(data: bytes, known_lits: set) -> bytes:
    """Strip trailing 64-byte aligned splat literals and preceding 0xCC pad."""
    end = len(data)
    while end >= 64 and end % 64 == 0:
        chunk = data[end - 64 : end]
        words = [
            int.from_bytes(chunk[i : i + 8], "little") for i in range(0, 64, 8)
        ]
        if len(set(words)) == 1 and words[0] in known_lits:
            end -= 64
        else:
            break
    while end > 0 and data[end - 1] == 0xCC:
        end -= 1
    return data[:end]


def run_remote_check(oracle_text: str, ssh_host: str):
    remote_script = r'''
import os, re, subprocess, sys, tempfile

FORBIDDEN = {"vblendvpd","vroundpd","vroundsd","vmovmskpd","vblendpd","vextractf128"}
LINE_RE = re.compile(r"^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2}\s+)+)\s*(.*)$")

def parse_dis(text):
    out = []
    for line in text.splitlines():
        m = LINE_RE.match(line)
        if m:
            hx = "".join(m.group(2).split())
            asm = m.group(3).strip()
            if not asm and out:
                off, prev_hx, prev_asm = out[-1]
                out[-1] = (off, prev_hx + hx, prev_asm)
            else:
                out.append((int(m.group(1), 16), hx, asm))
    return out

def strip_lits(data, known):
    end = len(data)
    while end >= 64 and end % 64 == 0:
        chunk = data[end-64:end]
        words = [int.from_bytes(chunk[i:i+8], "little") for i in range(0, 64, 8)]
        if len(set(words)) == 1 and words[0] in known:
            end -= 64
        else:
            break
    while end > 0 and data[end-1] == 0xCC:
        end -= 1
    return data[:end]

insts = []
funcs = []
for raw in sys.stdin:
    raw = raw.rstrip("\n")
    if not raw:
        continue
    parts = raw.split("\t")
    if parts[0] == "INST":
        insts.append((parts[1], parts[2], parts[3]))
    elif parts[0] == "FUNC":
        known = {int(x, 16) for x in parts[3].split(",") if x}
        funcs.append((parts[1], parts[2], known))

failures = 0
with tempfile.TemporaryDirectory(prefix="veclift_avx512_") as td:
    # Batch-assemble all INST GAS lines into one object file separated by labels.
    asm_path = os.path.join(td, "oracle.s")
    obj_path = os.path.join(td, "oracle.o")
    with open(asm_path, "w") as f:
        f.write(".intel_syntax noprefix\n.text\n")
        for idx, (name, _hx, gas) in enumerate(insts):
            f.write(f".global _c{idx}\n_c{idx}:\n  {gas}\n")
        f.write(".global _cend\n_cend:\n")

    res = subprocess.run(["as", "--64", "-o", obj_path, asm_path], capture_output=True, text=True)
    if res.returncode != 0:
        print("FAIL: GNU as failed:\n" + res.stderr)
        sys.exit(1)

    dis = subprocess.run(["objdump", "-d", "-M", "intel", obj_path], capture_output=True, text=True)
    if dis.returncode != 0:
        print("FAIL: objdump failed:\n" + dis.stderr)
        sys.exit(1)

    # Parse assembled bytes per symbol.
    sym_bytes = {}
    cur = None
    for line in dis.stdout.splitlines():
        sm = re.match(r"^[0-9a-f]+\s+<(_c\d+|_cend)>:", line)
        if sm:
            cur = sm.group(1)
            sym_bytes[cur] = ""
            continue
        if cur and cur != "_cend":
            lm = LINE_RE.match(line)
            if lm:
                sym_bytes[cur] += "".join(lm.group(2).split())

    # Compare every INST byte-for-byte against GNU as.
    if not insts:
        print("FAIL: zero INST oracle entries provided")
        sys.exit(1)
    if len(sym_bytes) < len(insts):
        print(f"FAIL: objdump parsed only {len(sym_bytes)}/{len(insts)} symbols")
        sys.exit(1)
    exact_matches = 0
    for idx, (name, got_hex, gas) in enumerate(insts):
        exp_hex = sym_bytes.get(f"_c{idx}", "")
        if got_hex != exp_hex:
            print(f"FAIL BYTE MISMATCH {name}: gas='{gas}' got={got_hex} exp={exp_hex}")
            failures += 1
        else:
            exact_matches += 1

    # Also disassemble all veclift INST bytes in one flat binary stream.
    bin_path = os.path.join(td, "insts.bin")
    raw_all = bytearray()
    offsets = []
    for name, got_hex, _gas in insts:
        offsets.append((len(raw_all), name, got_hex))
        raw_all.extend(bytes.fromhex(got_hex))
    with open(bin_path, "wb") as f:
        f.write(raw_all)
    bdis = subprocess.run(
        ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", bin_path],
        capture_output=True, text=True
    )
    if bdis.returncode != 0:
        print(f"FAIL: flat objdump failed (rc={bdis.returncode}):\n{bdis.stderr}")
        sys.exit(1)
    insns = parse_dis(bdis.stdout)
    if not insns:
        print("FAIL: flat objdump decoded 0 instructions")
        sys.exit(1)
    if len(insns) != len(insts):
        print(f"FAIL: flat objdump decoded {len(insns)} instructions, expected {len(insts)}")
        failures += 1
    decoded_inst_bytes = sum(len(bytes.fromhex(x[1])) for x in insns)
    if decoded_inst_bytes != len(raw_all):
        print(f"FAIL: flat objdump decoded {decoded_inst_bytes}/{len(raw_all)} bytes")
        failures += 1
    bad_insts = [x for x in insns if "(bad)" in x[2] or "invalid" in x[2].lower()]
    if bad_insts:
        for off, hx, txt in bad_insts[:20]:
            print(f"FAIL BAD INST AT 0x{off:x}: {hx}  {txt}")
        failures += len(bad_insts)

    # Verify every compiled FUNC body.
    if not funcs:
        print("FAIL: zero FUNC oracle entries provided")
        sys.exit(1)
    func_insn_total = 0
    for name, got_hex, known in funcs:
        body = strip_lits(bytes.fromhex(got_hex), known)
        if not body:
            print(f"FAIL EMPTY FUNC BODY {name}")
            failures += 1
            continue
        fpath = os.path.join(td, f"{name}.bin")
        with open(fpath, "wb") as f:
            f.write(body)
        fdis = subprocess.run(
            ["objdump", "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", fpath],
            capture_output=True, text=True
        )
        if fdis.returncode != 0:
            print(f"FAIL: objdump failed for {name} (rc={fdis.returncode}):\n{fdis.stderr}")
            failures += 1
            continue
        fins = parse_dis(fdis.stdout)
        if not fins:
            print(f"FAIL: objdump decoded 0 instructions for {name}")
            failures += 1
            continue
        decoded_func_bytes = sum(len(bytes.fromhex(x[1])) for x in fins)
        if decoded_func_bytes != len(body):
            print(f"FAIL: objdump decoded {decoded_func_bytes}/{len(body)} bytes for {name}")
            failures += 1
        func_insn_total += len(fins)
        for off, hx, txt in fins:
            if "(bad)" in txt or "invalid" in txt.lower():
                print(f"FAIL BAD FUNC INSN {name}+0x{off:x}: {hx}  {txt}")
                failures += 1
            mnem = txt.split()[0] if txt else ""
            if mnem in FORBIDDEN:
                print(f"FAIL FORBIDDEN AVX2-ONLY INSN {name}+0x{off:x}: {hx}  {txt}")
                failures += 1
            if re.search(r"\b(vmovups|vblend|vround|vmovmsk)", txt) and mnem != "vblendmpd":
                print(f"FAIL UNEXPECTED INSN {name}+0x{off:x}: {hx}  {txt}")
                failures += 1

    if func_insn_total == 0:
        print("FAIL: zero total decoded function instructions")
        failures += 1
    print(f"ORACLE INST: {exact_matches}/{len(insts)} exact byte-for-byte matches vs GNU as; {len(bad_insts)} (bad) decodings")
    print(f"ORACLE FUNC: {len(funcs)} compiled functions, {func_insn_total} decoded instructions, {failures} total failures")
sys.exit(0 if failures == 0 else 1)
'''
    if ssh_host:
        import base64

        encoded = base64.b64encode(remote_script.encode("utf-8")).decode("ascii")
        cmd = [
            "ssh",
            ssh_host,
            f"python3 -c 'import base64; exec(base64.b64decode(\"{encoded}\").decode())'",
        ]
    else:
        cmd = ["python3", "-c", remote_script]
    res = subprocess.run(cmd, input=oracle_text, text=True)
    return res.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle_tsv", help="Path to TSV from test_veclift_avx512 --emit-oracle")
    ap.add_argument("--ssh", default="", help="Optional SSH host with GNU binutils (e.g. my-linux-host)")
    args = ap.parse_args()
    with open(args.oracle_tsv, "r") as f:
        text = f.read()
    sys.exit(run_remote_check(text, args.ssh))


if __name__ == "__main__":
    main()
