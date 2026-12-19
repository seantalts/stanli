#!/usr/bin/env bash
# Verifies that Stanli's runtime contains zero references to stan/math/rev,
# stan/math.hpp, stan::math::var, ChainableStack, LentStack, or
# recover_memory, both syntactically (source scan, ignoring comments) and
# transitively (optional preprocessor dependency check with --deps <build-dir>).
#
#   tools/check_no_rev.sh [--deps <build-dir>]
set -euo pipefail
cd "$(dirname "$0")/.."

python3 - <<'PY'
import pathlib, re, sys

patterns = [
    re.compile(r'#\s*include\s*[<"]stan/math/rev'),
    re.compile(r'#\s*include\s*[<"]stan/math\.hpp[>"]'),
    re.compile(r'\bstan::math::var\b'),
    re.compile(r'\bChainableStack\b'),
    re.compile(r'\bLentStack\b'),
    re.compile(r'\bempty_nested\b'),
    re.compile(r'\brecover_memory\b'),
    re.compile(r'\bprecomputed_gradients_vari\b'),
    re.compile(r'model_adapter\.hpp'),
    re.compile(r'lent_stack\.hpp'),
]

comment_re = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)

bad = []
for base in ("runtime/include", "runtime/src", "runtime/kernels"):
    for p in sorted(pathlib.Path(base).rglob("*")):
        if p.suffix not in {".h", ".hpp", ".c", ".cpp", ".inc"}:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        # Replace comments with newlines so line numbers stay accurate.
        stripped = comment_re.sub(lambda m: "\n" * m.group(0).count("\n"), text)
        for lineno, line in enumerate(stripped.splitlines(), 1):
            for pat in patterns:
                if pat.search(line):
                    bad.append(f"{p}:{lineno}: {line.strip()}")
                    break

if bad:
    print("check_no_rev: FAIL — forbidden rev/var references in runtime/:",
          file=sys.stderr)
    for b in bad:
        print("  " + b, file=sys.stderr)
    sys.exit(1)
print("check_no_rev: source scan OK (0 matches in runtime/)")
PY

if [ "${1:-}" = "--deps" ]; then
  BUILD_DIR=${2:?missing build dir after --deps}
  if [ ! -f "$BUILD_DIR/compile_commands.json" ]; then
    echo "check_no_rev: missing $BUILD_DIR/compile_commands.json" >&2
    exit 1
  fi
  python3 - "$BUILD_DIR" <<'PY'
import concurrent.futures, json, pathlib, re, shlex, subprocess, sys

build_dir = pathlib.Path(sys.argv[1])
repo = pathlib.Path.cwd().resolve()
cdb = json.loads((build_dir / "compile_commands.json").read_text())

entries = []
for e in cdb:
    f = pathlib.Path(e["file"]).resolve()
    try:
        rel = f.relative_to(repo)
    except ValueError:
        continue
    if rel.parts[:2] in (("runtime", "src"), ("runtime", "kernels")):
        entries.append((str(rel), e))

if not entries:
    print("check_no_rev: no runtime TUs found in compile_commands.json",
          file=sys.stderr)
    sys.exit(1)

def check_one(item):
    rel, e = item
    if "arguments" in e:
        cmd = list(e["arguments"])
    else:
        cmd = shlex.split(e["command"])
    if cmd and pathlib.Path(cmd[0]).name == "ccache":
        cmd = cmd[1:]
    out = []
    skip = False
    for tok in cmd:
        if skip:
            skip = False
            continue
        if tok == "-o":
            skip = True
            continue
        if tok in ("-c", "-MD", "-MMD"):
            continue
        if tok in ("-MF", "-MT", "-MQ"):
            skip = True
            continue
        out.append(tok)
    out.append("-M")
    r = subprocess.run(out, cwd=e["directory"], capture_output=True, text=True)
    if r.returncode != 0:
        return rel, f"compiler -M failed ({r.returncode}): {r.stderr.strip()}"
    hits = sorted(set(re.findall(r'\S*stan/math/rev/\S*', r.stdout)))
    if hits:
        return rel, f"transitively includes {len(hits)} rev header(s): {hits[:3]}"
    return rel, None

bad = []
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for rel, err in ex.map(check_one, entries):
        if err:
            bad.append((rel, err))

if bad:
    print(f"check_no_rev: FAIL — {len(bad)}/{len(entries)} runtime TUs include stan/math/rev/:",
          file=sys.stderr)
    for rel, err in bad:
        print(f"  {rel}: {err}", file=sys.stderr)
    sys.exit(1)
print(f"check_no_rev: transitive -M audit OK (0/{len(entries)} runtime TUs include stan/math/rev/)")
PY
fi
