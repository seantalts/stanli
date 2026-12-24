"""The pinned Stan toolchain: deps/pins.env and the checks that enforce it."""
import hashlib
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
PINS_FILE = REPO / "deps" / "pins.env"
# CmdStan's compiler, built from STANC3_UPSTREAM_SHA rather than stanli's fork.
PINNED_STANC = REPO / "deps" / "stanc3" / "stanc-pinned"
STAMP_NAME = ".stanli-build-stamp"
SETUP_COMMAND = "harnesses/conformance/fetch_cmdstan.sh"
MAKE_FLAGS = ("CXXFLAGS_OPTIM_SUNDIALS=-fPIC",)
LABELS = {
    "cmdstan_head": "CmdStan HEAD",
    "stan_head": "Stan (stan submodule) HEAD",
    "math_head": "Stan Math HEAD",
    "cmdstan_tree": "CmdStan tracked files",
    "cmdstan_stanc": "CmdStan bin/stanc sha256",
    "stanc": "stanc sha256",
    "pinned_stanc_provenance": "deps/stanc3/stanc-pinned built from upstream stanc3",
}


def embed_dir(root=REPO, *, strict=False):
    """Directory holding the embedded-stanc artifacts for `root`."""
    root = pathlib.Path(root)
    script = "source tools/stanc_embed/provenance.sh && stanc_embed_dir"
    try:
        out = subprocess.check_output(
            ["bash", "-c", script], cwd=root, text=True,
            stderr=None if strict else subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        if strict:
            raise
        return root / "deps" / "stanc3" / "embed" / "unavailable"
    return pathlib.Path(out.strip())


def resolve_stanli_compile(root=REPO, *, explicit=None, hints=(),
                           env_var="STANLI_COMPILE", verify_pin=False,
                           allow_fallback=True, windows=None):
    """Locate the stanli-compile executable for `root`.

    Checks, in order: `explicit`, `$env_var`, `hints`,
    `embed_dir(root)/stanli-compile(.exe)`, `deps/stanc3/stanli-compile(.exe)`,
    and (when `allow_fallback` is true) `deps/stanc3/stanc(.exe)`.
    When `verify_pin` is true, validates the companion `.stamp` file against
    `deps/pins.env`'s `STANC3_SRC_SHA`.
    """
    root = pathlib.Path(root)
    if windows is None:
        windows = os.name == "nt"
    suffix = ".exe" if windows else ""
    name = "stanli-compile" + suffix
    if explicit is not None:
        chosen = pathlib.Path(explicit)
    elif env_var and os.environ.get(env_var):
        chosen = pathlib.Path(os.environ[env_var])
    else:
        chosen = None
        for hint in hints:
            cand = pathlib.Path(hint)
            if cand.is_file():
                chosen = cand
                break
        if chosen is None:
            embed = embed_dir(root) / name
            deps_cli = root / "deps" / "stanc3" / name
            if embed.is_file():
                chosen = embed
            elif deps_cli.is_file():
                chosen = deps_cli
            elif allow_fallback:
                deps_stanc = root / "deps" / "stanc3" / ("stanc" + suffix)
                chosen = deps_stanc if deps_stanc.is_file() else embed
            else:
                chosen = embed
    if verify_pin:
        stamp = chosen.with_name(chosen.name + ".stamp")
        expected = pins()["STANC3_SRC_SHA"]
        if not chosen.is_file():
            raise RuntimeError(f"{chosen} is missing; build it with {EMBED_FIX}")
        try:
            fields = _stamp_fields(stamp)
        except OSError:
            found = "no record"
        else:
            found = fields.get("stanc3_src_sha") or stamp.read_text().strip()
        if found != expected:
            raise RuntimeError(
                f"{chosen} was built from {found}, not STANC3_SRC_SHA={expected} "
                f"in deps/pins.env; rebuild it with {EMBED_FIX}")
    return chosen


def stanli_compile():
    return embed_dir() / ("stanli-compile.exe" if os.name == "nt" else "stanli-compile")


def parse_pins(text):
    pins = {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not key.isidentifier():
            raise ValueError(f"pins file line {number} is not KEY=value: {line!r}")
        pins[key] = value
    return pins


def pins():
    return parse_pins(PINS_FILE.read_text())


def cmdstan_version():
    return pins()["CMDSTAN_TAG"].removeprefix("v")


def cmdstan_release(head):
    return cmdstan_version() if head == pins()["CMDSTAN_SHA"] else head[:12]


def _git(path, *args):
    path = pathlib.Path(path)
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={path.resolve()}", "-C", str(path), *args],
        text=True, stderr=subprocess.DEVNULL).rstrip("\n")


def git_head(path):
    return _git(path, "rev-parse", "HEAD").strip()


def require_stanc3_src(path):
    """Fail unless the stanc3 source checkout at path is at STANC3_SRC_SHA."""
    want = pins()["STANC3_SRC_SHA"]
    try:
        head = git_head(path)
    except (OSError, subprocess.CalledProcessError):
        head = "not a checkout"
    if head != want:
        raise SystemExit(f"{path} is at {head}, deps/pins.env wants "
                         f"STANC3_SRC_SHA={want}")


def sha256_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def default_stanc(cmdstan_dir):
    cmdstan_dir = pathlib.Path(cmdstan_dir)
    exe = cmdstan_dir / "bin" / "stanc.exe"
    return exe if exe.exists() else cmdstan_dir / "bin" / "stanc"


def _heads(cmdstan_dir):
    cmdstan_dir = pathlib.Path(cmdstan_dir)
    return dict(cmdstan=git_head(cmdstan_dir),
                stan=git_head(cmdstan_dir / "stan"),
                math=git_head(cmdstan_dir / "stan" / "lib" / "stan_math"))


def require_pinned_toolchain(cmdstan_dir, stanc_path=None, allow_unpinned=False,
                             stanc_declared=False):
    """Refuse to compile against anything but the toolchain in deps/pins.env.

    Returns {"mismatches": [...], "stanc_sha256": ...}. A mismatch raises
    ValueError unless allow_unpinned, in which case the caller records the
    returned entries. CmdStan's own bin/stanc is always checked. A stanc_path
    is checked against the pinned compiler unless stanc_declared says it was
    chosen on purpose; the sha256 of the compiler in use is returned either way.
    """
    cmdstan_dir = pathlib.Path(cmdstan_dir)
    pin = pins()
    try:
        heads = _heads(cmdstan_dir)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"{cmdstan_dir} is not a CmdStan git checkout") from exc

    mismatches = []

    def check(name, expected, found):
        if expected != found:
            mismatches.append(dict(check=name, expected=expected, found=found))

    check("cmdstan_head", pin["CMDSTAN_SHA"], heads["cmdstan"])
    check("stan_head", pin["STAN_SHA"], heads["stan"])
    check("math_head", pin["MATH_SHA"], heads["math"])
    dirty = [line for line in _git(cmdstan_dir, "status", "--porcelain",
                                   "--untracked-files=no",
                                   "--ignore-submodules=untracked").splitlines()
             if line[3:] != "make/local"]
    check("cmdstan_tree", "no tracked changes", "; ".join(dirty) or "no tracked changes")

    pinned = pathlib.Path(PINNED_STANC)
    provenance = pathlib.Path(str(pinned) + ".src")
    recorded = provenance.read_text().strip() if provenance.exists() else None
    check("pinned_stanc_provenance", pin["STANC3_UPSTREAM_SHA"], recorded)
    pinned_sha = sha256_file(pinned) if pinned.exists() else None
    installed = default_stanc(cmdstan_dir)
    installed_sha = sha256_file(installed) if installed.exists() else None
    check("cmdstan_stanc", pinned_sha, installed_sha)
    stanc_sha = installed_sha
    if stanc_path is not None:
        stanc_sha = sha256_file(stanc_path)
        if not stanc_declared:
            check("stanc", pinned_sha, stanc_sha)

    if mismatches and not allow_unpinned:
        lines = [f"  {LABELS[m['check']]}: expected {m['expected']}, found {m['found']}"
                 for m in mismatches]
        raise ValueError(
            f"{cmdstan_dir} does not match deps/pins.env:\n" + "\n".join(lines)
            + f"\nRun {SETUP_COMMAND} (tools/dev_setup.sh --corpus) in the checkout"
              " that owns deps/cmdstan to install the pinned toolchain.")
    return dict(mismatches=mismatches, stanc_sha256=stanc_sha)


# Every local checkout that deps/pins.env pins: the path under the repository,
# the pin, and the setup command that puts it back (None when only git does).
# A checkout that is absent is not checked; one that is present must be the
# top of a git checkout at its pin. Only HEAD is compared: deps/fetch.sh
# patches deps/math, and dune subst edits deps/stanc3-src.
CHECKOUTS = (
    ("deps/math", "MATH_SHA", "./deps/fetch.sh"),
    ("deps/stan", "STAN_SHA", "./deps/fetch.sh"),
    ("deps/fmt", "FMT_SHA", "./deps/fetch.sh"),
    ("deps/cmdstan", "CMDSTAN_SHA", SETUP_COMMAND),
    ("deps/cmdstan/stan", "STAN_SHA", SETUP_COMMAND),
    ("deps/cmdstan/stan/lib/stan_math", "MATH_SHA", SETUP_COMMAND),
    ("deps/bridgestan", "BRIDGESTAN_SHA", SETUP_COMMAND),
    ("deps/posteriordb", "PDB_SHA", None),
    ("deps/stanc3-src", "STANC3_SRC_SHA", "tools/dev_setup.sh --no-build"),
    ("deps/stanc3-upstream-src", "STANC3_UPSTREAM_SHA",
     "harnesses/conformance/build_stanc.sh"),
)
# Compilers built from a pinned stanc3 revision, and the file in which each
# build records that revision.
COMPILER_RECORDS = (
    (("deps/stanc3/stanc", "deps/stanc3/stanc.exe"), "deps/stanc3/stanc.src",
     "STANC3_SRC_SHA", "tools/dev_setup.sh --no-build"),
    (("deps/stanc3/stanc-pinned",), "deps/stanc3/stanc-pinned.src",
     "STANC3_UPSTREAM_SHA", "harnesses/conformance/build_stanc.sh"),
)
# The artifacts in one embedded-compiler directory (deps/stanc3/embed/<key>).
EMBED_ARTIFACTS = ("stanc_embed.o", "stanli-compile")
EMBED_FIX = "tools/dev_setup.sh --embed --no-build"


def active_embed_dir(root=REPO):
    """The embedded-compiler directory for `root`'s pins and compiler inputs.

    Unlike embed_dir(), a failure raises instead of naming a directory that
    does not exist, because a checker that cannot find the directory would
    otherwise pass without looking at it.
    """
    return embed_dir(root, strict=True)


def _checkout_head(path):
    """HEAD of the git checkout whose top level is path.

    Raises ValueError when path is not the top of a checkout. git searches
    upward, so without this a plain directory inside stanli's own checkout
    would report stanli's HEAD. The prefix git prints is relative, which
    avoids comparing its path spelling with Python's (MSYS git on Windows).
    """
    try:
        prefix = _git(path, "rev-parse", "--show-prefix")
        head = git_head(path)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("present but not a git checkout") from exc
    if prefix.strip():
        top = _git(path, "rev-parse", "--show-toplevel")
        raise ValueError(f"present but not a git checkout (git found {top})")
    return head


def _stamp_fields(path):
    fields = {}
    for line in pathlib.Path(path).read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator:
            fields[key] = value
    return fields


def check_deps(root=REPO, pin=None, embed_dir=None):
    """Compare every present checkout and compiler record with deps/pins.env.

    Returns a list of problems, each a dict with the artifact name, the
    expected and actual values, and the command that fixes it. Absent
    checkouts and artifacts are not problems. embed_dir, when given, is the
    one embedded-compiler directory this tree uses; directories for other
    keys are caches for other revisions and are not checked.
    """
    root = pathlib.Path(root)
    pin = pins() if pin is None else pin
    problems = []

    def problem(name, key, found, fix):
        problems.append(dict(name=name, key=key, expected=pin[key], found=found,
                             fix=fix))

    for relative, key, fix in CHECKOUTS:
        path = root / relative
        if not path.exists() and not path.is_symlink():
            continue
        checkout = (f"git -C {relative} fetch origin {pin[key]} && "
                    f"git -C {relative} checkout --detach {pin[key]}")
        if not path.is_dir():
            problem(relative, key, "present but not a directory",
                    fix or f"remove {relative} and fetch it again")
            continue
        try:
            head = _checkout_head(path)
        except ValueError as exc:
            problem(relative, key, str(exc),
                    fix or f"remove {relative} and fetch it again")
            continue
        if head != pin[key]:
            problem(relative, key, head, checkout + (f", or run {fix}" if fix else ""))

    for executables, record, key, fix in COMPILER_RECORDS:
        record_path = root / record
        built = [name for name in executables if (root / name).exists()]
        if record_path.exists():
            recorded = record_path.read_text().strip()
            if recorded != pin[key]:
                problem(record, key, recorded or "an empty record", fix)
        elif built:
            problem(record, key, f"{built[0]} has no {record}", fix)

    if embed_dir is not None:
        embed_dir = pathlib.Path(embed_dir)
        for artifact in EMBED_ARTIFACTS:
            path = embed_dir / artifact
            stamp = pathlib.Path(str(path) + ".stamp")
            try:
                name = stamp.relative_to(root).as_posix()
            except ValueError:
                name = str(stamp)
            if not path.exists():
                continue
            if not stamp.exists():
                problem(name, "STANC3_SRC_SHA", f"{artifact} has no provenance stamp",
                        EMBED_FIX)
                continue
            fields = _stamp_fields(stamp)
            if fields.get("stanc3_src_sha") != pin["STANC3_SRC_SHA"]:
                problem(name, "STANC3_SRC_SHA",
                        fields.get("stanc3_src_sha", "no stanc3_src_sha"), EMBED_FIX)
            if "OCAML_VERSION" in pin and fields.get("ocaml_version") != pin["OCAML_VERSION"]:
                problem(name, "OCAML_VERSION",
                        fields.get("ocaml_version", "no ocaml_version"), EMBED_FIX)
    return problems


def format_problems(problems):
    lines = [f"{len(problems)} local dependencies do not match deps/pins.env:"]
    for p in problems:
        lines.append(f"  {p['name']}: deps/pins.env {p['key']}={p['expected']}, "
                     f"found {p['found']}\n    fix: {p['fix']}")
    return "\n".join(lines)


def compiler_identity(cmdstan_dir):
    printed = subprocess.check_output(["make", "-s", "-C", str(cmdstan_dir), "print-CXX"],
                                      text=True, stderr=subprocess.DEVNULL)
    cxx = printed.split("=", 1)[1].strip()
    version = subprocess.check_output([cxx, "--version"], text=True).splitlines()[:2]
    return f"{cxx}: " + " / ".join(version)


def build_stamp(cmdstan_dir):
    heads = _heads(cmdstan_dir)
    stanc = default_stanc(cmdstan_dir)
    return "".join(f"{key}={value}\n" for key, value in (
        ("cmdstan", heads["cmdstan"]), ("stan", heads["stan"]), ("math", heads["math"]),
        ("stanc_sha256", sha256_file(stanc)),
        ("compiler", compiler_identity(cmdstan_dir)),
        ("make_flags", " ".join(MAKE_FLAGS))))


def stamp_is_current(cmdstan_dir):
    stamp = pathlib.Path(cmdstan_dir) / STAMP_NAME
    return stamp.exists() and stamp.read_text() == build_stamp(cmdstan_dir)


def check_deps_main(embed_dir=None):
    """Check this checkout; embed_dir defaults to the active embed directory."""
    embed_dir = active_embed_dir() if embed_dir is None else pathlib.Path(embed_dir)
    problems = check_deps(embed_dir=embed_dir)
    if problems:
        print(format_problems(problems), file=sys.stderr)
        return 1
    print(f"local dependencies match deps/pins.env (embedded compiler: {embed_dir})")
    return 0


def main(argv):
    if argv[1:] == ["make-flags"]:
        print(" ".join(MAKE_FLAGS))
        return 0
    if argv[1:2] == ["check-deps"]:
        return check_deps_main(argv[2] if len(argv) > 2 else None)
    command, cmdstan_dir = argv[1], pathlib.Path(argv[2])
    if command == "require":
        try:
            require_pinned_toolchain(cmdstan_dir)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        return 0
    if command == "stamp-current":
        return 0 if stamp_is_current(cmdstan_dir) else 1
    if command == "write-stamp":
        (cmdstan_dir / STAMP_NAME).write_text(build_stamp(cmdstan_dir))
        return 0
    print("usage: toolchain.py require|stamp-current|write-stamp CMDSTAN_DIR | make-flags"
          " | check-deps [EMBED_DIR]",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
