#!/usr/bin/env python3
"""Assemble the self-contained CRAN source package of stanli.

The R package in r/ loads a separately downloaded runtime. The CRAN package
instead compiles the runtime into stanli.so from source, without the
embedded stanc3 (R compiles models with inst/js/stanc.js). It includes the
native JIT, which runs on ARM64 and x86-64; on other CPUs the interpreter
runs every model. This script stages that package and builds its tarball:

  * r/ as tracked in git, with a DESCRIPTION that links to BH, RcppParallel
    and StanHeaders;
  * src/runtime/: the runtime sources that cmake/StanliSources.cmake lists,
    less the excluded ones below, and the headers they include;
  * src/veclift/: the JIT's code generator, from libs/veclift: the sources
    that its CMakeLists.txt compiles and all of its headers;
  * src/include/: only the pinned Stan Math, Stan and RapidJSON headers that
    those sources include, found by running the compiler with -MM on every
    source;
  * src/sundials/: SUNDIALS' nvector_serial.c (for the fixed-length vector
    sources) and the minimal ARKODE ERKStep headers and sources (StanHeaders
    does not ship arkode/). The rest of SUNDIALS comes from StanHeaders'
    libStanHeaders.a; Boost, Eigen and TBB come from BH, RcppEigen and
    RcppParallel.

Because stanli's runtime uses no stan::math::var / stan/math/rev (the only
reason Stan Math required its patched Eigen 5.0.1 over Eigen 3.4), the package
links directly to CRAN's RcppEigen.

  tools/build_cran_tarball.py [--out DIR] [--check] [--jobs N]

--check also verifies the result. It extracts the tarball outside the
repository, runs -MM over every source again with only the extracted package
and the R packages on the include path, and fails if a header is missing or
if a Stan header resolves to StanHeaders' older copy. It also checks the
tarball size, path lengths, the Makevars files and the source inventory.

The staging and tracing need R with BH, RcppEigen, RcppParallel and StanHeaders
installed, because the trace uses their headers.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import unicodedata

REPO = pathlib.Path(__file__).resolve().parent.parent
CRAN_TEMPLATES = REPO / "tools" / "cran"

# Bytes. CRAN asks for small packages; this is the budget for this one.
SIZE_LIMIT = 4_000_000

# Appended to the staged NAMESPACE. Loading these namespaces loads their
# libraries before R loads stanli.so: RcppParallel's TBB, which Linux links
# through the global symbols that RcppParallel's .onLoad makes, and on
# Windows StanHeaders.dll, whose SUNDIALS stanli.dll imports. Windows binds
# an import to a DLL of that name that the process has already loaded.
NAMESPACE_IMPORTS = ("importFrom(RcppParallel, RcppParallelLibs)\n"
                     "importFrom(StanHeaders, stanFunction)\n")

# What R CMD check reports as a pragma that suppresses diagnostics (see
# tools:::.check_pragmas). CRAN asks packages not to have them.
SUPPRESSING_PRAGMA = re.compile(
    r"^(\s*#pragma (GCC|clang) diagnostic ignored)", re.M)

# Longest path that a ustar tarball stores without an extension. R CMD check
# warns about longer ones.
PATH_LIMIT = 100

# Sources that the shared library compiles but the CRAN package does not,
# with the reason. Every runtime/**/*.cpp and *.c and every
# libs/veclift/src/*.cpp is either compiled or listed here; --check
# enforces that.
EXCLUDED_SOURCES = {
    "runtime/src/stanc_embed_c.cpp":
        "the embedded stanc3 compiler; R compiles models with inst/js/stanc.js",
    "runtime/src/tbb_stub.cpp":
        "stub for TBB symbols in standalone builds; R links RcppParallel",
    "runtime/kernels/avx2_dispatch_kernels.cpp":
        "isolated x86-64 -mavx2 -mno-fma dispatch TU; CRAN builds stay portable",
    "libs/veclift/src/emit_wasm.cpp":
        "the WebAssembly back end, which only an Emscripten build calls",
    "libs/veclift/src/interp.cpp":
        "veclift's reference interpreter, which only its tests call",
}
# The headers of those sources, which no staged file includes.
EXCLUDED_HEADERS = {"libs/veclift/include/veclift/interp.hpp"}

# Includes in staged files that name a header the package does not stage.
# The trace cannot see these because the preprocessor skips them; each is
# guarded by a macro the package never defines. --check fails on any other,
# such as a header that only Windows includes.
KNOWN_UNSTAGED_INCLUDES = {
    # STAN_OPENCL and STAN_MPI.
    "stan/math/opencl/plain_type.hpp", "stan/math/opencl/prim.hpp",
    "stan/math/opencl/prim_constraint.hpp", "stan/math/opencl/rev.hpp",
    "stan/math/opencl/rev/vari.hpp", "stan/math/opencl/rev_constraint.hpp",
    "stan/math/opencl/value_type.hpp",
    "stan/math/prim/functor/map_rect_mpi.hpp",
    # runtime/src/data.cpp defines rapidjson_parser.hpp's include guard
    # before Stan's json_data_handler.hpp includes it.
    "rapidjson/istreamwrapper.h", "stan/io/validate_zero_buf.hpp",
    # RapidJSON: MSVC before 2013 only, and an example in a comment.
    "msinttypes/stdint.h", "msinttypes/inttypes.h", "rapidjson/...",
}
# Runtime files that a source includes only on some CPUs, so the trace on
# the host that builds the tarball may not reach them.
ALWAYS_STAGED: tuple[str, ...] = ()
KNOWN_UNSTAGED_SUFFIXES: tuple[str, ...] = ()

# Umbrella headers whose include guards runtime/src/pure_nuts.hpp and
# runtime/kernels/wiener_math.hpp define before including upstream headers that
# name them. The staged copy holds only the guard check so compilers skip the
# file without pulling in hundreds of unused headers, and unstaged_includes()
# does not report their skipped body.
GUARDED_OUT_HEADERS = {
    "include/stan/math/prim.hpp": "STAN_MATH_PRIM_HPP",
    "include/stan/math/prim/fun.hpp": "STAN_MATH_PRIM_FUN_HPP",
}

# r/src/stanli_capi.h is a copy of the runtime's C API header, and
# tools/check_r_capi_copy.sh keeps the two the same. The package stages the
# runtime's copy as a header that includes r/src's, so the tarball holds the
# text once.
CAPI_HEADER = "runtime/include/stanli/capi.h"
CAPI_COPY = "stanli_capi.h"

LINKING_TO = ["BH", "RcppEigen", "RcppParallel", "StanHeaders"]
# Minimum versions. RcppEigen 0.3.4.0.0 ships Eigen 3.4.0. RcppParallel 6.2.0
# is the first release that ships oneTBB on every platform (Windows included),
# which is what -DTBB_INTERFACE_NEW assumes. StanHeaders 2.32.5, the oldest
# 2.32 release on CRAN, has SUNDIALS 6.1.1, the version that the pinned Stan
# Math is written against; 2.26.28, the release before it, has SUNDIALS 5.6.1.
DEPENDENCY_VERSIONS = {
    "BH": ">= 1.87.0-1",
    "RcppEigen": ">= 0.3.4.0.0",
    "RcppParallel": ">= 6.2.0",
    "StanHeaders": ">= 2.32.5",
}

# Preprocessor flags for every source. They mirror the CMake build with
# STANLI_DEBUG_SWITCHES OFF, as release packaging builds configure it, and
# STANLI_NO_STDIO, which removes the
# runtime's references to the standard streams, abort and exit.
DEFINES = [
    "-DSTANLI_NO_STDIO",
    "-DNDEBUG",
    "-D_REENTRANT",
    "-DSTAN_THREADS",
    "-DTBB_INTERFACE_NEW",
    "-DBOOST_DISABLE_ASSERTS",
    "-DSTANLI_NO_DEBUG_SWITCHES=1",
    # r/src/bridge.c calls the runtime compiled into the package when no
    # runtime file is found, instead of only loading one with dlopen.
    "-DSTANLI_BUILTIN_RUNTIME",
    # The native JIT, on the hosts whose executable memory veclift can map
    # (ARM64 and x86-64; see runtime/include/stanli/stanli_jit.h). The
    # header decides, so the Makevars files need no branch for it. Other
    # hosts run every model on the interpreter.
    "-DSTANLI_JIT_IF_SUPPORTED",
]
# The include trace also defines what configure adds at install time when
# the compiler takes -ffp-contract=off, without which stanli_jit.h may leave
# the JIT off on the machine that stages the package, and the trace would
# then miss the JIT's headers.
TRACE_DEFINES = DEFINES + ["-DSTANLI_FP_CONTRACT_OFF"]
# Include directories inside the staged src/, in search order.
STAGED_INCLUDES = ["include", "runtime/include", "runtime/ext", "sundials",
                   "sundials/sundials_src", "sundials/arkode_src",
                   "veclift/include"]

# Minimal SUNDIALS ARKODE ERKStep subset staged because StanHeaders does not
# ship arkode/ headers or ERKStep* symbols. Headers live under sundials/arkode/
# (resolved via -Isundials before StanHeaders), private impl headers and C
# sources live under sundials/arkode_src/ and sundials/sundials_src/.
ARKODE_C_FILES = (
    "arkode.c",
    "arkode_adapt.c",
    "arkode_butcher.c",
    "arkode_butcher_erk.c",
    "arkode_erkstep.c",
    "arkode_erkstep_io.c",
    "arkode_interp.c",
    "arkode_io.c",
    "arkode_root.c",
)
ARKODE_IMPL_HEADERS = (
    "arkode_adapt_impl.h",
    "arkode_erkstep_impl.h",
    "arkode_impl.h",
    "arkode_interp_impl.h",
    "arkode_root_impl.h",
)
ARKODE_STDIO_PREAMBLE = (
    "/* STANLI CRAN: disable SUNDIALS logging macros without -include. */\n"
    "#ifndef SUNDIALS_STATIC_DEFINE\n"
    "#define SUNDIALS_STATIC_DEFINE 1\n"
    "#endif\n"
    "#include <sundials/sundials_config.h>\n"
    "#if SUNDIALS_VERSION_MAJOR != 6 || SUNDIALS_VERSION_MINOR != 1\n"
    "#error \"staged ARKODE sources expect SUNDIALS 6.1.x headers\"\n"
    "#endif\n"
    "#ifndef STAN_SUNDIALS_PRINTF\n"
    "#define STAN_SUNDIALS_PRINTF(...) ((void)0)\n"
    "#endif\n"
    "#ifndef STAN_SUNDIALS_FPRINTF\n"
    "#define STAN_SUNDIALS_FPRINTF(...) ((void)0)\n"
    "#endif\n"
    "#ifndef NO_FPRINTF_OUTPUT\n"
    "#define NO_FPRINTF_OUTPUT 1\n"
    "#endif\n"
)


def _strip_c_for_stdio_audit(text: str) -> str:
    """Strip C line continuations, comments, string/char literal bodies, and
    inactive ``#ifndef NO_FPRINTF_OUTPUT`` branches while conservatively
    checking every ``#else``/``#elif`` branch and nested preprocessor block."""
    # Join C backslash-newline continuations before lexing comments/tokens.
    text = re.sub(r"\\\r?\n", "", text)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "*":
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
        elif c == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
        elif c in ('"', "'"):
            quote = c
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if ch == quote:
                    i += 1
                    break
                if ch == "\n":
                    out.append("\n")
                i += 1
            out.append(" ")
        else:
            out.append(c)
            i += 1

    # Filter inactive `#ifndef NO_FPRINTF_OUTPUT` arms while checking `#else`.
    kept: list[str] = []
    # Stack entries: (is_no_fprintf_guard, suppressing_current_arm)
    stack: list[tuple[bool, bool]] = []
    for line in "".join(out).splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m = re.match(r"#\s*(ifndef|ifdef|if|elif|else|endif)\b(.*)", s)
            if m:
                kw, rest = m.group(1), m.group(2).strip()
                if kw == "ifndef":
                    is_guard = re.match(r"^NO_FPRINTF_OUTPUT\b", rest) is not None
                    stack.append((is_guard, is_guard))
                    continue
                if kw in ("ifdef", "if"):
                    stack.append((False, False))
                    continue
                if kw in ("else", "elif"):
                    if stack and stack[-1][0]:
                        # Conservatively audit every #elif/#else arm.
                        stack[-1] = (True, False)
                    continue
                if kw == "endif":
                    if stack:
                        stack.pop()
                    continue
        if not any(sup for _, sup in stack):
            kept.append(line)
    return "".join(kept)


FORBIDDEN_ARKODE_C_TOKENS = re.compile(
    r"\b(?:sprintf|vsprintf|stderr|stdout|printf|vprintf|fprintf|vfprintf|"
    r"puts|putchar|exit|_exit|_Exit|abort|rand|srand|random|srandom|"
    r"__sprintf_chk|__vsprintf_chk|__printf_chk|__vprintf_chk|"
    r"__fprintf_chk|__vfprintf_chk)\b"
)


def sanitize_arkode_c(name: str, text: str) -> str:
    """Neutralize CRAN-forbidden stdio calls on staged ARKODE C copies."""
    if name == "arkode.c":
        for old, new in (
            ('sprintf(err_type,"WARNING");',
             'snprintf(err_type, sizeof(err_type), "WARNING");'),
            ('sprintf(err_type,"ERROR");',
             'snprintf(err_type, sizeof(err_type), "ERROR");'),
            ('vsprintf(msg, msgfmt, ap);',
             'vsnprintf(msg, sizeof(msg), msgfmt, ap);'),
        ):
            if old not in text:
                raise PackagingError(
                    f"expected {old!r} in staged {name} (SUNDIALS changed?)")
            text = text.replace(old, new)
    elif name == "arkode_io.c":
        errfp_old = "ark_mem->errfp                   = stderr;"
        if errfp_old not in text:
            raise PackagingError(
                f"expected errfp stderr assignment in staged {name} "
                "(SUNDIALS changed?)")
        text = text.replace(errfp_old,
                            "ark_mem->errfp                   = NULL;")
        text, n_sub = re.subn(
            r'sprintf\(name,"([^"]+)"\);',
            r'snprintf(name, 27, "\1");',
            text)
        if n_sub < 30:
            raise PackagingError(
                f"expected >=30 sprintf(name,...) calls in staged {name}, "
                f"found {n_sub}")
    # Fail loudly if any unguarded forbidden C token remains in code.
    stripped = _strip_c_for_stdio_audit(text)
    bad = FORBIDDEN_ARKODE_C_TOKENS.findall(stripped)
    if bad:
        raise PackagingError(
            f"staged {name} still contains CRAN-forbidden stdio tokens: "
            f"{sorted(set(bad))}")
    return ARKODE_STDIO_PREAMBLE + text

# The JIT's code generator, a library of its own in the repository. The
# package compiles the sources that libs/veclift/CMakeLists.txt lists, and
# stages them, its private headers and its public headers under src/veclift/.
VECLIFT = "libs/veclift"
# The runtime's source lists, which CMakeLists.txt includes.
SOURCES = "cmake/StanliSources.cmake"

DESCRIPTION_PROVENANCE = "inst/js/stanc.js.src"

# Sentences of r/DESCRIPTION's Description that describe the downloaded
# runtime, and what the CRAN package, whose runtime is built in, says instead.
# Whitespace is compared after collapsing runs to one space.
DESCRIPTION_REWRITES = [
    ("Sampling starts at once on a direct IR walker; a just-in-time "
     "compiler turns the model into native machine code in the background, "
     "and chains switch to it mid-run with identical finite results.",
     "Sampling starts at once on a direct IR walker, and both it and "
     "a just-in-time compiler are compiled into the package. On ARM64 and "
     "x86-64 the compiler turns the model into native machine code in the "
     "background, and chains switch to it mid-run with identical finite "
     "results; on other CPUs the IR walker runs every model."),
    ("Prebuilt binaries and the CRAN source package compile the runtime into "
     "the package; see stanli_runtime_info().",
     "The runtime is compiled into the package with no downloads; see "
     "stanli_runtime_info()."),
]

# Constructs that need GNU make. The package does not declare GNU make, so
# its Makevars may use none of them.
GNU_MAKE_PATTERNS = [
    (re.compile(r"\$\((shell|wildcard|patsubst|subst|filter|filter-out|"
                r"foreach|if|or|and|call|eval|dir|notdir|basename|"
                r"addprefix|addsuffix|sort|word|words|strip|findstring|"
                r"abspath|realpath)\s"), "GNU make function"),
    (re.compile(r"^\s*(ifeq|ifneq|ifdef|ifndef|else|endif|include|"
                r"-include|export|override|define|endef)\b"),
     "GNU make directive"),
    (re.compile(r"^\s*[\w.]+\s*(::=|:=|\+=|\?=|!=)"), "GNU make assignment"),
    (re.compile(r"^[^#\t=]*%[^=]*:"), "pattern rule"),
]
# Flags that R CMD check rejects in PKG_*FLAGS (tools:::.check_make_vars).
BAD_FLAG = re.compile(
    r"^-(O.*|W|w|W[^l].*|ansi|pedantic|traditional|f.*|m.*|std.*|isystem|"
    r"x|pipe|cpp|g|q)$")


class PackagingError(RuntimeError):
    pass


# ---------------------------------------------------------------- inventory

def _tokens(body: str) -> list[str]:
    return [t for t in re.sub(r"#[^\n]*", "", body).split() if t]


def runtime_sources(manifest: str) -> tuple[list[str], list[str]]:
    """Returns the (C++, C) runtime sources that libstanli compiles.

    `manifest` is cmake/StanliSources.cmake: set() lists of repository
    paths and ${NAME} references to lists defined earlier. The lists that no
    other list names are the ones libstanli compiles; the package compiles
    all of them. Sources in EXCLUDED_SOURCES are left out.
    """
    body = re.sub(r"#[^\n]*", "", manifest)
    # Read one set() list at a time. Anything else between them fails at
    # once; a single regex over the whole file backtracks for a long time.
    ws = re.compile(r"\s*")
    block = re.compile(r"set\((\w+)([^()]*)\)")
    blocks = []
    pos = ws.match(body, 0).end()
    while pos < len(body):
        match = block.match(body, pos)
        if not match:
            raise PackagingError(f"{SOURCES} may hold only set() lists")
        blocks.append(match)
        pos = ws.match(body, match.end()).end()
    lists: dict[str, list[str]] = {}
    named: set[str] = set()
    for match in blocks:
        out = []
        for token in match.group(2).split():
            ref = re.fullmatch(r"\$\{(\w+)\}", token)
            if ref and ref.group(1) in lists:
                named.add(ref.group(1))
                out.extend(lists[ref.group(1)])
            elif ref or "$" in token:
                raise PackagingError(f"{SOURCES}: {match.group(1)} names "
                                     f"{token}, which is not a list above it")
            else:
                out.append(token)
        lists[match.group(1)] = out

    cxx, c, seen = [], [], set()
    for name, paths in lists.items():
        if name in named:
            continue
        for path in paths:
            if path in EXCLUDED_SOURCES or path in seen:
                continue
            seen.add(path)
            if path.endswith(".cpp"):
                cxx.append(path)
            elif path.endswith(".c"):
                c.append(path)
            else:
                raise PackagingError(f"{SOURCES}: {path} is not a source")
    return cxx, c


def veclift_sources(cmake: str) -> list[str]:
    """The sources of the veclift and optional veclift_blas libraries, from
    libs/veclift's CMakeLists.txt, as repository paths. Sources in
    EXCLUDED_SOURCES are left out."""
    out = []
    for target in ("veclift", "veclift_blas"):
        match = re.search(rf"add_library\({target}\s+STATIC\s+([^)]*)\)", cmake)
        if not match:
            raise PackagingError(f"{VECLIFT}/CMakeLists.txt has no "
                                 f"add_library({target} STATIC ...)")
        for token in _tokens(match.group(1)):
            path = f"{VECLIFT}/{token}"
            if path not in EXCLUDED_SOURCES and path not in out:
                out.append(path)
    return out


def bundled_sources(repo: pathlib.Path, compiled: list[str]) -> list[str]:
    """The .cpp files that compiled translation units #include directly or
    transitively (unity_*.cpp bundles and split .cpp fragments included by
    ordinary translation units).
    """
    repo_root = repo.resolve()
    out: list[str] = []
    owners: dict[str, str] = {}
    visited: set[str] = set()
    stack = list(reversed(compiled))
    while stack:
        path = stack.pop()
        if path in visited:
            continue
        visited.add(path)
        source = repo / path
        if not source.is_file():
            continue
        for member in re.findall(r'^#include "([^"]+\.cpp)"',
                                 source.read_text(), re.MULTILINE):
            resolved = (source.parent / member).resolve()
            rel = resolved.relative_to(repo_root).as_posix()
            if rel in owners:
                raise PackagingError(
                    f"duplicate bundled source {rel!r} included by both "
                    f"{owners[rel]!r} and {path!r}")
            owners[rel] = path
            out.append(rel)
            stack.append(rel)
    return out


def unaccounted_sources(repo: pathlib.Path, compiled: list[str]) -> list[str]:
    """Runtime and veclift .cpp and .c files that are neither compiled nor
    excluded. The veclift tests are not part of the library."""
    on_disk = sorted(
        p.relative_to(repo).as_posix()
        for pattern in ("runtime/**/*.cpp", "runtime/**/*.c",
                        f"{VECLIFT}/src/**/*.cpp", f"{VECLIFT}/src/**/*.c")
        for p in repo.glob(pattern))
    known = (set(compiled) | set(bundled_sources(repo, compiled)) |
             set(EXCLUDED_SOURCES))
    # The fixed-length vector sources include SUNDIALS' own .c file, and
    # runtime/ext holds header-only libraries.
    return [p for p in on_disk if p not in known]


# ------------------------------------------------------------ dependencies

def parse_depfile(text: str) -> list[str]:
    """The prerequisites in make-format dependency output from -MM."""
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    deps = []
    for rule in re.split(r"\n(?=\S)", text.strip()):
        _, sep, rest = rule.partition(": ")
        if not sep:
            if rule.rstrip().endswith(":"):
                continue
            raise PackagingError(f"unparseable dependency line: {rule!r}")
        token = ""
        i = 0
        while i < len(rest):
            ch = rest[i]
            # Make escapes: "\ " and "\#" for a space and "#" in a path,
            # "$$" for "$".
            if ch == "\\" and i + 1 < len(rest) and rest[i + 1] in " #":
                token += rest[i + 1]
                i += 2
                continue
            if ch == "$" and i + 1 < len(rest) and rest[i + 1] == "$":
                token += "$"
                i += 2
                continue
            if ch.isspace():
                if token:
                    deps.append(token)
                token = ""
            else:
                token += ch
            i += 1
        if token:
            deps.append(token)
    return deps


def pinned_dir(repo: pathlib.Path, pattern: str) -> pathlib.Path:
    found = sorted(repo.glob(pattern))
    if len(found) != 1:
        raise PackagingError(f"expected one {pattern}, found {len(found)}; "
                             "run deps/fetch.sh")
    return found[0]


def stage_map(repo: pathlib.Path) -> list[tuple[pathlib.Path, str]]:
    """Repository directories and where their files go under src/."""
    rapidjson = pinned_dir(repo, "deps/stan/lib/rapidjson_*")
    sundials = pinned_dir(repo, "deps/math/lib/sundials_*")
    # Resolved, because the trace resolves symbolic links (deps/ may be one).
    return [(root.resolve(), dest) for root, dest in [
        (repo / "deps/math/stan", "include/stan"),
        (repo / "deps/stan/src/stan", "include/stan"),
        (rapidjson / "rapidjson", "include/rapidjson"),
        (sundials / "src/nvector", "sundials/nvector"),
        (sundials / "include/arkode", "sundials/arkode"),
        (sundials / "src/arkode", "sundials/arkode_src"),
        (sundials / "src/sundials", "sundials/sundials_src"),
        (repo / "runtime", "runtime"),
        (repo / VECLIFT, "veclift"),
    ]]


def staged_path(path: pathlib.Path,
                mapping: list[tuple[pathlib.Path, str]]) -> str | None:
    """Where a repository file goes under src/, or None if not staged."""
    for root, dest in mapping:
        try:
            rel = path.relative_to(root)
        except ValueError:
            continue
        return f"{dest}/{rel.as_posix()}"
    return None


def repo_include_flags(repo: pathlib.Path) -> list[str]:
    """Include flags that find, in the repository, what STAGED_INCLUDES
    finds in the staged package. Eigen comes from RcppEigen."""
    return [
        "-I" + str(repo / "deps/math"),
        "-I" + str(repo / "deps/stan/src"),
        "-I" + str(pinned_dir(repo, "deps/stan/lib/rapidjson_*")),
        "-I" + str(repo / "runtime/include"),
        "-I" + str(repo / "runtime/ext"),
        "-I" + str(pinned_dir(repo, "deps/math/lib/sundials_*") / "src"),
        "-I" + str(repo / VECLIFT / "include"),
    ]


def repo_fallback_include_flags(repo: pathlib.Path) -> list[str]:
    """Include flags placed AFTER LinkingTo during staging trace so pinned
    deps/math supplies arkode/ and impl headers without shadowing StanHeaders'
    cvodes/idas/kinsol/sundials headers."""
    sundials = pinned_dir(repo, "deps/math/lib/sundials_*")
    return [
        "-I" + str(sundials / "include"),
        "-I" + str(sundials / "src/sundials"),
        "-I" + str(sundials / "src/arkode"),
    ]


class RToolchain:
    """The compilers and include directories that R CMD INSTALL uses."""

    def __init__(self) -> None:
        self.cxx = shlex.split(self._config("CXX20") + " " +
                               self._config("CXX20STD"))
        self.cc = shlex.split(self._config("CC"))
        code = ("cat(R.home('include'), sep = '\\n');"
                "for (p in c(%s)) cat(system.file('include', package = p), "
                "'\\n', sep = '')" % ", ".join(f"'{p}'" for p in LINKING_TO))
        out = subprocess.run(["Rscript", "--vanilla", "-e", code],
                             check=True, capture_output=True,
                             text=True).stdout.splitlines()
        self.r_include = pathlib.Path(out[0])
        self.linking_to = {}
        for name, path in zip(LINKING_TO, out[1:]):
            if not path.strip():
                raise PackagingError(f"R package {name} is not installed")
            self.linking_to[name] = pathlib.Path(path.strip()).resolve()
        if not self.cxx:
            raise PackagingError("R CMD config CXX20 names no compiler")

    @staticmethod
    def _config(var: str) -> str:
        return subprocess.run(["R", "CMD", "config", var], check=True,
                              capture_output=True, text=True).stdout.strip()

    def include_flags(self) -> list[str]:
        # The order R uses: PKG_CPPFLAGS first, then R's headers, then the
        # LinkingTo packages in DESCRIPTION order.
        return (["-I" + str(self.r_include)] +
                ["-I" + str(self.linking_to[p]) for p in LINKING_TO])


def is_sdk_metadata(path: pathlib.Path) -> bool:
    """True for Apple Clang 21+ implicit macOS SDK metadata files emitted by -MM.

    Apple Clang 21 records <...>/<MacOSX>.sdk/SDKSettings.json in -MM depfiles
    even though -MM excludes system headers; it is toolchain metadata, not a
    source or header dependency.
    """
    return path.name == "SDKSettings.json" and path.parent.suffix == ".sdk"


def trace(sources: list[str], cwd: pathlib.Path, include_flags: list[str],
          toolchain: RToolchain, jobs: int,
          fallback_flags: list[str] = ()) -> dict[str, list[str]]:
    """Runs -MM on each source and returns its dependencies (absolute)."""
    def one(source: str) -> tuple[str, list[str]]:
        compiler = toolchain.cc if source.endswith(".c") else toolchain.cxx
        cmd = compiler + include_flags + toolchain.include_flags() + \
            list(fallback_flags) + TRACE_DEFINES + ["-MM", source]
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                              env=dict(os.environ, LC_ALL="C"))
        if proc.returncode != 0 or re.search(
                r"(?:fatal error:|No such file or directory|file not found)",
                proc.stderr):
            raise PackagingError(f"-MM failed for {source}:\n{proc.stderr}")
        deps = []
        for d in parse_depfile(proc.stdout):
            resolved = (cwd / d).resolve()
            if not is_sdk_metadata(resolved):
                deps.append(str(resolved))
        return source, deps

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        return dict(pool.map(one, sources))


def classify(dep: str, package_roots: dict[str, pathlib.Path],
             r_include: pathlib.Path) -> str | None:
    """The R package (or 'R') that provides dep, else None."""
    path = pathlib.Path(dep)
    for name, root in package_roots.items():
        if path.is_relative_to(root):
            return name
    if path.is_relative_to(r_include.resolve()):
        return "R"
    return None


# --------------------------------------------------------------- packaging

def read_dcf(text: str) -> list[list[str]]:
    """DESCRIPTION as [field, value] pairs, keeping continuation lines."""
    fields: list[list[str]] = []
    for line in text.splitlines():
        if line[:1].isspace() and fields:
            fields[-1][1] += "\n" + line
        elif line.strip():
            name, _, value = line.partition(":")
            fields.append([name, value.strip()])
    return fields


def write_dcf(fields: list[list[str]]) -> str:
    return "".join(f"{name}: {value}\n" for name, value in fields)


def _set_field(fields: list[list[str]], name: str, value: str) -> None:
    for field in fields:
        if field[0] == name:
            field[1] = value
            return
    fields.append([name, value])


def _get_field(fields: list[list[str]], name: str) -> str | None:
    for field_name, value in fields:
        if field_name == name:
            return value
    return None


COPYRIGHT_HOLDERS = [
    ('"Stan Development Team"', "Stan Math and Stan headers, stanc3"),
    ('"THL A29 Limited, a Tencent company"', "RapidJSON headers"),
    ('"Milo Yip"', "RapidJSON headers"),
    ('"Walnutpie Developers"', "walnutpie headers"),
    ('"Lawrence Livermore National Security"', "SUNDIALS N_Vector and ARKODE sources"),
    ('"Southern Methodist University"', "SUNDIALS N_Vector and ARKODE sources"),
    ('"Sun Microsystems, Inc."', "FDLIBM-derived special-function coefficients"),
]


COPYRIGHT_FIELD = ("See the file inst/COPYRIGHTS for the copyright holders "
                   "and licenses of the bundled Stan Math, Stan, "
                   "RapidJSON, SUNDIALS, walnutpie and FDLIBM-derived code.")


def apply_description_rewrites(text: str, source: str) -> str:
    for old, new in DESCRIPTION_REWRITES:
        if old not in text:
            raise PackagingError(f"{source} no longer says "
                                 f"{old!r}; update DESCRIPTION_REWRITES")
        text = text.replace(old, new)
    return text


def cran_description(text: str) -> str:
    """The staged DESCRIPTION: r/DESCRIPTION plus what compiling the runtime
    from source needs."""
    fields = read_dcf(text)
    description = _get_field(fields, "Description") or ""
    if DESCRIPTION_PROVENANCE not in description:
        raise PackagingError("r/DESCRIPTION's Description must say how "
                             f"inst/js/stanc.js is built ({DESCRIPTION_PROVENANCE})")

    text = apply_description_rewrites(" ".join(description.split()),
                                      "r/DESCRIPTION's Description")
    _set_field(fields, "Description", "\n".join(textwrap.wrap(
        text, width=80, initial_indent=" " * len("Description: "),
        subsequent_indent="    ")).lstrip())

    authors = _get_field(fields, "Authors@R")
    if authors is None:
        raise PackagingError("r/DESCRIPTION has no Authors@R")
    people = [authors.strip()]
    for holder, what in COPYRIGHT_HOLDERS:
        people.append(f'person({holder}, role = "cph",\n'
                      f'                    comment = "{what}")')
    _set_field(fields, "Authors@R",
               "c(" + ",\n             ".join(people) + ")")
    # As RcppEigen does: the package's License covers its own code, and
    # inst/COPYRIGHTS gives the holders and terms of the bundled code.
    _set_field(fields, "Copyright", COPYRIGHT_FIELD)

    imports = [s.strip() for s in
               (_get_field(fields, "Imports") or "").replace("\n", " ")
               .split(",") if s.strip()]
    # Both are imported so that their libraries are loaded before stanli's:
    # RcppParallel's TBB everywhere, and on Windows StanHeaders.dll, which
    # holds SUNDIALS there (see tools/cran/ldflags.R).
    for package in ("RcppParallel", "StanHeaders"):
        if not any(re.match(package + r"\b", s) for s in imports):
            imports.append(f"{package} ({DEPENDENCY_VERSIONS[package]})")
    _set_field(fields, "Imports", ",\n    ".join(imports))
    suggests = _get_field(fields, "Suggests")
    if suggests is not None:
        kept = [s.strip() for s in suggests.replace("\n", " ").split(",")
                if s.strip() and not any(
                    re.match(pkg + r"\b", s.strip())
                    for pkg in ("RcppParallel", "StanHeaders"))]
        _set_field(fields, "Suggests", ",\n    ".join(kept))
    _set_field(fields, "LinkingTo", ",\n    ".join(
        f"{p} ({DEPENDENCY_VERSIONS[p]})" for p in LINKING_TO))

    requirements = _get_field(fields, "SystemRequirements")
    _set_field(fields, "SystemRequirements",
               "C++20" if not requirements else requirements + ", C++20")
    return write_dcf(fields)


def cran_package_rd(text: str) -> str:
    """The staged man/stanli-package.Rd with DESCRIPTION_REWRITES applied."""
    marker = "\\description{"
    start = text.find(marker)
    if start < 0:
        raise PackagingError("r/man/stanli-package.Rd has no \\description{}")
    body_start = start + len(marker)
    depth = 1
    pos = body_start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "\\":
            pos += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        raise PackagingError(
            "r/man/stanli-package.Rd has an unclosed \\description{}")
    body_end = pos - 1
    body = " ".join(text[body_start:body_end].split())
    rewritten = apply_description_rewrites(
        body, "r/man/stanli-package.Rd's \\description{}")
    return text[:body_start] + "\n" + rewritten + "\n" + text[body_end:]


def git_files(repo: pathlib.Path, path: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--cached", "--others",
         "--exclude-standard", "-z", path],
        check=True, capture_output=True).stdout.decode()
    return [p for p in out.split("\0") if p and (repo / p).is_file()]


def fill(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace(f"@{key}@", value)
    return template


def capi_forwarder() -> str:
    """The staged runtime/include/stanli/capi.h: it includes src/'s copy."""
    up = "../" * CAPI_HEADER.count("/")
    return (f"/* The runtime's C API. The package holds it once, in "
            f"src/{CAPI_COPY}. */\n#include \"{up}{CAPI_COPY}\"\n")


def guarded_out_stub(dest: str, guard: str) -> str:
    """The staged stub for a guarded-out upstream umbrella header."""
    return (
        f"/* Guarded out by stanli's runtime headers. */\n"
        f"#ifndef {guard}\n"
        f"#error \"{dest} is not staged in full in stanli\"\n"
        f"#endif\n"
    )


def objects_value(cxx: list[str], c: list[str]) -> str:
    """The OBJECTS of the Makevars files; cxx and c are paths under src/."""
    objects = ["bridge.o", "init.o"] + [
        re.sub(r"\.(cpp|c)$", ".o", s) for s in cxx + c]
    return " \\\n  ".join(objects)


def stage(repo: pathlib.Path, pkg: pathlib.Path, toolchain: RToolchain,
          jobs: int) -> dict:
    cxx, c = runtime_sources((repo / SOURCES).read_text())
    veclift = veclift_sources((repo / VECLIFT / "CMakeLists.txt").read_text())
    missing = [s for s in cxx + c + veclift if not (repo / s).is_file()]
    if missing:
        raise PackagingError(f"missing sources: {missing}")

    mapping = stage_map(repo)
    cxx += veclift
    deps = trace(cxx + c, repo, repo_include_flags(repo), toolchain, jobs, repo_fallback_include_flags(repo))
    staged: dict[str, pathlib.Path] = {}
    for source, paths in deps.items():
        for dep in [str((repo / source).resolve())] + paths:
            if classify(dep, toolchain.linking_to, toolchain.r_include):
                continue
            dest = staged_path(pathlib.Path(dep), mapping)
            if dest is None:
                raise PackagingError(
                    f"{source} includes {dep}, which is neither in a staged "
                    "directory nor in an R package it links to")
            staged[dest] = pathlib.Path(dep)
    # All of veclift's headers, whichever the trace on this host reached.
    for pattern in ("src/*.hpp", "include/veclift/*.hpp"):
        for path in sorted((repo / VECLIFT).glob(pattern)):
            if f"{VECLIFT}/{path.relative_to(repo / VECLIFT).as_posix()}" \
                    in EXCLUDED_HEADERS:
                continue
            staged[staged_path(path.resolve(), mapping)] = path.resolve()
    for rel in ALWAYS_STAGED:
        path = (repo / rel).resolve()
        if not path.is_file():
            raise PackagingError(f"missing file to stage: {rel}")
        staged[staged_path(path, mapping)] = path

    sundials_dir = pinned_dir(repo, "deps/math/lib/sundials_*").resolve()
    for hdr_name in ("arkode.h", "arkode_butcher.h", "arkode_butcher_erk.h",
                     "arkode_erkstep.h"):
        hdr = sundials_dir / "include/arkode" / hdr_name
        if not hdr.is_file():
            raise PackagingError(f"missing ARKODE header: {hdr}")
        staged[f"sundials/arkode/{hdr_name}"] = hdr
    for hdr_name in ARKODE_IMPL_HEADERS:
        hdr = sundials_dir / "src/arkode" / hdr_name
        if not hdr.is_file():
            raise PackagingError(f"missing ARKODE impl header: {hdr}")
        staged[f"sundials/arkode_src/{hdr_name}"] = hdr
    ctx_hdr = sundials_dir / "src/sundials/sundials_context_impl.h"
    if not ctx_hdr.is_file():
        raise PackagingError(f"missing SUNDIALS header: {ctx_hdr}")
    staged["sundials/sundials_src/sundials_context_impl.h"] = ctx_hdr
    arkode_c_staged = []
    for c_name in ARKODE_C_FILES:
        c_src = sundials_dir / "src/arkode" / c_name
        if not c_src.is_file():
            raise PackagingError(f"missing ARKODE source: {c_src}")
        dest = f"sundials/arkode_src/{c_name}"
        staged[dest] = c_src
        arkode_c_staged.append(dest)

    # The R package as tracked in git.
    configure = None
    for rel in git_files(repo, "r"):
        sub = rel[len("r/"):]
        if sub == "configure":
            configure = sub
            continue
        dest = pkg / sub
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, dest)
    if configure is None:
        raise PackagingError("r/configure is missing")

    if (pkg / "src" / CAPI_COPY).read_bytes() != \
            (repo / CAPI_HEADER).read_bytes():
        raise PackagingError(f"r/src/{CAPI_COPY} differs from {CAPI_HEADER}; "
                             "run tools/check_r_capi_copy.sh")
    for dest, src in sorted(staged.items()):
        out = pkg / "src" / dest
        out.parent.mkdir(parents=True, exist_ok=True)
        if dest == CAPI_HEADER:
            out.write_text(capi_forwarder())
            continue
        if dest in GUARDED_OUT_HEADERS:
            out.write_text(guarded_out_stub(dest, GUARDED_OUT_HEADERS[dest]))
            continue
        shutil.copy2(src, out)
        text = out.read_text(errors="surrogateescape")
        changed = False
        if dest.startswith("sundials/arkode_src/") and dest.endswith(".c"):
            text = sanitize_arkode_c(pathlib.Path(dest).name, text)
            changed = True
        if SUPPRESSING_PRAGMA.search(text):
            text = SUPPRESSING_PRAGMA.sub(r"// \1", text)
            changed = True
        if changed:
            out.write_text(text, errors="surrogateescape")

    values = {
        "STANLI_CPPFLAGS": " ".join(f"-I{d}" for d in STAGED_INCLUDES) +
        " \\\n  " + " ".join(DEFINES),
        "STANLI_OBJECTS": objects_value(
            [staged_path((repo / s).resolve(), mapping) for s in cxx],
            [staged_path((repo / s).resolve(), mapping) for s in c] +
            arkode_c_staged),
    }
    (pkg / "src/Makevars.in").write_text(
        fill((CRAN_TEMPLATES / "Makevars.in").read_text(), values))
    (pkg / "src/Makevars.win").write_text(
        fill((CRAN_TEMPLATES / "Makevars.win.in").read_text(), values))
    for script in ("configure", "cleanup"):
        shutil.copy2(CRAN_TEMPLATES / script, pkg / script)
        os.chmod(pkg / script, 0o755)
    (pkg / "tools").mkdir(exist_ok=True)
    shutil.copy2(CRAN_TEMPLATES / "ldflags.R", pkg / "tools/ldflags.R")

    (pkg / "DESCRIPTION").write_text(
        cran_description((repo / "r/DESCRIPTION").read_text()))
    package_rd = pkg / "man/stanli-package.Rd"
    package_rd.write_text(
        cran_package_rd((repo / "r/man/stanli-package.Rd").read_text()))
    namespace = (pkg / "NAMESPACE").read_text()
    namespace += NAMESPACE_IMPORTS
    (pkg / "NAMESPACE").write_text(namespace)
    with open(pkg / ".Rbuildignore", "a") as f:
        f.write("^src/Makevars$\n^config\\.(log|status)$\n")

    licenses = pkg / "inst/licenses"
    licenses.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo / "deps/math/LICENSE.md",
                 licenses / "stan-math-LICENSE.md")
    shutil.copy2(repo / "deps/stan/LICENSE.md", licenses / "stan-LICENSE.md")
    shutil.copy2(pinned_dir(repo, "deps/math/lib/sundials_*") / "LICENSE",
                 licenses / "sundials-LICENSE")
    shutil.copy2(CRAN_TEMPLATES / "fdlibm-LICENSE.txt",
                 licenses / "fdlibm-LICENSE.txt")
    shutil.copy2(CRAN_TEMPLATES / "COPYRIGHTS", pkg / "inst/COPYRIGHTS")
    walnutpie = repo / "runtime/ext/walnutpie/LICENSE"
    (pkg / "src/runtime/ext/walnutpie").mkdir(parents=True, exist_ok=True)
    shutil.copy2(walnutpie, pkg / "src/runtime/ext/walnutpie/LICENSE")

    return {
        "cxx_sources": len(cxx),
        "c_sources": len(c),
        "staged_files": len(staged),
        "stan_math_headers": sum(1 for d in staged
                                 if d.startswith("include/stan/math/")),
        "stan_headers": sum(1 for d in staged
                            if d.startswith("include/stan/")
                            and not d.startswith("include/stan/math/")),
        "rapidjson_headers": sum(1 for d in staged
                                 if d.startswith("include/rapidjson/")),
        "runtime_files": sum(1 for d in staged if d.startswith("runtime/")),
        "veclift_files": sum(1 for d in staged
                              if d.startswith("veclift/")),
        "unaccounted": unaccounted_sources(repo, cxx + c),
    }


# ------------------------------------------------------------------ checks

def lint_makevars(text: str) -> list[str]:
    """GNU make constructs and R-rejected flags in a Makevars file."""
    problems = []
    logical = text.replace("\\\n", " ").splitlines()
    for line in logical:
        stripped = line.split("#", 1)[0]
        if not stripped.strip():
            continue
        for pattern, what in GNU_MAKE_PATTERNS:
            if pattern.search(stripped):
                problems.append(f"{what}: {line.strip()}")
        match = re.match(r"\s*PKG_\w*FLAGS\s*=(.*)", stripped)
        if match:
            # Backticks run at build time; R's check does not see inside
            # them and neither does this one.
            visible = re.sub(r"`[^`]*`", " ", match.group(1))
            for flag in visible.split():
                if BAD_FLAG.match(flag):
                    problems.append(f"flag R CMD check rejects: {flag}")
    return problems


INCLUDE_LINE = re.compile(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', re.M)


def unstaged_includes(src: pathlib.Path) -> dict[str, list[str]]:
    """Includes in the staged files that resolve to neither a staged file nor
    anything else the package can see, keyed by the header named.

    Headers from the system and the LinkingTo packages (including Eigen from
    RcppEigen) are also absent from src/, so this only reports names under the
    trees that the package stages, and quoted includes.
    """
    roots = [src / d for d in STAGED_INCLUDES]
    found: dict[str, list[str]] = {}
    for path in sorted(src.rglob("*")):
        if path.suffix not in (".hpp", ".h", ".cpp", ".c", ".inc"):
            continue
        for kind, name in INCLUDE_LINE.findall(
                path.read_text(errors="replace")):
            if kind == "<" and not name.startswith(
                    ("stan/", "stanli/", "rapidjson/", "veclift/", "arkode/")):
                continue
            candidates = [r / name for r in roots]
            if kind == '"':
                candidates.append(path.parent / name)
            if not any(c.is_file() for c in candidates):
                found.setdefault(name, []).append(
                    path.relative_to(src).as_posix())
    return found


def check_tarball(tarball: pathlib.Path, repo: pathlib.Path | None,
                  toolchain: RToolchain, jobs: int) -> dict:
    problems: list[str] = []
    size = tarball.stat().st_size
    if size > SIZE_LIMIT:
        problems.append(f"tarball is {size} bytes, over {SIZE_LIMIT}")

    with tarfile.open(tarball) as tar:
        names = tar.getnames()
        long_paths = [n for n in names if len(n) > PATH_LIMIT]
        problems += [f"path over {PATH_LIMIT} characters: {n}"
                     for n in long_paths]
        work = pathlib.Path(tempfile.mkdtemp(prefix="stanli-cran-check-"))
        try:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(work, filter="data")
            else:
                tar.extractall(work)
            for rel_doc in ("DESCRIPTION", "man/stanli-package.Rd"):
                doc_text = " ".join((work / "stanli" / rel_doc).read_text().split())
                for stale in ("downloaded on first use", "minutes a C++"):
                    if stale in doc_text:
                        problems.append(f"{rel_doc} still contains {stale!r}")
            src = work / "stanli" / "src"
            for name in ("Makevars.in", "Makevars.win"):
                problems += [f"src/{name}: {p}" for p in
                             lint_makevars((src / name).read_text())]
            objects = re.search(r"^OBJECTS\s*=(.*?)(?:\n\s*\n|\Z)",
                                (src / "Makevars.in").read_text(),
                                re.M | re.S).group(1)
            sources = []
            for obj in objects.replace("\\\n", " ").split():
                stem = obj[:-2]
                for ext in (".cpp", ".c"):
                    if (src / (stem + ext)).is_file():
                        sources.append(stem + ext)
                        break
                else:
                    problems.append(f"no source for object {obj}")
            for path in sorted(src.rglob("*")):
                if path.is_file() and SUPPRESSING_PRAGMA.search(
                        path.read_text(errors="replace")):
                    problems.append(f"{path.relative_to(src).as_posix()} "
                                    "has a pragma that suppresses "
                                    "diagnostics")
            for name, users in unstaged_includes(src).items():
                if name not in KNOWN_UNSTAGED_INCLUDES and \
                        not name.endswith(KNOWN_UNSTAGED_SUFFIXES):
                    problems.append(f"{users[0]} includes {name}, which is "
                                    "not staged (a platform-specific "
                                    "include that the trace cannot see?)")
            include_flags = [f"-I{d}" for d in STAGED_INCLUDES]
            try:
                deps = trace(sources, src, include_flags, toolchain, jobs)
            except PackagingError as e:
                problems.append(str(e))
                deps = {}
            used: set[str] = set()
            src_resolved = src.resolve()
            for source, paths in deps.items():
                for dep in paths:
                    path = pathlib.Path(dep)
                    if path.is_relative_to(src_resolved):
                        used.add(path.relative_to(src_resolved).as_posix())
                        continue
                    owner = classify(dep, toolchain.linking_to,
                                     toolchain.r_include)
                    if owner is None:
                        problems.append(f"{source} includes {dep}, outside "
                                        "the package and its LinkingTo")
                    elif owner == "StanHeaders" and path.relative_to(
                            toolchain.linking_to["StanHeaders"]).parts[0] \
                            in ("stan", "src"):
                        problems.append(f"{source} includes StanHeaders' "
                                        f"copy of {dep}")
                    if repo and any(path.is_relative_to(root) for root in
                                    (repo.resolve(),
                                     (repo / "deps").resolve())):
                        problems.append(f"{source} includes {dep} from the "
                                        "repository")
            counts = {
                "tarball_bytes": size,
                "tarball_files": sum(1 for m in tar.getmembers()
                                     if m.isfile()),
                "longest_path": max(len(n) for n in names),
                "traced_sources": len(deps),
                "headers_used": len(used),
                "stan_math_headers_used": sum(
                    1 for u in used if u.startswith("include/stan/math/")),
            }
            r_check = subprocess.run(
                ["Rscript", "--vanilla", "-e",
                 "b <- tools:::.check_make_vars(commandArgs(TRUE)); "
                 "if (length(b$pflags) || length(b$uflags) || "
                 "length(b$p2flags)) { print(b); quit(status = 1) }",
                 str(src)], capture_output=True, text=True)
            if r_check.returncode != 0:
                problems.append("tools:::.check_make_vars: " +
                                r_check.stdout + r_check.stderr)
        finally:
            shutil.rmtree(work)
    counts["problems"] = problems
    return counts


# -------------------------------------------------------------------- main

def build(out: pathlib.Path, jobs: int) -> tuple[pathlib.Path, dict]:
    toolchain = RToolchain()
    marker = out / ".stanli-cran-stage"
    if out.exists() and any(out.iterdir()) and not marker.exists():
        raise PackagingError(f"{out} exists and was not made by this script")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    marker.touch()
    pkg = out / "stanli"
    stats = stage(REPO, pkg, toolchain, jobs)
    if stats["unaccounted"]:
        raise PackagingError(
            "sources neither compiled nor excluded: " +
            ", ".join(stats["unaccounted"]) +
            f"; add them to {SOURCES} or to EXCLUDED_SOURCES")
    subprocess.run(["R", "CMD", "build", "--no-build-vignettes", "stanli"],
                   cwd=out, check=True)
    tarballs = sorted(out.glob("stanli_*.tar.gz"))
    if len(tarballs) != 1:
        raise PackagingError(f"R CMD build made {len(tarballs)} tarballs")
    return tarballs[0], stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=pathlib.Path,
                        default=pathlib.Path(tempfile.gettempdir()) /
                        "stanli-cran",
                        help="staging directory (replaced on each run)")
    parser.add_argument("--check", action="store_true",
                        help="verify the tarball as well as building it")
    parser.add_argument("--check-tarball", type=pathlib.Path,
                        help="only verify this tarball (built elsewhere)")
    parser.add_argument("--jobs", type=int,
                        default=min(8, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    try:
        if args.check_tarball:
            tarball, repo = args.check_tarball.resolve(), None
        else:
            tarball, stats = build(args.out.resolve(), args.jobs)
            repo = REPO
            print(f"built {tarball}")
            for key, value in stats.items():
                if key != "unaccounted":
                    print(f"  {key}: {value}")
        if args.check or args.check_tarball:
            result = check_tarball(tarball, repo, RToolchain(), args.jobs)
            for key, value in result.items():
                if key != "problems":
                    print(f"  {key}: {value}")
            if result["problems"]:
                for problem in result["problems"]:
                    print(f"check: {problem}", file=sys.stderr)
                return 1
            print("check: passed")
    except (PackagingError, subprocess.CalledProcessError) as e:
        print(f"build_cran_tarball: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
