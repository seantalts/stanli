"""Stan compilation (embedded), MIR resolution, and BridgeStan."""
import ctypes
import os
import pathlib

from ._output import _data_to_json, _native_output
from ._runtime import (
    _lib,
    _warn_caller,
    runtime_path,
)


def _warn_compiler_messages(kinds_and_texts):
    for _kind, text in kinds_and_texts:
        _warn_caller(text)


def _read_utf8_file(path) -> str:
    """Read source bytes as UTF-8 without universal-newline rewriting."""
    return pathlib.Path(path).read_bytes().decode("utf-8")


def _include_paths(include_paths, stan_file=None):
    """Snapshot an ordered search path without changing the process directory."""
    if include_paths is None:
        include_paths = []
    elif isinstance(include_paths, (str, os.PathLike)):
        include_paths = [include_paths]
    paths = []
    for path in include_paths:
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError("include_paths must contain directory paths")
        raw = os.fspath(path)
        if not isinstance(raw, str) or not raw or "\0" in raw:
            raise ValueError("include_paths must contain nonempty paths without NUL")
        directory = pathlib.Path(raw).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError(f"include_paths directory does not exist: {directory}")
        paths.append(str(directory))
    paths.append(str(pathlib.Path(stan_file).resolve().parent
                     if stan_file is not None else pathlib.Path.cwd()))
    return list(dict.fromkeys(paths))


def _read_stan_source(stan_file, stan_code, include_paths):
    if stan_code is None:
        if stan_file is None:
            raise ValueError("provide stan_file, stan_code, or mir")
        stan_code = _read_utf8_file(stan_file)
    else:
        stan_file = None
    paths = (_include_paths(include_paths, stan_file)
             if include_paths is not None or "#include" in stan_code else [])
    return stan_code, paths


def _embedded_mir(stan_code, include_paths, filename, model_only):
    """(mir, messages) from the compiler linked into the runtime."""
    paths = (ctypes.c_char_p * len(include_paths))(
        *(path.encode("utf-8") for path in include_paths))
    comp = None
    try:
        # Free the compilation even if delivering its printed output raises.
        with _native_output():
            comp = _lib.stanli_compile_stan(
                stan_code.encode(),
                None if filename is None else filename.encode(),
                paths, len(paths), int(bool(model_only)))
        if not comp:
            raise MemoryError("stanli could not allocate a compilation")
        mir = _lib.stanli_compilation_mir(comp)
        if mir is None:
            raise RuntimeError(_lib.stanli_compilation_error(comp).decode())
        return mir.decode(), [
            (_lib.stanli_compilation_message_kind(comp, i),
             _lib.stanli_compilation_message(comp, i).decode())
            for i in range(_lib.stanli_compilation_n_messages(comp))]
    finally:
        if comp:
            _lib.stanli_compilation_free(comp)


def _compile_stan(stan_code, include_paths, filename=None, model_only=False,
                  emit_warnings=True):
    """Stan source to MIR, raising on a compile error before any warning.

    With ``emit_warnings=False`` it returns ``(mir, messages)`` instead, so
    that a caller can warn only once its own later steps have succeeded.
    """
    include_paths = include_paths if "#include" in stan_code else []
    if not _lib.stanli_has_embedded_stanc():
        raise RuntimeError(
            "this stanli runtime was built without the embedded Stan compiler; "
            "pass precompiled mir=... or rebuild with -DSTANLI_EMBED_STANC=ON")
    mir, messages = _embedded_mir(stan_code, include_paths, filename,
                                  model_only)
    if not emit_warnings:
        return mir, messages
    _warn_compiler_messages(messages)
    return mir


def stan_to_mir(stan_code: str, include_paths=None) -> str:
    """Stan source to optimized-MIR text, without building a model.

    The first half of compiling a model, on its own. Useful when the MIR
    is what you want to keep -- to cache it, ship it, or hand it to
    ``Model(mir=...)`` in another process. The result is stanli's versioned
    portable format.

    ``include_paths`` is a directory or an iterable of directories searched
    in order for ``#include`` files, followed by the current directory.
    Nested includes use the same search path.
    """
    stan_code, paths = _read_stan_source(None, stan_code, include_paths)
    return _compile_stan(stan_code, paths)


def _source_label(stan_file, stan_code):
    return None if stan_code is not None or stan_file is None else os.fspath(stan_file)


def _resolve_program(stan_file, stan_code, mir, name, include_paths=None,
                     model_only=False):
    """(mir, name) from whichever form the caller has, compiling if needed."""
    if mir is None:
        label = _source_label(stan_file, stan_code)
        stan_code, paths = _read_stan_source(stan_file, stan_code, include_paths)
        mir = _compile_stan(stan_code, paths, filename=label,
                            model_only=model_only)
    if name is None:
        name = pathlib.Path(stan_file).stem if stan_file else "stanli_model"
    return mir, name


def _call_bridgestan_data(handle, data_json, mir, name):
    for label, text in (("data", data_json), ("mir", mir), ("name", name)):
        if "\x00" in text:
            raise ValueError(f"{label} must not contain NUL bytes")
    data_b = data_json.encode("utf-8")
    mir_b = mir.encode("utf-8")
    name_b = name.encode("utf-8")
    err = ctypes.create_string_buffer(8192)
    p = _lib.stanli_model_bridgestan_data(
        handle, data_b, mir_b, name_b, err, len(err))
    if not p:
        raise ValueError(err.value.decode("utf-8", "replace")
                         or "bridgestan_data failed")
    try:
        return ctypes.cast(p, ctypes.c_char_p).value.decode("utf-8")
    finally:
        _lib.stanli_string_free(p)


def bridgestan_data(stan_file=None, stan_code=None, mir=None, data=None,
                    name=None, include_paths=None) -> str:
    """The data argument that makes the runtime serve this program to BridgeStan.

    The model travels inside the data argument: the manifest rides under
    the reserved key ``"__stanli"`` (never a data variable; Stan
    identifiers begin with a letter), and ``bs_model_construct`` reads it
    out before binding the rest as the model's data. Every model shares
    the one runtime library already inside this package, so nothing is
    copied and nothing touches disk. Path-form ``data`` is read and
    inlined to make room for the splice.

    Any BridgeStan client can sample the program by loading
    ``runtime_path()`` as the model library and passing the returned JSON
    text as the data. ``include_paths`` has the same search order as
    ``Model``.
    """
    mir, name = _resolve_program(stan_file, stan_code, mir, name, include_paths,
                                 model_only=True)
    return _call_bridgestan_data(None, _data_to_json(data), mir, name)


def bridgestan_model(stan_file=None, stan_code=None, mir=None, data=None,
                     name=None, include_paths=None, **kw):
    """A ``bridgestan.StanModel`` for this program, with nothing written.

    The payload is ``bridgestan_data(...)`` and the library is
    ``runtime_path()``.

    ``bridgestan`` is imported lazily and is not a stanli dependency.
    Extra keyword arguments pass through to ``bridgestan.StanModel``.
    ``include_paths`` has the same search order as ``Model``.
    """
    import bridgestan

    text = bridgestan_data(stan_file, stan_code, mir, data, name,
                           include_paths)
    # bridgestan warns that the library is "already loaded" -- it is, by
    # stanli's own import, and sharing it is this function's design, so
    # the warning is off unless the caller asks for it.
    kw.setdefault("warn", False)
    return bridgestan.StanModel(runtime_path(), text, **kw)
