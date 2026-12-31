"""The embedded-manifest transport, exercised the way a sampler uses it.

This test dlopens the ONE runtime library directly and hands each model
in through the data argument under "__stanli". Two different models
through the same library handle is the property that matters: model
identity lives in the construct call, not the file dlopen opened.

Run against an installed wheel (CI does) or a local build:

    PYTHONPATH=python python3 tests/test_bridgestan_embed.py
"""
import ctypes
import json
import os
import pathlib
import sys
import tempfile

import stanli

NORMAL = "parameters { real x; } model { x ~ normal(0, 1); }"
DATED = """
data { int<lower=0> N; vector[N] y; }
parameters { real theta; }
model { theta ~ normal(0, 1); y ~ normal(theta, 1); }
"""

NONFINITE = """
data { real a; real b; real c; }
transformed data {
  if (!is_nan(a) || b != positive_infinity() || c != negative_infinity())
    reject("the non-finite data did not arrive: ", a, " ", b, " ", c);
}
parameters { real x; }
model { x ~ normal(0, 1); }
"""

failures = []


def check(what, ok):
    if not ok:
        failures.append(what)
        print(f"FAIL {what}")


def bind(lib):
    lib.bs_model_construct.restype = ctypes.c_void_p
    lib.bs_model_construct.argtypes = [ctypes.c_char_p, ctypes.c_uint,
                                       ctypes.POINTER(ctypes.c_char_p)]
    lib.bs_model_destruct.argtypes = [ctypes.c_void_p]
    lib.bs_name.restype = ctypes.c_char_p
    lib.bs_name.argtypes = [ctypes.c_void_p]
    lib.bs_param_unc_num.restype = ctypes.c_int
    lib.bs_param_unc_num.argtypes = [ctypes.c_void_p]
    lib.bs_log_density.restype = ctypes.c_int
    lib.bs_log_density.argtypes = [ctypes.c_void_p, ctypes.c_bool,
                                   ctypes.c_bool,
                                   ctypes.POINTER(ctypes.c_double),
                                   ctypes.POINTER(ctypes.c_double),
                                   ctypes.POINTER(ctypes.c_char_p)]
    lib.bs_free_error_msg.argtypes = [ctypes.c_char_p]
    return lib


def embed(stan_code, name, data=None):
    payload = dict(data or {})
    payload["__stanli"] = {"build_id": stanli.build_id(),
                          "mir": stanli.stan_to_mir(stan_code),
                          "name": name}
    return json.dumps(payload)


def construct(lib, data):
    err = ctypes.c_char_p()
    m = lib.bs_model_construct(data.encode(), 1234, ctypes.byref(err))
    return m, (err.value.decode() if err.value else None)


def log_density(lib, m, q):
    arr = (ctypes.c_double * len(q))(*q)
    val = ctypes.c_double()
    err = ctypes.c_char_p()
    rc = lib.bs_log_density(m, True, True, arr, ctypes.byref(val),
                            ctypes.byref(err))
    if rc != 0:
        raise RuntimeError(err.value.decode() if err.value else "(no message)")
    return val.value


def test_two_models_through_one_library():
    lib = bind(ctypes.CDLL(str(stanli.runtime_path())))
    ma, err = construct(lib, embed(NORMAL, "n"))
    check(f"the data-free model constructs ({err})", ma)
    mb, err = construct(lib, embed(DATED, "d", {"N": 3, "y": [0.1, 0.2, 0.3]}))
    check(f"the model with data constructs ({err})", mb)
    if not (ma and mb):
        return
    check("each model keeps its own name",
          lib.bs_name(ma) == b"n" and lib.bs_name(mb) == b"d")
    check("each model keeps its own parameters",
          lib.bs_param_unc_num(ma) == 1 and lib.bs_param_unc_num(mb) == 1)
    # Two evaluations at the same point must give each model's OWN density.
    la, lb = log_density(lib, ma, [0.5]), log_density(lib, mb, [0.5])
    check("the two models disagree at a shared point", la != lb)
    # And the values themselves, against stanli's front door.
    want_a = stanli.Model(stan_code=NORMAL).log_prob_grad([0.5])[0]
    want_b = stanli.Model(stan_code=DATED,
                          data={"N": 3, "y": [0.1, 0.2, 0.3]
                                }).log_prob_grad([0.5])[0]
    check("data-free density matches stanli.Model", la == want_a)
    check("with-data density matches stanli.Model", lb == want_b)
    lib.bs_model_destruct(ma)
    lib.bs_model_destruct(mb)


def test_wrong_build_is_loud():
    lib = bind(ctypes.CDLL(str(stanli.runtime_path())))
    payload = json.loads(embed(NORMAL, "n"))
    payload["__stanli"]["build_id"] = "abi1-deadbeef-Linux-x86_64"
    m, err = construct(lib, json.dumps(payload))
    check("a stale embedded manifest is refused", not m)
    check("the refusal names the build mismatch",
          err is not None and "abi1-deadbeef" in err)
    if m:
        lib.bs_model_destruct(m)


def test_bridgestan_model_sugar():
    try:
        import bridgestan  # noqa: F401
    except ImportError:
        if os.environ.get("STANLI_REQUIRE_BRIDGESTAN") == "1":
            raise AssertionError(
                "STANLI_REQUIRE_BRIDGESTAN=1 but bridgestan is not installed")
        print("skip: bridgestan not installed, sugar not exercised")
        return
    model = stanli.bridgestan_model(stan_code=DATED, name="d",
                                    data={"N": 3, "y": [0.1, 0.2, 0.3]})
    check("bridgestan_model names the model", model.name() == "d")
    want = stanli.Model(stan_code=DATED,
                        data={"N": 3, "y": [0.1, 0.2, 0.3]
                              }).log_prob_grad([0.5])[0]
    import numpy as np
    check("bridgestan_model density matches stanli.Model",
          model.log_density(np.array([0.5]), propto=True,
                            jacobian=True) == want)
    with tempfile.TemporaryDirectory(prefix="stanli includes π ") as tmp:
        root = pathlib.Path(tmp)
        source = root / "model.stan"
        (root / "body.stan").write_text(NORMAL, encoding="utf-8")
        source.write_text('#include body.stan\n', encoding="utf-8")
        for kwargs in (dict(stan_file=source),
                       dict(stan_code='#include body.stan\n', include_paths=root)):
            included = stanli.bridgestan_model(**kwargs)
            reference = stanli.Model(stan_code=NORMAL)
            check("bridgestan_model resolves Stan includes",
                  included.log_density(np.array([0.5]), propto=True, jacobian=True)
                  == reference.log_prob_grad([0.5])[0])


def test_bridgestan_data_is_the_embed_payload():
    data = {"N": 3, "y": [0.1, 0.2, 0.3]}
    text = stanli.bridgestan_data(stan_code=DATED, name="d", data=data)
    check("bridgestan_data returns JSON text", isinstance(text, str))
    payload = json.loads(text)
    manifest = payload.pop("__stanli")
    check("the manifest carries this runtime's build id",
          manifest["build_id"] == stanli.build_id())
    check("the manifest carries the name", manifest["name"] == "d")
    check("the manifest carries the compiled model",
          manifest["mir"] == stanli.stan_to_mir(DATED))
    check("the data rides along unchanged", payload == data)
    check("a model without data is just the manifest",
          list(json.loads(stanli.bridgestan_data(stan_code=NORMAL))) == ["__stanli"])
    check("the default name matches Model",
          json.loads(stanli.bridgestan_data(stan_code=NORMAL))["__stanli"]["name"]
          == "stanli_model")
    check("a MIR argument is passed through",
          json.loads(stanli.bridgestan_data(mir=stanli.stan_to_mir(NORMAL)))
          ["__stanli"]["mir"] == stanli.stan_to_mir(NORMAL))

    lib = bind(ctypes.CDLL(str(stanli.runtime_path())))
    m, err = construct(lib, stanli.bridgestan_data(stan_code=DATED, data=data))
    check(f"a plain BridgeStan client can construct from it ({err})", m)
    if m:
        want = stanli.Model(stan_code=DATED, data=data).log_prob_grad([0.5])[0]
        check("its density matches stanli.Model",
              log_density(lib, m, [0.5]) == want)
        lib.bs_model_destruct(m)


def test_non_finite_data():
    # json.dumps writes NaN and +/-Infinity as bare tokens, which Stan's
    # data reader accepts; the model rejects unless all three arrive.
    data = {"a": float("nan"), "b": float("inf"), "c": float("-inf")}
    text = stanli.bridgestan_data(stan_code=NONFINITE, data=data)
    check("json.dumps wrote bare non-finite tokens",
          "NaN" in text and "-Infinity" in text)
    lib = bind(ctypes.CDLL(str(stanli.runtime_path())))
    m, err = construct(lib, text)
    check(f"NaN and Infinity data construct ({err})", m)
    if m:
        lib.bs_model_destruct(m)


def test_runtime_path_names_the_loaded_library():
    path = stanli.runtime_path()
    check("runtime_path is a file", path.is_file())
    check("runtime_path is exported",
          "runtime_path" in stanli.__all__ and "bridgestan_data" in stanli.__all__)


def test_bridgestan_data_reentrant_close():
    m = stanli.Model(stan_code=NORMAL)

    class ReentrantDict(dict):
        def items(self):
            m.close()
            return super().items()

    raised = False
    try:
        m.bridgestan_data(data=ReentrantDict(x=1.0))
    except Exception:
        raised = True
    check("reentrant close during bridgestan_data raises cleanly", raised)


def main():
    test_runtime_path_names_the_loaded_library()
    test_bridgestan_data_is_the_embed_payload()
    test_non_finite_data()
    test_two_models_through_one_library()
    test_wrong_build_is_loud()
    test_bridgestan_model_sugar()
    test_bridgestan_data_reentrant_close()
    if failures:
        print(f"{len(failures)} failures")
        return 1
    print("test_bridgestan_embed OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
