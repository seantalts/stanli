"""Exercise diagnostic JSON through the tool and the shipped C API."""
import json
from pathlib import Path
import subprocess
import sys


def run_checked(command, **kwargs):
    result = subprocess.run(command, text=True, capture_output=True, **kwargs)
    assert result.returncode == 0, (command, result.returncode, result.stdout, result.stderr)
    return result


def main(tool, host):
    fixtures = Path("tests/fixtures")
    fixture = fixtures / "execution_rng.mir"
    # Use an existing empty JSON fixture; avoid temporary output beside sources.
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        data = Path(directory) / "empty.json"
        data.write_text("{}")
        command = [tool, str(fixture), str(data)]
        result = run_checked(command)
        report = json.loads(result.stdout)
        assert report["kind"] == "execution_manifest"
        assert report["host_probe"] == "not_run"
        assert report["write_array"]["status"] == "lowered"
        assert report["write_array"]["value_engine"] == "stanlir"
        assert report["interpreter_events"]
        # Transformed data still runs the MIR interpreter. The existing policy
        # allows that preparation, while the explicit strict diagnostic
        # rejects even constructing the interpreter.
        strict = subprocess.run(command + ["--forbid-mir"], text=True, capture_output=True)
        assert strict.returncode == 1
        assert json.loads(strict.stdout)["strict_violation"]
        assert "strict execution diagnostic" in strict.stderr
        nested = subprocess.run(command + ["--forbid-mir", "--execution-report"],
                                text=True, capture_output=True)
        assert nested.returncode == 1
        assert json.loads(nested.stdout)["strict_violation"]

        # A write_array that cannot be lowered keeps log_prob and names why;
        # the drivers that write draws refuse it (test_capi).
        refused = run_checked([tool, str(fixtures / "interp_fallback_region.mir"),
                               str(data)])
        section = json.loads(refused.stdout)["write_array"]
        assert section["status"] == "refused", section
        assert section["value_engine"] == "unavailable", section
        assert "csr_extract_w" in section["refusal"], section
        assert section["program"] is None, section

    # write_array is always compiled, so no host probes it. A draw that
    # rejects (execution_rng_reject) does so when it runs, not when the
    # model loads.
    for name in ["execution_rng", "execution_rng_reject", "execution_legacy_ode"]:
        command = [host, str(fixtures / (name + ".mir"))]
        ordinary = run_checked(command)
        observed = run_checked(command + ["--execution-report"])
        assert ordinary.stdout == observed.stdout
        assert '"kind":"execution_' not in ordinary.stderr
        events = [json.loads(line) for line in observed.stderr.splitlines()
                  if line.startswith('{"schema_version":')]
        manifests = [e for e in events if e["kind"] == "execution_manifest"]
        selections = [e for e in events if e["kind"] == "execution_host_selection"]
        assert len(manifests) == len(selections) == 1
        assert selections[0]["value_engine"] == "stanlir", selections
        assert selections[0]["probe_status"] == "not_required", selections
        assert not selections[0]["reason"], selections
    print("execution report CLI/C API checks passed")


if __name__ == "__main__":
    main(*sys.argv[1:])
