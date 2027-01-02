#!/usr/bin/env python3
"""Parity and contract tests for tools/stanc_provenance.py."""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import stanc_provenance as sp  # noqa: E402


def _bash_prov(root: pathlib.Path, expr: str) -> str:
    return subprocess.check_output(
        ["bash", "-euo", "pipefail", "-c", f"source tools/stanc_embed/provenance.sh && {expr}"],
        cwd=root,
        text=True,
    ).rstrip("\n")


class StancProvenanceParityTests(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "requires Unix bash")
    def test_exact_parity_with_provenance_sh(self):
        self.assertEqual(sp.stanc_embed_inputs_sha256(REPO), _bash_prov(REPO, "stanc_embed_inputs_sha256"))
        self.assertEqual(sp.stanc_embed_key(REPO), _bash_prov(REPO, "stanc_embed_key"))
        self.assertEqual(str(sp.stanc_embed_dir(REPO)), _bash_prov(REPO, "stanc_embed_dir"))
        self.assertEqual(
            sp.stancjs_input_paths(REPO),
            _bash_prov(REPO, "stanli_stancjs_inputs").splitlines(),
        )
        self.assertEqual(sp.stancjs_inputs_sha256(REPO), _bash_prov(REPO, "stanli_stancjs_inputs_sha256"))

    def test_cli_outputs_match_python_api(self):
        script = str(REPO / "tools" / "stanc_provenance.py")
        for cmd, expected in (
            ("key", sp.stanc_embed_key(REPO)),
            ("dir", str(sp.stanc_embed_dir(REPO))),
            ("native-inputs", sp.stanc_embed_inputs_sha256(REPO)),
            ("js-inputs", sp.stancjs_inputs_sha256(REPO)),
        ):
            out = subprocess.check_output([sys.executable, script, cmd], cwd=REPO, text=True).strip()
            self.assertEqual(out, expected)

    def test_input_hash_isolation_and_stamp_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = pathlib.Path(tmp) / "repo"
            shutil.copytree(REPO / "compiler" / "native", tree / "compiler" / "native")
            shutil.copytree(REPO / "compiler" / "ocaml", tree / "compiler" / "ocaml")
            shutil.copytree(REPO / "compiler" / "js", tree / "compiler" / "js")
            shutil.copytree(REPO / "tools" / "stanc_embed", tree / "tools" / "stanc_embed")
            (tree / "deps").mkdir(parents=True)
            shutil.copy2(REPO / "deps" / "pins.env", tree / "deps" / "pins.env")

            key0 = sp.stanc_embed_key(tree)
            js0 = sp.stancjs_inputs_sha256(tree)
            self.assertRegex(key0, r"^[0-9a-f]{16}$")

            # Editing a native-only script must invalidate native key, not JS hash.
            build_sh = tree / "tools" / "stanc_embed" / "build.sh"
            orig_build = build_sh.read_bytes()
            build_sh.write_bytes(orig_build + b"\n# native-only comment\n")
            self.assertNotEqual(sp.stanc_embed_key(tree), key0)
            self.assertEqual(sp.stancjs_inputs_sha256(tree), js0)
            build_sh.write_bytes(orig_build)
            self.assertEqual(sp.stanc_embed_key(tree), key0)

            # Cache-hit validation (no opam switch).
            src_sha = sp.read_setup("STANC3_SRC_SHA", tree)
            ocaml_ver = sp.read_setup("OCAML_VERSION", tree)
            src_repo = sp.read_setup("STANC3_SRC_REPO", tree)
            switch = sp.read_setup("OPAM_SWITCH", tree)
            obj = tree / "stanc_embed.o"
            obj.write_bytes(b"obj")
            stamp = pathlib.Path(f"{obj}.stamp")
            stamp.write_text(
                f"format={sp.EMBED_STAMP_FORMAT}\n"
                f"stanc3_src_sha={src_sha}\n"
                f"producer_inputs_sha256={sp.stanc_embed_inputs_sha256(tree)}\n"
                f"ocaml_version={ocaml_ver}\n"
                "ocaml_target=x86_64-linux\n"
                "dune_version=3.24.2\n",
                encoding="utf-8",
            )
            with mock.patch.object(sp, "opam_switch_exists", return_value=False):
                self.assertTrue(sp.stanc_embed_artifact_matches(tree, obj, src_sha, switch))
                self.assertFalse(sp.stanc_embed_artifact_matches(tree, obj, "0" * 40, switch))

            js_art = tree / "stanc.js"
            js_art.write_bytes(b"console.log(1);\n")
            js_sha = sp.sha256_file(js_art)
            js_stamp = pathlib.Path(f"{js_art}.stamp")
            js_stamp.write_text(
                f"format={sp.STANCJS_STAMP_FORMAT}\n"
                f"stanc3_src_repo={src_repo}\n"
                f"stanc3_src_sha={src_sha}\n"
                f"opam_switch={switch}\n"
                f"ocaml_version={ocaml_ver}\n"
                "ocaml_target=x86_64-linux\n"
                "dune_version=3.24.2\n"
                "js_of_ocaml_version=6.4.1\n"
                "esbuild_version=0.28.2\n"
                f"producer_inputs_sha256={js0}\n"
                "dune_profile=release\n"
                "dune_subst=1\n"
                f"artifact_sha256={js_sha}\n",
                encoding="utf-8",
            )
            with mock.patch.object(sp, "opam_switch_exists", return_value=False):
                self.assertTrue(sp.stancjs_artifact_matches(tree, js_art, src_repo, src_sha, switch))
                js_art.write_bytes(b"console.log(2);\n")
                self.assertFalse(sp.stancjs_artifact_matches(tree, js_art, src_repo, src_sha, switch))

    def test_install_overlay_copies_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = pathlib.Path(tmp) / "stanc3"
            out = sp.install_overlay(REPO, "native", dest)
            self.assertEqual(out, dest / "src" / "stanc_embed")
            self.assertTrue((out / "dune").is_file())
            self.assertTrue((out / "stanli_pipeline.ml").is_file())
            self.assertTrue((out / "stanli_compiler_cli.ml").is_file())
            with self.assertRaises(ValueError):
                sp.install_overlay(REPO, "invalid", dest)


if __name__ == "__main__":
    unittest.main()
