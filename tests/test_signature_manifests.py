#!/usr/bin/env python3
"""The committed signature manifests must regenerate identically anywhere."""
import json
import pathlib
import re
import unittest

REPO = pathlib.Path(__file__).resolve().parents[1]
MANIFESTS = ("tests/function_coverage/builtin_signatures_manifest.json",
             "tests/function_coverage/density_signatures_manifest.json")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def manifests():
    for name in MANIFESTS:
        yield name, json.loads((REPO / name).read_text())


class SignatureManifestPortabilityTest(unittest.TestCase):
    def test_model_paths_are_posix(self):
        for name, manifest in manifests():
            for model in manifest["models"]:
                self.assertNotIn("\\", model["file"], name)

    def test_manifests_use_signature_dump_sha256_not_build_id(self):
        for name, manifest in manifests():
            self.assertNotIn("stanc_build_id", manifest, name)
            self.assertRegex(manifest["signature_dump_sha256"], SHA256, name)


if __name__ == "__main__":
    unittest.main()
