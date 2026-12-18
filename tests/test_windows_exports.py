"""Keep the explicit PE exports in sync with the public C ABI headers."""

import importlib.util
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "gen_exported_symbols", ROOT / "tools/gen_exported_symbols.py")
gen = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gen)


class WindowsExportsTest(unittest.TestCase):
    def test_def_file_is_generated_from_the_headers(self):
        self.assertEqual(gen.DEF.read_text(encoding="utf-8"), gen.render(),
                         "run tools/gen_exported_symbols.py")

    def test_every_header_declares_exports(self):
        for header in gen.HEADERS:
            with self.subTest(header=header):
                self.assertTrue(gen.declared_symbols(
                    (ROOT / header).read_text(encoding="utf-8")))

    def test_declarations_ignore_comments_and_callback_types(self):
        self.assertEqual(
            gen.declared_symbols("""
                // stanli_comment();
                /* bs_comment(); */
                typedef void (*stanli_callback)(int value);
                int64_t stanli_example
                    (const stanli_model* model);
                BS_PUBLIC extern const int bs_major_version;
                BS_PUBLIC void bs_example(void);
                int64_t stanli_example(const stanli_model* model);
            """),
            [("stanli_example", False), ("bs_major_version", True),
             ("bs_example", False)],
        )

    def test_data_exports_carry_the_data_keyword(self):
        lines = gen.render().splitlines()
        self.assertIn("  bs_major_version DATA", lines)
        self.assertIn("  stanli_abi_version", lines)


if __name__ == "__main__":
    unittest.main()
