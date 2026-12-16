"""Exercise the PE table gate with valid and corrupt binary records."""

from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_pe_unwind import check


def image(records, symbols=(), text_name=b".text"):
    """A two-section image: .text at RVA 0x1000, .pdata/.xdata at 0x2000.

    `symbols` are (name, section number, section offset, storage class)
    COFF symbols, written after the sections with their string table.
    """
    data = bytearray(0x600)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3c, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HH", data, 0x84, 0x8664, 2)
    struct.pack_into("<H", data, 0x94, 0xf0)
    struct.pack_into("<H", data, 0x98, 0x20b)
    struct.pack_into("<I", data, 0x98 + 108, 16)
    struct.pack_into("<II", data, 0x98 + 136, 0x2000, len(records) * 12)
    for index, (rva, raw, flags) in enumerate(((0x1000, 0x200, 0x60000020),
                                             (0x2000, 0x400, 0x40000040))):
        section = 0x188 + index * 40
        struct.pack_into("<IIII", data, section + 8, 0x200, rva, 0x200, raw)
        struct.pack_into("<I", data, section + 36, flags)
    for index, record in enumerate(records):
        struct.pack_into("<III", data, 0x400 + index * 12, *record)
    data[0x500] = 1  # UNWIND_INFO version 1, no frame or unwind operations.
    strings = bytearray(4)
    def string(name):
        strings.extend(name + b"\0")
        return len(strings) - len(name) - 1
    if len(text_name) > 8:
        data[0x188:0x190] = (b"/%d" % string(text_name)).ljust(8, b"\0")
    else:
        data[0x188:0x188 + len(text_name)] = text_name
    data[0x188 + 40:0x188 + 46] = b".pdata"
    if symbols:
        table = bytearray()
        for name, section, value, storage in symbols:
            raw = (name.ljust(8, b"\0") if len(name) <= 8
                   else struct.pack("<II", 0, string(name)))
            table += raw + struct.pack("<IhHBB", value, section, 0x20, storage, 0)
        struct.pack_into("<II", data, 0x8c, len(data), len(symbols))
        struct.pack_into("<I", strings, 0, len(strings))
        data += table + strings
    return data


class PeUnwindTest(unittest.TestCase):
    def test_valid_adjacent_functions(self):
        self.assertEqual(check(image([(0x1000, 0x1020, 0x2100),
                                      (0x1020, 0x1080, 0x2100)])), 2)

    def test_partial_link_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check(image([(0x1000, 0x1080, 0x2100), (0x1040, 0x1090, 0x2100)]))

    def test_duplicate_start(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            check(image([(0x1000, 0x1080, 0x2100), (0x1000, 0x1020, 0x2100)]))

    def test_range_outside_code(self):
        with self.assertRaisesRegex(ValueError, "not executable"):
            check(image([(0x2000, 0x2080, 0x2100)]))

    def test_bad_unwind_pointer(self):
        with self.assertRaisesRegex(ValueError, "outside file-backed"):
            check(image([(0x1000, 0x1080, 0x3000)]))

    def test_bad_unwind_version(self):
        data = image([(0x1000, 0x1080, 0x2100)])
        data[0x500] = 0
        with self.assertRaisesRegex(ValueError, "invalid unwind-info version"):
            check(data)

    def test_bad_record_names_function(self):
        data = image([(0x1000, 0x1020, 0x2100), (0x1040, 0x1030, 0x2100),
                      (0x1040, 0x1080, 0x2100)],
                     symbols=[(b"first", 1, 0x0, 2),
                              (b"_ZN5stanli8reversedEv", 1, 0x40, 2),
                              (b"alias", 1, 0x40, 3),
                              (b"after", 1, 0x80, 2),
                              (b".text", 1, 0x0, 3)],
                     text_name=b".text$long_name")
        with self.assertRaises(ValueError) as caught:
            check(data)
        message = str(caught.exception)
        self.assertIn("1 bad runtime-function record(s) of 3", message)
        self.assertIn("record 1: begin 0x1040 (.text$long_name+0x40)", message)
        self.assertIn("reversed runtime-function range (end is 0x10 before "
                      "begin)", message)
        self.assertIn("at or before: _ZN5stanli8reversedEv, alias at 0x1040 "
                      "(begin is +0x0)", message)
        self.assertIn("next symbol: after at 0x1080", message)
        self.assertIn("previous record: 0x1000..0x1020; at or before: first",
                      message)
        self.assertNotIn(".text at", message)

    # MinGW GCC with winpthreads r777 emits a RUNTIME_FUNCTION for the empty
    # cold partition do_sema_b_wait_intern.cold. The linker put it at the
    # same address as clock_getres64.cold, before it in stanli_check.exe
    # and after it in stanli_run.exe and stanli.dll.
    TIE_EMPTY_FIRST = [(0x1000, 0x1020, 0x2100), (0x1030, 0x1036, 0x2100),
                       (0x1040, 0x1040, 0x2100), (0x1040, 0x104a, 0x2100)]
    TIE_EMPTY_SECOND = [(0x1040, 0x104a, 0x2100), (0x1040, 0x1040, 0x2100),
                        (0x104a, 0x1050, 0x2100)]

    def test_empty_record_before_its_tie_is_accepted(self):
        self.assertEqual(check(image(self.TIE_EMPTY_FIRST)), 4)

    def test_empty_record_after_its_tie_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty runtime-function record "
                                    "sorts inside an earlier record"):
            check(image(self.TIE_EMPTY_SECOND))

    def test_empty_records_at_section_end_and_alone(self):
        self.assertEqual(check(image([(0x1000, 0x1000, 0x2100),
                                      (0x1000, 0x1010, 0x2100),
                                      (0x1200, 0x1200, 0x2100)])), 3)

    def test_rule_matches_the_binary_search(self):
        """The checker accepts a table exactly when lookup finds every record.

        lookup() is the search that Wine and ReactOS implement for
        RtlLookupFunctionEntry. A miss makes the unwinder treat the code as
        a leaf function.
        """
        def lookup(records, pc):
            low, high = 0, len(records) - 1
            while low <= high:
                middle = (low + high) // 2
                begin, end, _ = records[middle]
                if pc < begin:
                    high = middle - 1
                elif pc >= end:
                    low = middle + 1
                else:
                    return middle
            return None

        def every_address_found(records):
            return all(lookup(records, pc) == index
                       for index, (begin, end, _) in enumerate(records)
                       for pc in range(begin, end))

        self.assertTrue(every_address_found(self.TIE_EMPTY_FIRST))
        self.assertFalse(every_address_found(self.TIE_EMPTY_SECOND))
        self.assertIsNone(lookup(self.TIE_EMPTY_SECOND, 0x1040))

    def test_reports_every_bad_record(self):
        with self.assertRaises(ValueError) as caught:
            check(image([(0x1004, 0x1000, 0x2100), (0x1010, 0x1020, 0x2100),
                         (0x1030, 0x1028, 0x2100)]))
        message = str(caught.exception)
        self.assertIn("2 bad runtime-function record(s) of 3", message)
        self.assertIn("record 0:", message)
        self.assertIn("record 2:", message)
        self.assertNotIn("record 1:", message)

    def test_stripped_image_says_so(self):
        with self.assertRaisesRegex(ValueError, "no COFF symbol table"):
            check(image([(0x1004, 0x1000, 0x2100)]))

    def test_range_in_data_section(self):
        with self.assertRaisesRegex(ValueError, "0x2000 \\(.pdata\\+0x0\\)"):
            check(image([(0x2000, 0x2080, 0x2100)]))

    def test_demangler_applies_to_names(self):
        with self.assertRaisesRegex(ValueError, "at or before: <f>"):
            check(image([(0x1004, 0x1000, 0x2100)],
                        symbols=[(b"f", 1, 0x0, 2)]),
                  demangle=lambda name: f"<{name}>")

    def test_truncated_image(self):
        with self.assertRaisesRegex(ValueError, "truncated PE image"):
            check(b"MZ")


if __name__ == "__main__":
    unittest.main()
