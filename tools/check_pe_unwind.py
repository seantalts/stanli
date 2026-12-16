"""Check x64 PE exception tables before malformed records can hide C++ handlers.

A bad runtime-function record is reported with its RVAs, its section, the
kind of fault, its neighbouring records and the nearest COFF symbols, so
that one CI log names the function. MinGW links keep the COFF symbol table
unless the image is stripped; c++filt, when present, demangles the names.
"""

from bisect import bisect_right
from pathlib import Path
import shutil
import struct
import subprocess
import sys

# Enough to name the culprits without burying the log.
MAX_REPORTED = 20

IMAGE_SCN_MEM_EXECUTE = 0x20000000
IMAGE_SYM_CLASS_EXTERNAL = 2
IMAGE_SYM_CLASS_STATIC = 3
IMAGE_SYM_CLASS_LABEL = 6


class Image:
    """The headers, sections and COFF symbols of a PE32+ x86_64 image."""

    def __init__(self, data):
        self.data = data
        if data[:2] != b"MZ":
            raise ValueError("missing DOS signature")
        pe, = self.unpack("I", 0x3c)
        if data[pe:pe + 4] != b"PE\0\0":
            raise ValueError("missing PE signature")
        (machine, section_count, _, self.symbol_table, self.symbol_count,
         optional_size, _) = self.unpack("HHIIIHH", pe + 4)
        if machine != 0x8664:
            raise ValueError("expected an x86_64 PE image")
        optional = pe + 24
        magic, = self.unpack("H", optional)
        if magic != 0x20b or optional_size < 144:
            raise ValueError("expected PE32+ exception directory")
        directory_count, = self.unpack("I", optional + 108)
        if directory_count < 4:
            raise ValueError("missing exception directory")
        self.table, self.table_size = self.unpack("II", optional + 112 + 3 * 8)
        self.sections = []
        for index in range(section_count):
            header = optional + optional_size + index * 40
            raw_name = bytes(data[header:header + 8]).rstrip(b"\0")
            virtual_size, rva, raw_size, raw = self.unpack("IIII", header + 8)
            flags, = self.unpack("I", header + 36)
            self.sections.append({"name": self.section_name(raw_name),
                                  "rva": rva, "virtual_size": virtual_size,
                                  "raw_size": raw_size, "raw": raw,
                                  "flags": flags})
        self._symbols = None

    def unpack(self, fmt, offset):
        try:
            return struct.unpack_from("<" + fmt, self.data, offset)
        except struct.error as error:
            raise ValueError("truncated PE image") from error

    # -- COFF string and symbol tables -------------------------------------

    def string_at(self, offset):
        """A name from the COFF string table, or None without one."""
        if not self.symbol_table:
            return None
        start = self.symbol_table + self.symbol_count * 18 + offset
        if not 0 <= start < len(self.data):
            return None
        end = self.data.find(b"\0", start)
        return bytes(self.data[start:end if end >= 0 else len(self.data)]
                     ).decode("latin-1")

    def section_name(self, raw_name):
        # GNU ld writes names longer than 8 bytes as "/<string offset>".
        name = raw_name.decode("latin-1")
        if name.startswith("/") and name[1:].isdigit():
            return self.string_at(int(name[1:])) or name
        return name

    def symbols(self):
        """{section index: (sorted RVAs, names)} for code-like symbols."""
        if self._symbols is not None:
            return self._symbols
        found = {}
        index = 0
        end = self.symbol_table + self.symbol_count * 18
        while self.symbol_table and index < self.symbol_count:
            entry = self.symbol_table + index * 18
            if entry + 18 > min(end, len(self.data)):
                break
            raw = bytes(self.data[entry:entry + 8])
            value, number, _, storage, aux = struct.unpack_from(
                "<IhHBB", self.data, entry + 8)
            index += 1 + aux
            if not 0 < number <= len(self.sections) or storage not in (
                    IMAGE_SYM_CLASS_EXTERNAL, IMAGE_SYM_CLASS_STATIC,
                    IMAGE_SYM_CLASS_LABEL):
                continue
            if raw[:4] == b"\0\0\0\0":
                name = self.string_at(struct.unpack_from("<I", raw, 4)[0])
            else:
                name = raw.rstrip(b"\0").decode("latin-1")
            # Section-definition symbols (".text", ".text$foo") name no
            # function.
            if not name or name.startswith("."):
                continue
            rva = self.sections[number - 1]["rva"] + value
            found.setdefault(number - 1, []).append((rva, name))
        self._symbols = {}
        for section, entries in found.items():
            entries.sort()
            self._symbols[section] = ([rva for rva, _ in entries],
                                      [name for _, name in entries])
        return self._symbols

    # -- addresses ---------------------------------------------------------

    def section_of(self, rva):
        for index, section in enumerate(self.sections):
            size = max(section["virtual_size"], section["raw_size"])
            if section["rva"] <= rva < section["rva"] + size:
                return index
        return None

    def file_offset(self, rva, length):
        for section in self.sections:
            base, raw_size, raw = (section["rva"], section["raw_size"],
                                   section["raw"])
            if base <= rva and rva + length <= base + raw_size:
                offset = raw + rva - base
                if offset + length <= len(self.data):
                    return offset
        raise ValueError(f"RVA 0x{rva:x} (+{length}) lies outside file-backed sections")

    def describe_rva(self, rva):
        """'section+offset' for an RVA."""
        index = self.section_of(rva)
        if index is None:
            return "no section"
        section = self.sections[index]
        return f"{section['name']}+0x{rva - section['rva']:x}"

    def nearest_symbols(self, rva, demangle):
        """The symbols at or before an RVA and the next one after it."""
        if not self.symbol_table or not self.symbol_count:
            return ["no COFF symbol table (stripped image); build without -s "
                    "or link with -Wl,-Map to name this address"]
        index = self.section_of(rva)
        if index is None or index not in self.symbols():
            return ["no symbols in this section"]
        rvas, names = self.symbols()[index]
        at = bisect_right(rvas, rva)
        lines = []
        if at:
            base = rvas[at - 1]
            first = at - 1
            while first and rvas[first - 1] == base:
                first -= 1
            aliases = names[first:at][:3]
            lines.append(f"at or before: {', '.join(map(demangle, aliases))}"
                         f" at 0x{base:x} (begin is +0x{rva - base:x})")
        else:
            lines.append("at or before: none in this section")
        if at < len(rvas):
            lines.append(f"next symbol: {demangle(names[at])} at 0x{rvas[at]:x}"
                         f" (+0x{rvas[at] - rva:x} after begin)")
        return lines


def unwind_problem(image, unwind):
    """A problem with a record's UNWIND_INFO, or None."""
    try:
        offset = image.file_offset(unwind, 4)
    except ValueError as error:
        return str(error)
    version_flags, _, codes, _ = image.data[offset:offset + 4]
    version = version_flags & 7
    if version not in (1, 2, 3):
        return f"invalid unwind-info version {version} at 0x{unwind:x}"
    # Version 3 has a different variable-length encoding. For versions
    # 1/2, also check the code slots and optional handler/chained record.
    if version in (1, 2):
        flags = version_flags >> 3
        trailer = 12 if flags & 4 else 4 if flags & 3 else 0
        try:
            image.file_offset(unwind, 4 + ((codes + 1) & ~1) * 2 + trailer)
        except ValueError as error:
            return str(error)
    return None


def unwind_summary(image, unwind):
    try:
        offset = image.file_offset(unwind, 4)
    except ValueError:
        return f"unwind info 0x{unwind:x}: not file-backed"
    version_flags, prolog, codes, frame = image.data[offset:offset + 4]
    return (f"unwind info 0x{unwind:x}: version {version_flags & 7}, "
            f"flags 0x{version_flags >> 3:x}, prolog {prolog}, "
            f"{codes} code slots, frame 0x{frame:x}")


def check(data, demangle=lambda name: name):
    """Return the runtime-function count; raise ValueError for a malformed image.

    The error lists every bad record (up to MAX_REPORTED) with enough
    context to find the function that produced it.
    """
    image = Image(data)
    if not image.table or not image.table_size or image.table_size % 12:
        raise ValueError("missing or truncated runtime-function table")
    table_offset = image.file_offset(image.table, image.table_size)
    count = image.table_size // 12
    records = [image.unpack("III", table_offset + index * 12)
               for index in range(count)]

    def executable(begin, end):
        # An empty record may sit at the very end of a code section.
        return any(s["rva"] <= begin and end <= s["rva"] + s["virtual_size"]
                   and (begin < end or begin <= s["rva"] + s["virtual_size"])
                   and s["flags"] & IMAGE_SCN_MEM_EXECUTE
                   for s in image.sections)

    # The lookup is a binary search over BeginAddress: it goes left when
    # pc < BeginAddress, right when pc >= EndAddress, and otherwise returns
    # the record. It finds every address of every non-empty record exactly
    # when each record begins at or after the largest EndAddress before it.
    # An empty record (begin == end) contains no address, so the search
    # never returns it and passes over it in the right direction. MinGW
    # GCC emits one for an empty .cold partition (winpthreads r777,
    # do_sema_b_wait_intern.cold), so it is allowed. If an empty record
    # sorts after a record with the same begin, a probe that lands on it
    # goes right and skips that record, so the ordering rule still applies.
    bad = []
    previous_end = 0
    for index, (begin, end, unwind) in enumerate(records):
        faults = []
        if begin > end:
            faults.append("reversed runtime-function range "
                          f"(end is 0x{begin - end:x} before begin)")
        if begin < previous_end:
            if begin == end:
                faults.append(
                    "empty runtime-function record sorts inside an earlier "
                    f"record (previous end 0x{previous_end:x}); a binary "
                    "search that probes it moves right and skips that record")
            else:
                faults.append("overlapping or unsorted runtime-function range "
                              f"(previous end 0x{previous_end:x})")
        if begin <= end and not executable(begin, end):
            faults.append(f"runtime-function range 0x{begin:x}..0x{end:x} is "
                          "not executable (out of section or in a "
                          "non-code section)")
        problem = unwind_problem(image, unwind)
        if problem:
            faults.append(problem)
        if faults:
            bad.append((index, faults))
        previous_end = max(previous_end, end)
    if not bad:
        return count

    lines = [f"{len(bad)} bad runtime-function record(s) of {count}"]
    for index, faults in bad[:MAX_REPORTED]:
        begin, end, unwind = records[index]
        lines.append(f"record {index}: begin 0x{begin:x} ({image.describe_rva(begin)}), "
                     f"end 0x{end:x}, length {end - begin:+d}")
        lines.extend(f"  fault: {fault}" for fault in faults)
        lines.extend(f"  {line}" for line in image.nearest_symbols(begin, demangle))
        lines.append(f"  {unwind_summary(image, unwind)}")
        for label, other in (("previous", index - 1), ("next", index + 1)):
            if 0 <= other < count:
                o_begin, o_end, _ = records[other]
                near = image.nearest_symbols(o_begin, demangle)[0]
                lines.append(f"  {label} record: 0x{o_begin:x}..0x{o_end:x}; {near}")
    if len(bad) > MAX_REPORTED:
        lines.append(f"... and {len(bad) - MAX_REPORTED} more")
    raise ValueError("\n".join(lines))


def cxxfilt_demangler():
    """A demangler that uses c++filt when it is on PATH."""
    tool = shutil.which("c++filt")
    cache = {}
    def demangle(name):
        if tool is None or not name.startswith("_Z"):
            return name
        if name not in cache:
            try:
                out = subprocess.run([tool, name], capture_output=True,
                                     text=True, timeout=30).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                out = ""
            cache[name] = f"{name} [{out}]" if out and out != name else name
        return cache[name]
    return demangle


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: check_pe_unwind.py <x64.exe-or-dll> [...]")
    demangle = cxxfilt_demangler()
    failed = False
    for argument in sys.argv[1:]:
        path = Path(argument)
        try:
            count = check(path.read_bytes(), demangle)
        except (OSError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed = True
            continue
        print(f"{path}: {count} ordered, nonoverlapping runtime-function records")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
