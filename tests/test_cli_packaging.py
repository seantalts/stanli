#!/usr/bin/env python3
"""How users get the stanli command line: install.sh, the Homebrew formula
that tools/gen_homebrew_formula.py writes, and the Python entry point.

    python3 -m unittest tests/test_cli_packaging.py

install.sh runs against file:// fixtures with a fake `uname` on PATH, so the
tests download nothing and cover every platform from any machine.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
INSTALL_SH = ROOT / "install.sh"

spec = importlib.util.spec_from_file_location(
    "gen_homebrew_formula", ROOT / "tools" / "gen_homebrew_formula.py")
gen_homebrew_formula = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen_homebrew_formula)

# (uname -s, uname -m, archive platform)
UNIX_PLATFORMS = [
    ("Darwin", "arm64", "darwin-arm64"),
    ("Darwin", "x86_64", "darwin-x86_64"),
    ("Linux", "x86_64", "linux-x86_64"),
    ("Linux", "aarch64", "linux-aarch64"),
    ("Linux", "arm64", "linux-aarch64"),
    ("Linux", "amd64", "linux-x86_64"),
]
ARCHIVES = ["darwin-arm64", "darwin-x86_64", "linux-x86_64", "linux-aarch64"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipIf(sys.platform == "win32", "install.sh targets macOS and Linux")
class InstallScriptTest(unittest.TestCase):
    def test_posix_syntax(self):
        subprocess.run(["sh", "-n", str(INSTALL_SH)], check=True)
        for shell in ("dash", "posh"):
            if shutil.which(shell):
                subprocess.run([shell, "-n", str(INSTALL_SH)], check=True)
        if shutil.which("checkbashisms"):
            subprocess.run(["checkbashisms", str(INSTALL_SH)], check=True)
        if shutil.which("shellcheck"):
            subprocess.run(["shellcheck", "-s", "sh", str(INSTALL_SH)],
                           check=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.release = self.tmp / "release"
        self.release.mkdir()
        payload = self.tmp / "payload"
        payload.mkdir()
        # A stand-in for the real executable.
        stanli = payload / "stanli"
        stanli.write_text("#!/bin/sh\necho 'stanli 9.9.9'\n")
        stanli.chmod(0o644)  # install.sh must set the mode itself
        for name in ARCHIVES:
            with tarfile.open(self.release / f"stanli-cli-{name}.tar.gz",
                              "w:gz") as tar:
                tar.add(stanli, arcname="stanli")
        (self.release / "stanli-cli-windows-x86_64.zip").write_bytes(b"zip")
        self.write_sums()
        self.bin = self.tmp / "bin"
        self.bin.mkdir()

    def write_sums(self, override=None, star=False):
        lines = []
        for path in sorted(self.release.glob("stanli-cli-*")):
            digest = (override or {}).get(path.name, sha256(path))
            lines.append(f"{digest} {'*' if star else ' '}{path.name}\n")
        (self.release / "SHA256SUMS").write_text("".join(lines))

    def install(self, system="Darwin", machine="arm64", env=None, shell="sh"):
        uname = self.bin / "uname"
        uname.write_text(
            "#!/bin/sh\n"
            f'case "$1" in -s) echo {system} ;; -m) echo {machine} ;; '
            "*) exit 1 ;; esac\n")
        uname.chmod(0o755)
        target = self.tmp / "install dir"
        environment = dict(
            os.environ,
            PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            HOME=str(self.tmp),
            STANLI_INSTALL_DIR=str(target),
            STANLI_DOWNLOAD_URL=self.release.as_uri())
        environment.update(env or {})
        result = subprocess.run([shell, str(INSTALL_SH)], env=environment,
                                capture_output=True, text=True, timeout=60)
        return result, target / "stanli"

    def test_installs_each_platform(self):
        for system, machine, platform in UNIX_PLATFORMS:
            with self.subTest(platform=f"{system} {machine}"):
                # A different payload per platform shows which one it took.
                for name in ARCHIVES:
                    path = self.release / f"stanli-cli-{name}.tar.gz"
                    if name != platform:
                        path.write_bytes(b"not this one")
                stanli = self.tmp / "payload" / "stanli"
                with tarfile.open(self.release /
                                  f"stanli-cli-{platform}.tar.gz",
                                  "w:gz") as tar:
                    tar.add(stanli, arcname="stanli")
                self.write_sums()
                result, installed = self.install(system, machine)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"stanli-cli-{platform}.tar.gz", result.stdout)
                self.assertIn("checksum verified", result.stdout)
                self.assertIn("stanli 9.9.9", result.stdout)
                self.assertEqual(installed.stat().st_mode & 0o777, 0o755)
                self.assertEqual(
                    subprocess.run([str(installed)], capture_output=True,
                                   text=True).stdout, "stanli 9.9.9\n")
                self.assertEqual(
                    [p.name for p in installed.parent.iterdir()], ["stanli"])
                installed.unlink()

    def test_installs_under_dash(self):
        """macOS's sh is bash; dash is the strict POSIX shell of Debian."""
        if not shutil.which("dash"):
            self.skipTest("no dash")
        result, installed = self.install("Linux", "x86_64", shell="dash")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(installed.stat().st_mode & 0o777, 0o755)

    def test_binary_mode_checksum_lines(self):
        self.write_sums(star=True)
        result, installed = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(installed.exists())

    def test_path_hint_only_when_the_directory_is_not_on_path(self):
        result, _ = self.install()
        self.assertIn("is not on your PATH", result.stdout)
        target = self.tmp / "install dir"
        result, _ = self.install(env={
            "PATH": f"{self.bin}{os.pathsep}{target}{os.pathsep}"
                    f"{os.environ['PATH']}"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("is not on your PATH", result.stdout)

    def test_a_bad_checksum_installs_nothing(self):
        self.write_sums(override={"stanli-cli-darwin-arm64.tar.gz": "0" * 64})
        result, installed = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("checksum mismatch", result.stderr)
        self.assertFalse(installed.parent.exists())

    def test_a_bad_checksum_keeps_the_installed_version(self):
        installed = self.tmp / "install dir" / "stanli"
        installed.parent.mkdir()
        installed.write_text("old")
        self.write_sums(override={"stanli-cli-darwin-arm64.tar.gz": "0" * 64})
        result, _ = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(installed.read_text(), "old")
        self.assertEqual([p.name for p in installed.parent.iterdir()],
                         ["stanli"])

    def test_an_unlisted_archive_installs_nothing(self):
        (self.release / "SHA256SUMS").write_text(
            f"{'0' * 64}  stanli-cli-darwin-arm64.tar.gz.bak\n")
        result, installed = self.install()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not list stanli-cli-darwin-arm64.tar.gz",
                      result.stderr)
        self.assertFalse(installed.exists())

    def test_unsupported_platforms_fail_clearly(self):
        for system, machine, says in (
                ("MINGW64_NT-10.0", "x86_64", "stanli-cli-windows-x86_64.zip"),
                ("FreeBSD", "amd64", "unsupported operating system: FreeBSD"),
                ("Linux", "riscv64", "unsupported architecture: riscv64")):
            with self.subTest(system=system, machine=machine):
                result, installed = self.install(system, machine)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(says, result.stderr)
                self.assertFalse(installed.exists())

    def test_release_urls(self):
        """Without STANLI_DOWNLOAD_URL the script names GitHub's URLs; a fake
        curl records them instead of downloading."""
        curl = self.bin / "curl"
        log = self.tmp / "curl.log"
        curl.write_text(f'#!/bin/sh\necho "$4" >> "{log}"\nexit 22\n')
        curl.chmod(0o755)
        base = "https://github.com/seantalts/stanli/releases"
        for version, url in (
                ("", f"{base}/latest/download/"),
                ("0.38.0", f"{base}/download/v0.38.0/"),
                ("v0.38.0", f"{base}/download/v0.38.0/")):
            with self.subTest(version=version):
                log.unlink(missing_ok=True)
                result, _ = self.install(env={"STANLI_DOWNLOAD_URL": "",
                                              "STANLI_VERSION": version})
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(log.read_text(),
                                 url + "stanli-cli-darwin-arm64.tar.gz\n")


class HomebrewFormulaTest(unittest.TestCase):
    def sums(self, platforms=ARCHIVES):
        return {f"stanli-cli-{p}.tar.gz": hashlib.sha256(p.encode()).hexdigest()
                for p in platforms}

    def sums_text(self, sums):
        return "".join(f"{digest}  {name}\n" for name, digest in sums.items())

    def test_every_platform_has_its_url_and_checksum(self):
        sums = self.sums()
        text = gen_homebrew_formula.formula("v1.2.3", sums)
        self.assertIn('version "1.2.3"', text)
        for name, digest in sums.items():
            url = ("https://github.com/seantalts/stanli/releases/download/"
                   f"v1.2.3/{name}")
            self.assertIn(f'url "{url}"\n      sha256 "{digest}"', text)
        self.assertIn('bin.install "stanli"', text)
        self.assertIn('shell_output("#{bin}/stanli --version")', text)
        # Each archive sits under the block for its OS and CPU.
        macos, linux = text.split("on_linux do")
        self.assertLess(macos.index("on_arm"), macos.index("darwin-arm64"))
        self.assertLess(macos.index("on_intel"), macos.index("darwin-x86_64"))
        self.assertLess(linux.index("on_arm"), linux.index("linux-aarch64"))
        self.assertLess(linux.index("on_intel"), linux.index("linux-x86_64"))

    def test_reads_sha256sum_output(self):
        sums = self.sums()
        text = self.sums_text(sums).replace("  stanli-cli-linux", " *stanli-cli-linux")
        text += f"{'a' * 64}  stanli-cli-windows-x86_64.zip\n"
        parsed = gen_homebrew_formula.parse_checksums(text)
        for name, digest in sums.items():
            self.assertEqual(parsed[name], digest)
        with self.assertRaisesRegex(ValueError, "line 1"):
            gen_homebrew_formula.parse_checksums("abc  stanli\n")

    def test_a_missing_archive_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "stanli-cli-linux-aarch64"):
            gen_homebrew_formula.formula(
                "1.2.3", self.sums(ARCHIVES[:3]))
        with self.assertRaisesRegex(ValueError, "X.Y.Z"):
            gen_homebrew_formula.formula("latest", self.sums())

    def test_command_line_and_ruby_syntax(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "SHA256SUMS").write_text(self.sums_text(self.sums()))
            out = tmp / "Formula" / "stanli.rb"
            subprocess.run(
                [sys.executable, str(ROOT / "tools/gen_homebrew_formula.py"),
                 "--version", "1.2.3", "--checksums", str(tmp / "SHA256SUMS"),
                 "--output", str(out)], check=True)
            self.assertIn("class Stanli < Formula", out.read_text())
            (tmp / "SHA256SUMS").write_text("")
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/gen_homebrew_formula.py"),
                 "--version", "1.2.3", "--checksums", str(tmp / "SHA256SUMS")],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("does not list", result.stderr)
            if not shutil.which("ruby"):
                self.skipTest("no ruby to check the formula's syntax")
            subprocess.run(["ruby", "-c", str(out)], check=True,
                           capture_output=True)


def _built_library():
    """The libstanli to test: $STANLI_LIB, else build-rel's, else None."""
    if os.environ.get("STANLI_LIB"):
        return Path(os.environ["STANLI_LIB"])
    name = {"darwin": "libstanli.dylib",
            "win32": "stanli.dll"}.get(sys.platform, "libstanli.so")
    path = ROOT / "build-rel" / name
    return path if path.exists() else None


def _has_numpy():
    return importlib.util.find_spec("numpy") is not None


class PythonEntryPointTest(unittest.TestCase):
    """`pip install stanli` installs a `stanli` command that runs the C++
    command line through stanli_cli_run in the packaged library."""

    MODEL = "parameters { real x; }\nmodel { x ~ normal(1, 2); }\n"

    def test_console_script_is_declared(self):
        setup = (ROOT / "python/setup.py").read_text()
        self.assertIn(
            'entry_points={"console_scripts": ["stanli=stanli._cli:main"]}',
            setup)
        source = (ROOT / "python/stanli/_cli.py").read_text()
        self.assertIn("def main():", source)
        self.assertIn("stanli_cli_run", source)
        exports = (ROOT / "tools/exported_symbols.def").read_text().split()
        self.assertIn("stanli_cli_run", exports)

    def test_library_exports_stanli_cli_run(self):
        lib = _built_library()
        if lib is None:
            self.skipTest("no built libstanli; set STANLI_LIB")
        if sys.platform == "win32" or not shutil.which("nm"):
            self.skipTest("needs nm")
        flags = ["-gU"] if sys.platform == "darwin" else ["-D",
                                                         "--defined-only"]
        names = subprocess.run(["nm", *flags, str(lib)], check=True,
                               capture_output=True, text=True).stdout
        self.assertRegex(names, r"\b_?stanli_cli_run\b")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="stanli_entry_"))
        self.addCleanup(shutil.rmtree, self.tmp)

    def stage_package(self):
        """A copy of python/stanli whose _bin/ holds the built library."""
        lib = _built_library()
        if lib is None:
            self.skipTest("no built libstanli; set STANLI_LIB")
        if not _has_numpy():
            self.skipTest("the stanli package needs numpy")
        package = self.tmp / "site" / "stanli"
        (package / "_bin").mkdir(parents=True)
        for source in (ROOT / "python/stanli").glob("*.py"):
            shutil.copy(source, package / source.name)
        shutil.copy(lib, package / "_bin" / lib.name)
        work = self.tmp / "work"
        work.mkdir()
        (work / "m.stan").write_text(self.MODEL)
        env = dict(os.environ, PYTHONPATH=str(self.tmp / "site"))
        return work, env

    def stanli(self, work, env, *args, rc=0, module=True):
        if module:
            command = [sys.executable, "-m", "stanli._cli", *args]
        else:
            # What the console script that pip writes does.
            command = [sys.executable, "-c",
                       "import sys; from stanli._cli import main; "
                       "sys.argv = ['stanli'] + sys.argv[1:]; main()",
                       *args]
        result = subprocess.run(command, cwd=work, env=env,
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, rc, result.stderr)
        return result

    def test_version_sample_summary_diagnose(self):
        work, env = self.stage_package()
        version = self.stanli(work, env, "--version").stdout
        self.assertRegex(version, r"^stanli \d+\.\d+\.\d+")
        self.stanli(work, env, "m.stan", "--chains", "2", "--samples", "50",
                    "--warmup", "50", "--refresh", "0", "-o", "out.csv",
                    module=False)
        self.assertTrue((work / "out_1.csv").exists())
        self.assertTrue((work / "out_2.csv").exists())
        summary = self.stanli(work, env, "summary", "out_1.csv",
                              "out_2.csv").stdout
        self.assertIn("2 chains, 50 draws each", summary)
        diagnose = self.stanli(work, env, "diagnose", "out_1.csv",
                               "out_2.csv").stdout
        self.assertIn("Processing csv files", diagnose)
        error = self.stanli(work, env, "m.stan", "--bogus", rc=2).stderr
        self.assertIn("unknown flag --bogus", error)

    def test_same_draws_as_the_executable(self):
        work, env = self.stage_package()
        exe = ROOT / "build-rel" / ("stanli.exe" if sys.platform == "win32"
                                    else "stanli")
        exe = Path(os.environ.get("STANLI_EXE", exe))
        if not exe.exists():
            self.skipTest("no stanli executable; set STANLI_EXE")
        args = ["m.stan", "--seed", "3", "--samples", "20", "--warmup", "30"]
        via_python = self.stanli(work, env, *args).stdout
        native = subprocess.run([str(exe), *args], cwd=work,
                                capture_output=True, text=True, timeout=300,
                                check=True).stdout
        self.assertEqual(via_python, native)
        self.assertGreater(len(via_python.splitlines()), 20)


if __name__ == "__main__":
    unittest.main()
