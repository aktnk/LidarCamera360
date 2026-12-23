"""The Spirula check must read the --help banner as UTF-8, whatever the Windows code page."""
import subprocess

import pytest

from raven_app import config

# A localized Spirula banner. As UTF-8 bytes it is not valid cp932, the code page of a Japanese
# Windows, so a child read with the locale encoding raises instead of returning the banner.
BANNER = "Spirula Studio 0.9 — 3D ガウシアン・スプラッティング"
HELP = (BANNER + "\n使い方: spirula <コマンド> [オプション]\n").encode("utf-8")


def _run_like_a_japanese_windows(cmd, **kwargs):
    """subprocess.run as it behaves there: text output is decoded with cp932 unless an encoding is given."""
    assert kwargs.get("text") and kwargs.get("capture_output")
    encoding = kwargs.get("encoding") or "cp932"
    stdout = HELP.decode(encoding, kwargs.get("errors") or "strict")
    return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")


def test_banner_bytes_are_not_cp932():
    with pytest.raises(UnicodeDecodeError):
        HELP.decode("cp932")


def test_utf8_banner_validates_on_a_japanese_code_page(tmp_path, monkeypatch):
    exe = tmp_path / "spirula.exe"
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(config.subprocess, "run", _run_like_a_japanese_windows)
    assert config.validate_tool("spirula", str(exe)) == (True, BANNER)


def test_undecodable_bytes_do_not_fail_the_check(tmp_path, monkeypatch):
    exe = tmp_path / "spirula.exe"
    exe.write_bytes(b"MZ")

    def run(cmd, **kwargs):
        stdout = (b"Spirula \xff\xfe build\n").decode(kwargs["encoding"], kwargs["errors"])
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(config.subprocess, "run", run)
    ok, banner = config.validate_tool("spirula", str(exe))
    assert ok and banner.startswith("Spirula") and banner.endswith("build")


def test_a_failing_spirula_is_reported(tmp_path, monkeypatch):
    exe = tmp_path / "spirula.exe"
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(config.subprocess, "run",
                        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 3, stdout="", stderr=""))
    assert config.validate_tool("spirula", str(exe)) == (False, "Process exited with code 3")
