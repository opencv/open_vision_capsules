"""capsule_packaging: package a capsule directory and unpackage it again."""
import filecmp
from pathlib import Path
from zipfile import ZipFile, is_zipfile

from .conftest import CAPSULE_NAME, tools_command


def _files(root: Path):
    return sorted(
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
    )


def test_package_creates_a_cap_next_to_the_capsule(capsule_dir):
    result = tools_command("capsule_packaging", "--capsule-dir", str(capsule_dir))
    assert result.returncode == 0, result.stderr
    cap = capsule_dir / f"{CAPSULE_NAME}.cap"
    assert cap.is_file() and cap.stat().st_size > 0


def test_package_is_a_plain_zip_with_all_files(capsule_dir, unpackaged_capsule):
    tools_command("capsule_packaging", "--capsule-dir", str(capsule_dir), check=True)
    with ZipFile(capsule_dir / f"{CAPSULE_NAME}.cap") as zf:
        names = sorted(n for n in zf.namelist() if not n.endswith("/"))
    assert names == _files(unpackaged_capsule)


def _unpackage(cap: Path, *extra: str) -> Path:
    """Unpackage ``cap``. The tool extracts into a directory named like the file, minus ``.cap``."""
    result = tools_command("capsule_packaging", "--capsule-file", str(cap), *extra)
    assert result.returncode == 0, result.stderr
    return cap.with_suffix("")


def test_round_trip_restores_identical_files(capsule_dir, unpackaged_capsule, tmp_path):
    tools_command("capsule_packaging", "--capsule-dir", str(capsule_dir), check=True)
    # Move the .cap elsewhere so the extraction does not land on the original directory
    cap = (capsule_dir / f"{CAPSULE_NAME}.cap").rename(tmp_path / "restored.cap")
    restored = _unpackage(cap)
    assert _files(restored) == _files(unpackaged_capsule)
    for rel in _files(unpackaged_capsule):
        assert filecmp.cmp(unpackaged_capsule / rel, restored / rel, shallow=False), rel


def test_round_trip_with_a_key(capsule_dir, unpackaged_capsule, tmp_path):
    key = "0123456789abcdef"
    tools_command(
        "capsule_packaging", "--capsule-dir", str(capsule_dir), "--capsule-key", key,
        check=True,
    )
    cap = (capsule_dir / f"{CAPSULE_NAME}.cap").rename(tmp_path / "restored_key.cap")
    assert not is_zipfile(cap), "an encrypted capsule must not be a readable zip"
    restored = _unpackage(cap, "--capsule-key", key)
    assert _files(restored) == _files(unpackaged_capsule)


def test_missing_capsule_py_is_reported(tmp_path):
    parent = tmp_path / "capsules"
    broken = parent / "detector_broken"
    broken.mkdir(parents=True)
    (broken / "meta.conf").write_text("[about]\napi_compatibility_version = 0.3\n")
    result = tools_command("capsule_packaging", "--capsule-dir", str(parent))
    assert result.returncode != 0
    assert "capsule.py" in (result.stderr + result.stdout)
