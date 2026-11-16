"""capsule_inference: run a capsule on an image."""
from .conftest import CAPSULE_NAME, tools_command


def test_infer_with_an_unpackaged_capsule(unpackaged_capsule, image_path, tmp_path):
    # The tool writes options.json into the working directory
    result = tools_command(
        "capsule_inference", "--capsule", str(unpackaged_capsule),
        "--images", str(image_path), cwd=tmp_path,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-1500:]
    assert "Available detection class_names are ['thing']" in output
    assert "'class_name': 'thing'" in output  # the detection the capsule returned
    assert "Display is not available" in output  # and it did not wait for a key press
    assert (tmp_path / "options.json").is_file()


def test_infer_with_a_packaged_capsule(capsule_dir, image_path, tmp_path):
    tools_command("capsule_packaging", "--capsule-dir", str(capsule_dir), check=True)
    cap = capsule_dir / f"{CAPSULE_NAME}.cap"
    result = tools_command(
        "capsule_inference", "--capsule", str(cap), "--images", str(image_path),
        cwd=tmp_path,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-1500:]
    assert "'class_name': 'thing'" in output
