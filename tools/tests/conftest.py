"""Shared fixtures for the openvisioncapsule-tools tests.

The tests drive the installed ``openvisioncapsule-tools`` command, the same way a user
would, so they also verify that the built package installs and its entry point works.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

CAPSULE_NAME = "detector_fixture"

CAPSULE_PY = '''
from vcap import BaseCapsule, DeviceMapper, FloatOption, NodeDescription

from .backend import Backend


class Capsule(BaseCapsule):
    name = "detector_fixture"
    description = "A tiny detector capsule used by the openvisioncapsule-tools tests"
    version = 1
    device_mapper = DeviceMapper.map_to_single_cpu()
    input_type = NodeDescription(size=NodeDescription.Size.NONE)
    output_type = NodeDescription(
        size=NodeDescription.Size.ALL, detections=["thing"]
    )
    backend_loader = lambda capsule_files, device: Backend(device=device)
    options = {
        "threshold": FloatOption(
            default=0.5, min_val=0.0, max_val=1.0, description="A fixture option"
        ),
    }
'''

BACKEND_PY = '''
from vcap import BaseBackend, DetectionNode, rect_to_coords


class Backend(BaseBackend):
    def __init__(self, device):
        super().__init__()

    def process_frame(self, frame, detection_node, options, state):
        height, width = frame.shape[:2]
        return [
            DetectionNode(
                name="thing",
                coords=rect_to_coords([0, 0, width // 2, height // 2]),
                extra_data={"confidence": 0.9},
            )
        ]

    def close(self):
        pass
'''

META_CONF = "[about]\napi_compatibility_version = 0.3\n"


def tools_command(*args: str, cwd: Path = None, check: bool = False):
    """Run ``openvisioncapsule-tools <args>`` from the environment running the tests."""
    exe = Path(sys.executable).with_name("openvisioncapsule-tools")
    command: List[str] = [str(exe), *args]
    # No display: the tests must work in a container or CI, and must not open windows
    env = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
    return subprocess.run(
        command, cwd=cwd, env=env, capture_output=True, text=True, timeout=300,
        check=check,
    )


@pytest.fixture
def capsule_dir(tmp_path) -> Path:
    """An unpackaged fixture capsule inside its own parent directory.

    ``capsule_packaging --capsule-dir`` packages every sub-directory of the directory it is
    given, so the parent is what the tests pass, and ``<parent>/<name>.cap`` is the output.
    """
    parent = tmp_path / "capsules"
    capsule = parent / CAPSULE_NAME
    capsule.mkdir(parents=True)
    (capsule / "capsule.py").write_text(CAPSULE_PY)
    (capsule / "backend.py").write_text(BACKEND_PY)
    (capsule / "meta.conf").write_text(META_CONF)
    (capsule / "licenses").mkdir()
    (capsule / "licenses" / "model.LICENSE").write_text("test licence\n")
    return parent


@pytest.fixture
def unpackaged_capsule(capsule_dir) -> Path:
    return capsule_dir / CAPSULE_NAME


@pytest.fixture
def image_path(tmp_path) -> Path:
    path = tmp_path / "image.jpg"
    cv2.imwrite(str(path), np.full((64, 96, 3), 127, dtype=np.uint8))
    return path


@pytest.fixture
def clean_copy(tmp_path):
    """Copy a directory to a fresh location, to compare unpackaged files later."""

    def copy(source: Path) -> Path:
        target = tmp_path / "copy" / source.name
        shutil.copytree(source, target)
        return target

    return copy
