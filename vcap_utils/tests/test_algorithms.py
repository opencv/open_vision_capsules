import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np


_ALGORITHMS_DIR = Path(__file__).resolve().parents[1] / "vcap_utils" / "algorithms"


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _ALGORITHMS_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_linear_assignment = _load_module(
    "vcap_utils_linear_assignment", "linear_assignment.py"
).linear_assignment
_non_max_suppression = _load_module(
    "vcap_utils_nonmax_suppression", "nonmax_suppression.py"
).non_max_suppression


def test_linear_assignment_optimal_matching():
    cost = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    indices = _linear_assignment(cost)
    assert indices.shape == (3, 2)
    assert cost[indices[:, 0], indices[:, 1]].sum() == 5


def test_linear_assignment_rectangular_matrix():
    cost = np.array([[10, 1, 5], [2, 9, 4]])
    indices = _linear_assignment(cost)
    assert indices.shape == (2, 2)
    assert cost[indices[:, 0], indices[:, 1]].sum() == 3


def test_non_max_suppression_suppresses_overlapping_box():
    high = SimpleNamespace(
        bbox=SimpleNamespace(xywh=[0, 0, 10, 10]),
        extra_data={"confidence": 0.9},
    )
    low = SimpleNamespace(
        bbox=SimpleNamespace(xywh=[1, 1, 10, 10]),
        extra_data={"confidence": 0.5},
    )
    far = SimpleNamespace(
        bbox=SimpleNamespace(xywh=[100, 100, 10, 10]),
        extra_data={"confidence": 0.8},
    )

    kept = _non_max_suppression([high, low, far], max_bbox_overlap=0.5)
    assert high in kept
    assert far in kept
    assert low not in kept
    assert len(kept) == 2


def test_non_max_suppression_empty_input():
    assert _non_max_suppression([], max_bbox_overlap=0.5) == []
