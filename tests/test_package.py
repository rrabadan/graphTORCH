import importlib.util

import graphtorch


def test_package_version() -> None:
    assert isinstance(graphtorch.__version__, str)
    assert graphtorch.__version__.startswith("1.0")


def test_pure_pytorch_no_pyg_required() -> None:
    assert importlib.util.find_spec("torch") is not None
    assert importlib.util.find_spec("torch_geometric") is None
