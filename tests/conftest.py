from importlib.util import find_spec
from pathlib import Path


def pytest_ignore_collect(collection_path: Path, config):
    # The legacy direct fastcoref smoke test exits when its optional package is absent.
    if collection_path.name == "test_fastcoref_direct.py" and find_spec("fastcoref") is None:
        return True
    return False
