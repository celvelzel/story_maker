"""The demo reads the environment file through the shared reader.

The reader itself is owned by ``src/utils/env_file.py`` and is tested
there.  What matters here is that the demo does not carry a second
copy of it, because two copies drift apart.
"""
import importlib.util
from pathlib import Path

from src.utils import env_file


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "demo" / "run_agent_demo.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_agent_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_demo_uses_the_shared_reader():
    module = _load_module()
    assert module.load_env_file is env_file.load_env_file
