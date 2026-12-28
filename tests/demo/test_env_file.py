"""The demo reads the repository's own environment file.

The platform reads the process environment.  A developer who keeps the
settings in the repository's `.env` would otherwise have to export them
before every run, so the demo reads that file -- and an exported
variable still wins over the file.
"""
import importlib.util
import os
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "demo" / "run_agent_demo.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_agent_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def module():
    return _load_module()


def test_a_missing_file_is_not_an_error(module, tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_PROBE", raising=False)
    assert module.load_env_file(tmp_path / "absent.env") == 0
    assert "DEMO_PROBE" not in os.environ


def test_the_file_fills_the_environment(module, tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_PROBE", raising=False)
    path = tmp_path / ".env"
    path.write_text("# a comment\nDEMO_PROBE=from-file\n", encoding="utf-8")
    assert module.load_env_file(path) == 1
    assert os.environ["DEMO_PROBE"] == "from-file"


def test_an_exported_variable_wins_over_the_file(module, tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_PROBE", "from-shell")
    path = tmp_path / ".env"
    path.write_text("DEMO_PROBE=from-file\n", encoding="utf-8")
    module.load_env_file(path)
    assert os.environ["DEMO_PROBE"] == "from-shell"


def test_quotes_and_blank_lines_are_handled(module, tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_PROBE", raising=False)
    path = tmp_path / ".env"
    path.write_text("\n\nDEMO_PROBE=\"quoted value\"\nnot a setting\n", encoding="utf-8")
    module.load_env_file(path)
    assert os.environ["DEMO_PROBE"] == "quoted value"


def test_the_file_is_read_with_its_byte_order_mark_stripped(module, tmp_path, monkeypatch):
    monkeypatch.delenv("DEMO_PROBE", raising=False)
    path = tmp_path / ".env"
    path.write_bytes("DEMO_PROBE=from-file\n".encode("utf-8-sig"))
    module.load_env_file(path)
    assert os.environ["DEMO_PROBE"] == "from-file"
