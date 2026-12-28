"""The repository's environment file is read in one place.

The service, the demo and the live observation all need the developer's
settings, and each of them used to have to be told about them by hand.
There is one reader now, and the process environment still wins over
the file.
"""
from __future__ import annotations

import os
from pathlib import Path

from apps.api.main import create_app, model_is_live
from src.utils.env_file import load_env_file, project_env_file


def _write_env(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def _isolate(monkeypatch, *names: str) -> None:
    """Make the names absent now, and absent again after the test.

    ``monkeypatch.delenv`` only records a rollback when the variable is
    there, so a variable that is absent would survive a later write.
    Setting it first and deleting it afterwards keeps the rollback.
    """
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_the_settings_of_the_file_reach_the_process(monkeypatch, tmp_path):
    _isolate(monkeypatch, "STORYWEAVER_TEST_HOST")
    env = _write_env(tmp_path / ".env", "STORYWEAVER_TEST_HOST=127.0.0.1\n")
    assert load_env_file(env) == 1
    assert os.environ["STORYWEAVER_TEST_HOST"] == "127.0.0.1"


def test_an_exported_variable_wins_over_the_file(monkeypatch, tmp_path):
    monkeypatch.setenv("STORYWEAVER_TEST_HOST", "exported")
    env = _write_env(tmp_path / ".env", "STORYWEAVER_TEST_HOST=from-the-file\n")
    assert load_env_file(env) == 0
    assert os.environ["STORYWEAVER_TEST_HOST"] == "exported"


def test_a_malformed_line_is_skipped_rather_than_fatal(monkeypatch, tmp_path):
    _isolate(monkeypatch, "STORYWEAVER_TEST_HOST")
    env = _write_env(
        tmp_path / ".env",
        "# a comment\n\nnot a setting\nSTORYWEAVER_TEST_HOST=ok\n",
    )
    assert load_env_file(env) == 1
    assert os.environ["STORYWEAVER_TEST_HOST"] == "ok"


def test_quotes_and_blank_lines_are_handled(monkeypatch, tmp_path):
    _isolate(monkeypatch, "STORYWEAVER_TEST_HOST")
    env = _write_env(
        tmp_path / ".env",
        "\n\nSTORYWEAVER_TEST_HOST=\"quoted value\"\nnot a setting\n",
    )
    load_env_file(env)
    assert os.environ["STORYWEAVER_TEST_HOST"] == "quoted value"


def test_the_file_is_read_with_its_byte_order_mark_stripped(monkeypatch, tmp_path):
    _isolate(monkeypatch, "STORYWEAVER_TEST_HOST")
    path = tmp_path / ".env"
    path.write_bytes("STORYWEAVER_TEST_HOST=from-file\n".encode("utf-8-sig"))
    load_env_file(path)
    assert os.environ["STORYWEAVER_TEST_HOST"] == "from-file"


def test_a_missing_file_is_not_an_error(tmp_path):
    assert load_env_file(tmp_path / "absent.env") == 0


def test_the_environment_file_of_the_repository_is_found():
    # The path comes from the module, so it does not depend on the
    # working directory of the caller.
    assert project_env_file().name == ".env"
    assert (project_env_file().parent / "src" / "utils" / "env_file.py").exists()


def test_the_service_reads_the_file_it_is_given(monkeypatch, tmp_path):
    """A service that is given the file picks up the provider in it."""
    _isolate(monkeypatch, "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")
    env = _write_env(
        tmp_path / ".env",
        "OPENAI_API_KEY=local-key\nOPENAI_BASE_URL=http://127.0.0.1:1/v1\nOPENAI_MODEL=local-model\n",
    )
    app = create_app(env_file=env)
    assert model_is_live(app.state.model)
    assert os.environ["OPENAI_MODEL"] == "local-model"


def test_a_service_without_the_file_stays_offline(monkeypatch):
    _isolate(monkeypatch, "OPENAI_API_KEY")
    app = create_app()
    assert not model_is_live(app.state.model)
