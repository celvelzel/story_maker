"""Read the repository's own environment file into the process.

The platform reads the process environment.  A developer who keeps the
settings in the repository's ``.env`` would otherwise have to export
them by hand before every run, and the API service, the demo and the
live observation would each need their own copy of the reader.  This
module is that one copy.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

#: The name of the repository's environment file.
ENV_FILE_NAME = ".env"


def project_env_file() -> Path:
    """Return the environment file of the repository.

    The path is derived from this file, so it is the same one whatever
    the working directory of the caller happens to be.
    """
    return Path(__file__).resolve().parents[2] / ENV_FILE_NAME


def load_env_file(path: Optional[Path] = None) -> int:
    """Put the settings of the environment file into the process environment.

    The process environment wins: an exported variable is a deliberate
    override of the file.  A malformed line is skipped rather than
    stopping the caller.  Returns how many variables were taken from
    the file.
    """
    target = Path(path) if path is not None else project_env_file()
    if not target.exists():
        return 0
    loaded = 0
    for line in target.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        name = name.strip()
        value = value.strip().strip("'").strip('"')
        if not name or name in os.environ:
            continue
        os.environ[name] = value
        loaded += 1
    return loaded
