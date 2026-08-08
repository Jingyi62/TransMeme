"""Small dependency-free loader for local ``.env`` configuration files."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def load_env_file(path: str | Path, *, override: bool = False) -> dict[str, str]:
    """Load a dotenv-style file without printing or returning secret metadata.

    Supported forms are ``NAME=value`` and ``export NAME=value``. Shell
    command substitution and variable expansion are deliberately not run.
    """
    env_path = Path(path).expanduser()
    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"Invalid .env assignment at {env_path}:{line_number}")
        name, raw_value = line.split("=", 1)
        name = name.strip()
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"Invalid .env variable name at {env_path}:{line_number}")
        try:
            tokens = shlex.split(raw_value, comments=False, posix=True)
        except ValueError as exc:
            raise ValueError(f"Invalid .env value at {env_path}:{line_number}") from exc
        if len(tokens) > 1 and raw_value.lstrip().startswith(("'", '"')):
            raise ValueError(
                f"Invalid quoted .env value at {env_path}:{line_number}"
            )
        value = " ".join(tokens) if tokens else ""
        values[name] = value
        if override or name not in os.environ:
            os.environ[name] = value
    return values
