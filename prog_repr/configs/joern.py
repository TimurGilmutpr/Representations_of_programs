from dataclasses import dataclass
from pathlib import Path

from .base import Config


@dataclass(frozen=True, kw_only=True)
class JoernConfig(Config):

    parse: str | Path = "joern-parse"
    export: str | Path = "joern-export"
    language: str = "C"
    frontend_args: tuple[str, ...] = ()
    working_directory: Path | None = None