from dataclasses import dataclass
from pathlib import Path

from .base import Config


@dataclass(frozen=True, kw_only=True)
class ClangConfig(Config):

    clang: str | Path = "clang"
    clang_cpp: str | Path = "clang++"
    working_directory: Path | None = None