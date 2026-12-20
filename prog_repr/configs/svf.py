from dataclasses import dataclass
from pathlib import Path

from .base import Config


@dataclass(frozen=True, kw_only=True)
class SVFConfig(Config):

    wpa: Path
    svf_ex: Path | None = None
    extapi: Path | None = None
    llvm_as: str | Path = "llvm-as"