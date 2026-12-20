from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .base import Config


@dataclass(frozen=True, kw_only=True)
class IR2VecConfig(Config):

    binary: Path
    mode: Literal["sym", "fa"] = "sym"
    dimension: int = 300

    def __post_init__(self):

        super().__post_init__()

        if self.mode not in {"sym", "fa"}:
            raise ValueError("Invalid IR2Vec mode")

        if self.dimension not in {75, 100, 300}:
            raise ValueError("Invalid IR2Vec dimension")