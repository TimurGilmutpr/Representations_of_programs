from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProgramSample:

    id: str
    ir_path: Path | None = None
    source_path: Path | None = None
    compiler_args: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)