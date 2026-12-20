from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RepresentationSpec:

    name: str
    input_formats: tuple[str, ...]
    output_format: str
    output_type: type
    shape: tuple[int, ...] | None = None

    def validate_output(self, result: Any) -> None:

        if not isinstance(result, self.output_type):
            raise TypeError(
                f"{self.name}: expected {self.output_type}, "
                f"got {type(result)}"
            )

        if self.shape is not None:

            actual_shape = getattr(result, "shape", None)

            if actual_shape != self.shape:
                raise ValueError(
                    f"{self.name}: expected shape {self.shape}, "
                    f"got {actual_shape}"
                )