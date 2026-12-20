from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Config:

    timeout: float = 300.0

    def __post_init__(self):

        if self.timeout <= 0:
            raise ValueError("Timeout must be positive")