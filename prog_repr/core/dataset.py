from collections.abc import Iterable, Iterator
from .sample import ProgramSample

class Dataset:

    def __init__(self, samples: Iterable[ProgramSample]):
        self.samples = tuple(samples)

    def __iter__(self) -> Iterator[ProgramSample]:
        return iter(self.samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> ProgramSample:
        return self.samples[index]