from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from .sample import ProgramSample

T = TypeVar("T")

class RepresentationMethod(ABC, Generic[T]):

    @abstractmethod
    def supports(self, sample: ProgramSample) -> bool:
        pass

    @abstractmethod
    def transform(self, sample: ProgramSample) -> T:
        pass