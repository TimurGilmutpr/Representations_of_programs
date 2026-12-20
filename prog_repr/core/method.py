from abc import ABC, abstractmethod
from typing import Generic, TypeVar
from .sample import ProgramSample
from .specification import RepresentationSpec


T = TypeVar("T")


class RepresentationMethod(ABC, Generic[T]):

    @property
    @abstractmethod
    def spec(self) -> RepresentationSpec:
        pass

    @abstractmethod
    def supports(self, sample: ProgramSample) -> bool:
        pass

    @abstractmethod
    def transform(self, sample: ProgramSample) -> T:
        pass