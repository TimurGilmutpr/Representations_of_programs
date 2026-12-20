from abc import abstractmethod
from typing import Self, TypeVar

from .method import RepresentationMethod
from .dataset import Dataset


T = TypeVar("T")


class FittableRepresentationMethod(RepresentationMethod[T]):

    @abstractmethod
    def fit(self, dataset: Dataset) -> Self:
        pass