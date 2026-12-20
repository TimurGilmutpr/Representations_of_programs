from typing import Generic, TypeVar

import pandas as pd

from .dataset import Dataset
from .sample import ProgramSample
from .method import RepresentationMethod


T = TypeVar("T")


class Representation(Generic[T]):

    def __init__(
        self,
        method: RepresentationMethod[T],
        dataset: Dataset
    ):
        self.method = method
        self.dataset = dataset
        self.results: list[tuple[ProgramSample, T]] | None = None

    def build(self):

        self.results = None
        results = []

        for sample in self.dataset:

            if not self.method.supports(sample):
                raise ValueError(
                    f"Incompatible sample: {sample.id}"
                )

            result = self.method.transform(sample)

            self.method.spec.validate_output(result)

            results.append((sample, result))

        self.results = results

        return self

    def to_dataframe(self) -> pd.DataFrame:

        if self.results is None:
            raise RuntimeError("Call build() first")

        records = []

        for sample, result in self.results:

            records.append({
                "id": sample.id,
                "ir_path": sample.ir_path,
                "source_path": sample.source_path,
                "metadata": sample.metadata.copy(),
                "representation": result
            })

        return pd.DataFrame(
            records,
            columns=[
                "id",
                "ir_path",
                "source_path",
                "metadata",
                "representation"
            ]
        )