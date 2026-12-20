from pathlib import Path

import pandas as pd

from ..core.sample import ProgramSample
from ..core.dataset import Dataset


def load_csv_dataset(
    csv_path: str | Path,
    ir_column: str | None = "path",
    source_column: str | None = None,
    id_column: str | None = None,
    base_dir: str | Path | None = None
) -> Dataset:

    csv_path = Path(csv_path).resolve()

    if base_dir is None:
        base_dir = csv_path.parent
    else:
        base_dir = Path(base_dir).resolve()

    df = pd.read_csv(
        csv_path,
        dtype={id_column: str} if id_column else None
    )

    mapped_columns = {
        column
        for column in (ir_column, source_column, id_column)
        if column is not None
    }

    missing_columns = mapped_columns - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    def resolve_path(value):

        if pd.isna(value):
            return None

        return (base_dir / Path(value)).resolve()

    samples = []

    for i, row in enumerate(df.to_dict("records")):

        sample = ProgramSample(
            id=str(row[id_column]) if id_column else str(i),

            ir_path=resolve_path(row[ir_column])
            if ir_column else None,

            source_path=resolve_path(row[source_column])
            if source_column else None,

            metadata={
                key: value
                for key, value in row.items()
                if key not in mapped_columns
            }
        )

        samples.append(sample)

    return Dataset(samples)