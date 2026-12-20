import os
import subprocess
import tempfile

from pathlib import Path

import numpy as np

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..configs.ir2vec import IR2VecConfig


class IR2VecMethod(RepresentationMethod[np.ndarray]):

    def __init__(self, config: IR2VecConfig):

        self.config = config
        self.binary = config.binary.expanduser().resolve()

        if not self.binary.is_file():
            raise FileNotFoundError(self.binary)

        if not os.access(self.binary, os.X_OK):
            raise PermissionError(self.binary)

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name=f"ir2vec_{self.config.mode}",
            input_formats=(".ll", ".bc"),
            output_format="vector",
            output_type=np.ndarray,
            shape=(self.config.dimension,)
        )

    def supports(self, sample: ProgramSample) -> bool:

        path = sample.ir_path

        return (
            path is not None
            and path.suffix.lower() in self.spec.input_formats
            and path.is_file()
        )

    def transform(self, sample: ProgramSample) -> np.ndarray:

        if not self.supports(sample):
            raise ValueError("IR2Vec requires LLVM IR or bitcode")

        vector = self.extract_embedding(sample.ir_path)

        self.spec.validate_output(vector)

        return vector

    def extract_embedding(self, path: Path) -> np.ndarray:

        path = path.resolve()

        with tempfile.TemporaryDirectory() as tmpdir:

            output_path = Path(tmpdir) / "embedding.txt"

            command = [
                str(self.binary),
                f"-{self.config.mode}",
                "-dim", str(self.config.dimension),
                "-level", "p",
                "-o", str(output_path),
                str(path)
            ]

            subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.config.timeout
            )

            vector = np.loadtxt(
                output_path,
                dtype=np.float64
            )

            if not np.isfinite(vector).all():
                raise ValueError(
                    "IR2Vec returned non-finite values"
                )

            return vector