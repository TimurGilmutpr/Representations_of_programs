from pathlib import Path

import networkx as nx
from llvmlite import binding as llvm

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module


class PDGMethod(RepresentationMethod[nx.MultiDiGraph]):

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="pdg",
            input_formats=(".ll", ".bc"),
            output_format="graph",
            output_type=nx.MultiDiGraph
        )

    def supports(self, sample: ProgramSample) -> bool:

        path = sample.ir_path

        return (
            path is not None
            and path.suffix.lower() in self.spec.input_formats
            and path.is_file()
        )

    def transform(self, sample: ProgramSample) -> nx.MultiDiGraph:

        if not self.supports(sample):
            raise ValueError("LLVM IR is required")

        return self.extract_pdg_graph(sample.ir_path)