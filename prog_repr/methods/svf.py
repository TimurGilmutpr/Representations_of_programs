from typing import Literal

import networkx as nx

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.svf import SVFTool


GraphType = Literal["icfg", "call_graph", "svfg", "vfg"]


class SVFGraphMethod(RepresentationMethod[nx.MultiDiGraph]):

    def __init__(
        self,
        tool: SVFTool,
        graph_type: GraphType
    ):

        if graph_type not in {"icfg", "call_graph", "svfg", "vfg"}:
            raise ValueError(f"Unknown graph type: {graph_type}")

        self.tool = tool
        self.graph_type = graph_type

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name=self.graph_type,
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

        if self.graph_type == "vfg":

            graph = self.tool.extract_vfg_graph(sample.ir_path)

        else:

            graphs = self.tool.extract_svf_graphs(sample.ir_path)

            keys = {
                "icfg": "icfg_graph",
                "call_graph": "call_graph",
                "svfg": "svfg_graph"
            }

            graph = graphs[keys[self.graph_type]]

        self.spec.validate_output(graph)

        return graph


class ICFGMethod(SVFGraphMethod):

    def __init__(self, tool: SVFTool):
        super().__init__(tool, "icfg")


class CallGraphMethod(SVFGraphMethod):

    def __init__(self, tool: SVFTool):
        super().__init__(tool, "call_graph")


class SVFGMethod(SVFGraphMethod):

    def __init__(self, tool: SVFTool):
        super().__init__(tool, "svfg")


class VFGMethod(SVFGraphMethod):

    def __init__(self, tool: SVFTool):
        super().__init__(tool, "vfg")