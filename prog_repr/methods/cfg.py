from pathlib import Path
from collections import Counter

import networkx as nx
from llvmlite import binding as llvm

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..utils.llvm import load_module
from ..core.specification import RepresentationSpec

class CFGMethod(RepresentationMethod[nx.MultiDiGraph]):

    def supports(self, sample: ProgramSample) -> bool:

        path = sample.ir_path

        return (
            path is not None
            and path.suffix.lower() in self.spec.input_formats
            and path.is_file()
        )

    def transform(self, sample: ProgramSample) -> nx.MultiDiGraph:

        if not self.supports(sample):
            raise ValueError(
                "CFG requires a valid LLVM IR or bitcode file"
            )

        return self.extract_cfg_graph(sample.ir_path)
    
    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="cfg",
            input_formats=(".ll", ".bc"),
            output_format="graph",
            output_type=nx.MultiDiGraph
        )
    
    def extract_cfg_graph(self, path: Path) -> nx.MultiDiGraph:
        
        """
        Строит CFG в виде ``networkx.MultiDiGraph``.

        Вершины — базовые блоки (ключ ``(func_name, block_index)``),
        рёбра — переходы между блоками. Для каждой вершины сохраняются
        атрибуты: список опкодов, счётчики, терминатор, признак входа/
        выхода, степени захода/исхода.

        :param path: путь к LLVM IR
        :return: ``networkx.MultiDiGraph``.
        """
        graph = nx.MultiDiGraph()

        with load_module(path) as module:

            for func in module.functions:

                if func.is_declaration:
                    continue

                blocks = list(func.blocks)

                block_ids = {
                    block: (func.name, i)
                    for i, block in enumerate(blocks)
                }

                # создаю вершины

                for i, block in enumerate(blocks):

                    instructions = list(block.instructions)

                    opcodes = [
                        inst.opcode
                        for inst in instructions
                    ]

                    graph.add_node(
                        block_ids[block],

                        function=func.name,
                        block_index=i,
                        block_name=block.name,

                        opcodes=opcodes,
                        instruction_count=len(instructions),
                        opcode_counts=dict(Counter(opcodes)),

                        terminator=instructions[-1].opcode,
                        is_entry=(i == 0)
                    )

                # создание рёбер

                for block in blocks:

                    terminator = list(block.instructions)[-1]

                    for operand in terminator.operands:

                        if operand.value_kind == llvm.ValueKind.basic_block:

                            graph.add_edge(
                                block_ids[block],
                                block_ids[operand],
                                edge_type="control_flow",
                                terminator=terminator.opcode
                            )

        # дополнительные атрибуты

        for node in graph.nodes:

            graph.nodes[node]["in_degree"] = graph.in_degree(node)

            graph.nodes[node]["out_degree"] = graph.out_degree(node)

            graph.nodes[node]["is_exit"] = (
                graph.out_degree(node) == 0
            )

        return graph


class CFGFeaturesMethod(
    RepresentationMethod[dict[str, int | float]]
):

    def __init__(self, cfg_method: CFGMethod | None = None):

        self.cfg_method = (
            cfg_method
            if cfg_method is not None
            else CFGMethod()
        )

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="cfg_features",
            input_formats=self.cfg_method.spec.input_formats,
            output_format="features",
            output_type=dict
        )

    def supports(self, sample: ProgramSample) -> bool:

        return self.cfg_method.supports(sample)

    def transform(
        self,
        sample: ProgramSample
    ) -> dict[str, int | float]:

        graph = self.cfg_method.transform(sample)

        return self.transform_graph(graph)

    def transform_graph(
        self,
        graph: nx.MultiDiGraph
    ) -> dict[str, int | float]:

        functions = set()

        nodes = graph.number_of_nodes()
        edges = graph.number_of_edges()

        total_instructions = 0

        conditional_branches = 0
        unconditional_branches = 0
        switches = 0
        returns = 0
        cyclomatic = 0

        for node, data in graph.nodes(data=True):

            functions.add(data["function"])

            total_instructions += data["instruction_count"]

            terminator = data["terminator"]

            n_successors = graph.out_degree(node)

            cyclomatic += max(0, n_successors - 1)

            if terminator == "br":

                if n_successors == 2:
                    conditional_branches += 1

                elif n_successors == 1:
                    unconditional_branches += 1

            elif terminator == "switch":
                switches += 1

            elif terminator == "ret":
                returns += 1

        functions_count = len(functions)

        cyclomatic += functions_count

        return {
            "functions": functions_count,
            "cfg_nodes": nodes,
            "cfg_edges": edges,
            "cyclomatic": cyclomatic,
            "instructions": total_instructions,
            "conditional_branches": conditional_branches,
            "unconditional_branches": unconditional_branches,
            "switches": switches,
            "returns": returns,
            "edges_per_node": edges / nodes if nodes else 0.0,
            "instructions_per_block": (
                total_instructions / nodes if nodes else 0.0
            ),
            "blocks_per_function": (
                nodes / functions_count if functions_count else 0.0
            )
        }