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