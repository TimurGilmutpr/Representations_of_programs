from pathlib import Path

import networkx as nx
from llvmlite import binding as llvm

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module


class DFGMethod(RepresentationMethod[nx.MultiDiGraph]):

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="dfg",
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

        return self.extract_dfg_graph(sample.ir_path)

    def extract_dfg_graph(self, path):
        
        """
        Строит граф зависимостей по данным (DFG) в виде MultiDiGraph.

        Вершины — аргументы функций (``(func_name, "arg", i)``) и
        инструкции (``(func_name, "inst", block_idx, inst_idx)``).
        Рёбра — def-use связи между SSA-значениями и их потребителями.

        :param path: путь к LLVM IR
        :return: ``networkx.MultiDiGraph``.
        """
        graph = nx.MultiDiGraph()

        with load_module(path) as module:

            for func in module.functions:

                if func.is_declaration:
                    continue

                value_ids = {}
                instructions = []

                # 1. Создание вершин аргументов

                for i, arg in enumerate(func.arguments):

                    node_id = (func.name, "arg", i)

                    value_ids[arg] = node_id

                    graph.add_node(
                        node_id,
                        node_type="argument",
                        function=func.name,
                        name=arg.name,
                        value_type=str(arg.type)
                    )

                # 2. Создание вершин инструкций

                for bi, block in enumerate(func.blocks):

                    for ii, inst in enumerate(block.instructions):

                        node_id = (
                            func.name, "inst", bi, ii
                        )

                        value_ids[inst] = node_id

                        instructions.append((inst, node_id))

                        graph.add_node(
                            node_id,
                            node_type="instruction",
                            function=func.name,
                            block_index=bi,
                            instruction_index=ii,
                            opcode=inst.opcode,
                            value_type=str(inst.type),
                            ir=str(inst)
                        )

                # 3. Построение def-use рёбер

                for inst, dst in instructions:

                    for i, operand in enumerate(inst.operands):

                        if operand in value_ids:

                            graph.add_edge(
                                value_ids[operand],
                                dst,
                                edge_type="def_use",
                                operand_index=i
                            )

        return graph
