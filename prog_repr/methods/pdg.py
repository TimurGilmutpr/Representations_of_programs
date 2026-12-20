from pathlib import Path

import networkx as nx
from llvmlite import binding as llvm

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module
from .dfg import DFGMethod
from .cfg import CFGMethod

class PDGMethod(RepresentationMethod[nx.MultiDiGraph]):
    def __init__(self):
        self.dfg_method = DFGMethod()
        self.cfg_method = CFGMethod()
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

    def extract_pdg_graph(self, path):
        """
        Строит граф программных зависимостей (PDG) как объединение
        DFG (data-зависимости) и control-зависимостей, вычисленных
        по постдоминаторам CFG.

        Контрольные зависимости переносятся на уровень инструкций:
        последняя инструкция управляющего блока → все инструкции
        зависимых блоков.

        :param path: путь к LLVM IR
        :return: ``networkx.MultiDiGraph`` (PDG).
        """
        cfg = self.cfg_method.extract_cfg_graph(path)
        pdg = self.dfg_method.extract_dfg_graph(path)

        pdg.graph["graph_type"] = "PDG"
        pdg.graph["skipped_control_functions"] = []
        pdg.graph["unreachable_blocks"] = 0

        # 1. Сопоставление базовых блоков
        # с вершинами инструкций DFG

        block_instructions = {}

        for node, data in pdg.nodes(data=True):

            if data["node_type"] != "instruction":
                continue

            block_id = (
                data["function"],
                data["block_index"]
            )

            block_instructions.setdefault(
                block_id, []
            ).append(node)

        # Сортируем инструкции внутри каждого блока

        for nodes in block_instructions.values():

            nodes.sort(
                key=lambda n: pdg.nodes[n]["instruction_index"]
            )

        # 2. Группируем базовые блоки по функциям

        functions = {}

        for node, data in cfg.nodes(data=True):

            functions.setdefault(
                data["function"], []
            ).append(node)

        # 3. Вычисляем зависимости по управлению

        for func_name, blocks in functions.items():

            # Кратность CFG-рёбер для постдоминаторов
            # не имеет значения

            func_cfg = nx.DiGraph(
                cfg.subgraph(blocks)
            )

            entry = (func_name, 0)

            reachable = nx.descendants(
                func_cfg, entry
            ) | {entry}

            pdg.graph["unreachable_blocks"] += (
                len(func_cfg) - len(reachable)
            )

            func_cfg = func_cfg.subgraph(
                reachable
            ).copy()

            # 4. Находим выходные блоки

            exit_blocks = [
                node
                for node in func_cfg.nodes
                if func_cfg.out_degree(node) == 0
            ]

            # Создаём единую виртуальную вершину выхода

            virtual_exit = object()

            func_cfg.add_node(virtual_exit)

            for node in exit_blocks:

                func_cfg.add_edge(
                    node, virtual_exit
                )

            # 5. Строим дерево постдоминаторов

            reversed_cfg = func_cfg.reverse(copy=False)

            postdom = nx.immediate_dominators(
                reversed_cfg,
                virtual_exit
            )

            # Проверяем наличие пути к выходу
            # из каждого достижимого блока

            if any(node not in postdom for node in reachable):

                pdg.graph["skipped_control_functions"].append(
                    func_name
                )

                continue

            # 6. Получаем зависимости между блоками

            control_dependencies = set()

            for src, dst in func_cfg.edges:

                if dst is virtual_exit:
                    continue

                stop = postdom[src]
                runner = dst

                while runner != stop:

                    control_dependencies.add(
                        (src, runner)
                    )

                    runner = postdom[runner]

            # 7. Переносим зависимости с уровня
            # базовых блоков на уровень инструкций

            for controller, dependent in control_dependencies:

                # Последняя инструкция управляющего блока

                controller_inst = (
                    block_instructions[controller][-1]
                )

                for dependent_inst in block_instructions[dependent]:

                    pdg.add_edge(
                        controller_inst,
                        dependent_inst,
                        edge_type="control_dependence"
                    )

        return pdg
