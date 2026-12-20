import networkx as nx
from llvmlite import binding as llvm
from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module


class ProGraMLMethod(RepresentationMethod[nx.MultiDiGraph]):

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="programl_like",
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

        return self.extract_programl_graph(sample.ir_path)

    def extract_programl_graph(self, path):
        """
        Строит граф, вдохновлённый ProGraML: вершины трёх типов
        (``instruction``, ``variable``, ``constant``), рёбра типов
        ``control``, ``data``, ``call``.

        Учитываются:
          * аргументы функций и SSA-значения как ``variable``;
          * аргументы-константы как ``constant``;
          * переходы внутри базового блока и между блоками;
          * def-use (``data``/``use``) и дефиниции (``data``/``definition``);
          * вызовы и возвраты (``call``/``call`` и ``call``/``return``);
          * неразрешённые вызовы (внешние) помечаются
            ``external``-вершинами и счётчиком ``unresolved_calls``.

        :param path: путь к LLVM IR
        :return: ``networkx.MultiDiGraph``.
        """
        graph = nx.MultiDiGraph()

        graph.graph["graph_type"] = "ProGraML-like"
        graph.graph["unresolved_calls"] = 0

        with load_module(path) as module:

            inst_ids = {}
            value_ids = {}
            block_entries = {}
            function_entries = {}
            function_returns = {}
            instructions = []

            # 1. Создание вершин

            for func in module.functions:

                if func.is_declaration:
                    continue

                function_returns[func.name] = []

                # Аргументы функций

                for i, arg in enumerate(func.arguments):

                    node = (func.name, "arg", i)
                    value_ids[arg] = node

                    graph.add_node(
                        node,
                        node_type="variable",
                        value_type=str(arg.type),
                        function=func.name
                    )

                # Инструкции

                for bi, block in enumerate(func.blocks):

                    block_insts = list(block.instructions)

                    for ii, inst in enumerate(block_insts):

                        node = (func.name, "inst", bi, ii)

                        inst_ids[inst] = node

                        instructions.append((inst, node))

                        graph.add_node(
                            node,
                            node_type="instruction",
                            opcode=inst.opcode,
                            function=func.name,
                            block_index=bi,
                            instruction_index=ii,
                            ir=str(inst)
                        )

                        if ii == 0:

                            block_entries[block] = node

                            if bi == 0:
                                function_entries[func.name] = node

                        if inst.opcode == "ret":
                            function_returns[func.name].append(node)

                        # SSA-значение, создаваемое инструкцией

                        if inst.type.type_kind != llvm.TypeKind.void:

                            value_node = (
                                func.name, "value", bi, ii
                            )

                            value_ids[inst] = value_node

                            graph.add_node(
                                value_node,
                                node_type="variable",
                                value_type=str(inst.type),
                                function=func.name
                            )

                            graph.add_edge(
                                node,
                                value_node,
                                edge_type="data",
                                relation="definition",
                                position=0
                            )

                    # Control flow внутри базового блока

                    for src, dst in zip(
                        block_insts,
                        block_insts[1:]
                    ):

                        graph.add_edge(
                            inst_ids[src],
                            inst_ids[dst],
                            edge_type="control",
                            position=0
                        )

            # 2. Связи между базовыми блоками,
            # операндами и функциями

            for inst, node in instructions:

                operands = list(inst.operands)

                is_call = inst.opcode in (
                    "call", "invoke", "callbr"
                )

                direct_callee = None

                if is_call and operands:

                    candidate = operands[-1]

                    if candidate.value_kind == llvm.ValueKind.function:
                        direct_callee = candidate

                # Control flow между базовыми блоками

                successors = [
                    operand
                    for operand in operands
                    if operand.value_kind == llvm.ValueKind.basic_block
                ]

                # В llvmlite операнды условного br
                # расположены как condition, false, true

                if inst.opcode == "br" and len(successors) == 2:
                    successors.reverse()

                for position, successor in enumerate(successors):

                    graph.add_edge(
                        node,
                        block_entries[successor],
                        edge_type="control",
                        position=position
                    )

                # Data flow

                for position, operand in enumerate(operands):

                    if operand.value_kind == llvm.ValueKind.basic_block:
                        continue

                    if operand.value_kind == llvm.ValueKind.metadata_as_value:
                        continue

                    if direct_callee is not None and position == len(
                            operands) - 1:
                        continue

                    if operand in value_ids:

                        src = value_ids[operand]

                    elif operand.is_constant:

                        src = (
                            "constant",
                            str(operand.type),
                            str(operand).strip()
                        )

                        graph.add_node(
                            src,
                            node_type="constant",
                            value_type=str(operand.type),
                            text=str(operand).strip()
                        )

                    else:
                        continue

                    graph.add_edge(
                        src,
                        node,
                        edge_type="data",
                        relation="use",
                        position=position
                    )

                # 3. Call flow

                if not is_call:
                    continue

                if direct_callee is None:

                    graph.graph["unresolved_calls"] += 1
                    continue

                callee = direct_callee.name

                if callee in function_entries:

                    graph.add_edge(
                        node,
                        function_entries[callee],
                        edge_type="call",
                        relation="call",
                        position=0
                    )

                    for return_node in function_returns[callee]:

                        graph.add_edge(
                            return_node,
                            node,
                            edge_type="call",
                            relation="return",
                            position=0
                        )

                else:

                    external_node = ("external", callee)

                    graph.add_node(
                        external_node,
                        node_type="external",
                        function=callee
                    )

                    graph.add_edge(
                        node,
                        external_node,
                        edge_type="call",
                        relation="external_call",
                        position=0
                    )

        return graph

    