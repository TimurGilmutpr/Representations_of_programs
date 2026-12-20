import json
import subprocess

from pathlib import Path

import networkx as nx

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..configs.clang import ClangConfig
from ..utils.llvm import load_module


class ASTMethod(RepresentationMethod[nx.DiGraph]):

    def __init__(
        self,
        config: ClangConfig,
        match_llvm_functions: bool = True
    ):

        self.config = config
        self.match_llvm_functions = match_llvm_functions

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="ast",
            input_formats=(".c", ".cpp", ".cc", ".cxx", ".c++"),
            output_format="graph",
            output_type=nx.DiGraph
        )

    def supports(self, sample: ProgramSample) -> bool:

        source = sample.source_path

        if (
            source is None
            or source.suffix.lower() not in self.spec.input_formats
            or not source.is_file()
        ):
            return False

        if self.match_llvm_functions:

            path = sample.ir_path

            return (
                path is not None
                and path.suffix.lower() in {".ll", ".bc"}
                and path.is_file()
            )

        return True

    def transform(self, sample: ProgramSample) -> nx.DiGraph:

        if not self.supports(sample):
            raise ValueError("Incompatible AST input")

        return self.extract_ast_graph(sample)

    def extract_ast_graph(
        self,
        sample: ProgramSample
    ) -> nx.DiGraph:

        # 1. Получаем исходный файл

        source = sample.source_path.resolve()

        function_names = None

        # 2. При необходимости получаем имена функций LLVM

        if self.match_llvm_functions:

            with load_module(sample.ir_path) as module:

                function_names = {
                    func.name
                    for func in module.functions
                    if not func.is_declaration
                }

        # 3. Выбираем компилятор

        compiler = (
            self.config.clang
            if source.suffix == ".c"
            else self.config.clang_cpp
        )

        if isinstance(compiler, Path):
            compiler = compiler.expanduser().resolve()

        cwd = (
            self.config.working_directory.resolve()
            if self.config.working_directory is not None
            else source.parent
        )

        # 4. Получаем AST в формате JSON

        result = subprocess.run(
            [
                str(compiler),
                *sample.compiler_args,
                "-Xclang", "-ast-dump=json",
                "-fsyntax-only",
                str(source)
            ],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=self.config.timeout
        )

        ast = json.loads(result.stdout)

        # 5. Инициализируем граф AST

        graph = nx.DiGraph()

        graph.graph["graph_type"] = "AST"
        graph.graph["source"] = str(source)
        graph.graph["llvm_filtered"] = self.match_llvm_functions

        graph.add_node(
            0,
            node_type="ModuleRoot"
        )

        matched_functions = set()

        function_kinds = {
            "FunctionDecl",
            "CXXMethodDecl",
            "CXXConstructorDecl",
            "CXXDestructorDecl",
            "CXXConversionDecl"
        }

        # 6. Рекурсивное построение дерева

        def visit(node, parent, position):

            if not node.get("kind"):
                return

            node_id = graph.number_of_nodes()

            graph.add_node(
                node_id,
                node_type=node["kind"],
                name=node.get("name", ""),
                opcode=node.get("opcode", ""),
                value=node.get("value", ""),
                cast_kind=node.get("castKind", ""),
                value_type=node.get(
                    "type", {}
                ).get("qualType", "")
            )

            graph.add_edge(
                parent,
                node_id,
                edge_type="ast",
                position=position
            )

            for i, child in enumerate(
                node.get("inner", [])
            ):

                visit(child, node_id, i)

        # 7. Выбираем необходимые определения функций

        stack = [ast]

        while stack:

            node = stack.pop()

            name = node.get(
                "mangledName",
                node.get("name")
            )

            has_body = any(
                child.get("kind") in (
                    "CompoundStmt",
                    "CXXTryStmt"
                )
                for child in node.get("inner", [])
            )

            matches = (
                function_names is None
                or name in function_names
            )

            if (
                node.get("kind") in function_kinds
                and name
                and matches
                and name not in matched_functions
                and has_body
            ):

                visit(
                    node,
                    0,
                    len(matched_functions)
                )

                matched_functions.add(name)

            stack.extend(
                reversed(node.get("inner", []))
            )

        # 8. Сохраняем информацию о сопоставлении

        graph.graph["matched_functions"] = sorted(
            matched_functions
        )

        graph.graph["unmatched_functions"] = (
            sorted(function_names - matched_functions)
            if function_names is not None
            else []
        )

        if not matched_functions:
            raise ValueError(
                f"No matching AST functions: {source}"
            )

        return graph