import random

from itertools import combinations

import networkx as nx

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from .ast import ASTMethod


PathContext = tuple[str, tuple[str, ...], str]


class Code2VecContextsMethod(
    RepresentationMethod[list[PathContext]]
):

    def __init__(
        self,
        ast_method: ASTMethod,
        max_contexts: int = 200,
        max_length: int = 8,
        max_width: int = 2,
        seed: int = 42
    ):

        if max_contexts <= 0:
            raise ValueError("max_contexts must be positive")

        if max_length <= 0:
            raise ValueError("max_length must be positive")

        if max_width < 0:
            raise ValueError("max_width must be non-negative")

        self.ast_method = ast_method
        self.max_contexts = max_contexts
        self.max_length = max_length
        self.max_width = max_width
        self.seed = seed

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="code2vec_contexts",
            input_formats=self.ast_method.spec.input_formats,
            output_format="path_contexts",
            output_type=list
        )

    def supports(self, sample: ProgramSample) -> bool:

        return self.ast_method.supports(sample)

    def transform(
        self,
        sample: ProgramSample
    ) -> list[PathContext]:

        if not self.supports(sample):
            raise ValueError("Incompatible Code2Vec input")

        graph = self.ast_method.transform(sample)

        return self.transform_graph(graph)

    def transform_graph(
        self,
        graph: nx.DiGraph
    ) -> list[PathContext]:

        if (
            not isinstance(graph, nx.DiGraph)
            or graph.is_multigraph()
            or 0 not in graph
            or graph.nodes[0].get("node_type") != "ModuleRoot"
            or graph.in_degree(0) != 0
            or not nx.is_arborescence(graph)
        ):
            raise ValueError("Incompatible AST structure")

        return self.extract_code2vec_contexts(
            graph,
            max_contexts=self.max_contexts,
            max_length=self.max_length,
            max_width=self.max_width,
            seed=self.seed
        )

    @staticmethod
    def _token(G, node):
        return G.nodes[node]["node_type"]

    @staticmethod
    def _node_label(G, node):

        data = G.nodes[node]

        kind = data["node_type"]
        opcode = data.get("opcode", "")

        return f"{kind}:{opcode}" if opcode else kind

    def extract_code2vec_contexts(self, G, max_contexts=200, max_length=8, max_width=2, seed=42):
        """
        Извлекает контексты путей в стиле code2vec из AST-графа ``G``.

        Для каждой функции (поддерева ModuleRoot) рассматриваются пары
        листьев; для каждой пары находится ближайший общий предок (LCA),
        и если длина пути и «ширина» (разница позиций детей LCA) в
        пределах ограничений, формируется контекст
        ``(token(start), ast_path, token(end))``, где ``ast_path`` —
        кортеж меток узлов с указанием направления (``↑``/``↓``).

        :param G: AST-граф (``networkx.DiGraph`` с ``ModuleRoot`` в 0)
        :param max_contexts: максимум контекстов на граф
        :param max_length: максимальная длина пути
        :param max_width: максимальная «ширина» пути (разница позиций)
        :param seed: зерно ГПСЧ для воспроизводимой выборки пар
        :return: список кортежей-контекстов.
        """
        rng = random.Random(seed)

        contexts = []

        parent = {
            dst: src
            for src, dst in G.edges()
        }

        # Обрабатываем каждую функцию отдельно.
        # Вершина 0 — наш ModuleRoot.

        for root in G.successors(0):

            function_nodes = nx.descendants(G, root) | {root}

            leaves = sorted(
                n for n in function_nodes
                if G.out_degree(n) == 0
            )

            if len(leaves) < 2:
                continue

            # Запоминаем пути от листьев к предкам

            ancestors = {}

            for leaf in leaves:

                chain = [leaf]
                current = leaf

                while current != root and len(chain) <= max_length:

                    current = parent[current]
                    chain.append(current)

                ancestors[leaf] = chain

            # Ограничиваем число проверяемых пар

            total_pairs = len(leaves) * (len(leaves) - 1) // 2

            if total_pairs <= 5000:

                pairs = list(combinations(leaves, 2))
                rng.shuffle(pairs)

            else:

                pairs = {
                    tuple(sorted(rng.sample(leaves, 2)))
                    for _ in range(5000)
                }

                pairs = sorted(pairs)
                rng.shuffle(pairs)

            function_contexts = []

            for start, end in pairs:

                a = ancestors[start]
                b = ancestors[end]

                b_positions = {
                    node: i
                    for i, node in enumerate(b)
                }

                # Находим ближайшего общего предка

                lca = next(
                    (node for node in a if node in b_positions),
                    None
                )

                if lca is None:
                    continue

                ia = a.index(lca)
                ib = b_positions[lca]

                if ia + ib > max_length:
                    continue

                if ia == 0 or ib == 0:
                    continue

                # Проверяем ширину пути

                left_pos = G.edges[lca, a[ia - 1]].get(
                    "position", 0
                )

                right_pos = G.edges[lca, b[ib - 1]].get(
                    "position", 0
                )

                if abs(left_pos - right_pos) > max_width:
                    continue

                # Кодируем направление пути

                up = tuple(
                    self._node_label(G, n) + "↑"
                    for n in a[:ia]
                )

                down = tuple(
                    "↓" + self._node_label(G, n)
                    for n in reversed(b[:ib])
                )

                ast_path = (
                    up + (self._node_label(G, lca),) + down
                )

                context = (
                    self._token(G, start),
                    ast_path,
                    self._token(G, end)
                )

                function_contexts.append(context)

                if len(function_contexts) >= max_contexts:
                    break

            contexts.extend(function_contexts)

        if len(contexts) > max_contexts:

            contexts = rng.sample(
                contexts,
                max_contexts
            )

        return contexts