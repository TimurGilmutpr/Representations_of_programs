import pandas as pd
import shutil
from pathlib import Path
from collections import Counter
from llvmlite import binding as llvm
from sklearn.feature_extraction.text import TfidfVectorizer
import subprocess
import tempfile
import numpy as np
import networkx as nx
import json
from tqdm.auto import tqdm
from networkx.drawing.nx_pydot import read_dot
import xml.etree.ElementTree as ET
import random
from itertools import combinations


def load_module(path):
    """
    Загружает и верифицирует LLVM-модуль из файла.

    Поддерживает два формата:
      * .bc — биткод (читается как байты через parse_bitcode);
      * любой другой суффикс — текстовый LLVM IR (``parse_assembly``).

    :param path: путь к файлу LLVM IR/биткода
    :return: верифицированный объект llvmlite.binding.ModuleRef;
             может использоваться как контекстный менеджер
             (with load_module(path) as module:).
    """
    path = Path(path)

    if path.suffix == ".bc":
        module = llvm.parse_bitcode(path.read_bytes())
    else:
        module = llvm.parse_assembly(path.read_text())

    module.verify()

    return module


class Representations:
    """
    Класс-агрегатор для извлечения признаков из LLVM IR / исходников.

    Экземпляр инициализируется путём к CSV-таблице с колонкой ``path``
    (пути к LLVM IR) и служит источником для построения различных
    DataFrame-представлений: статистик по опкодам, CFG, DFG, PDG, AST,
    CPG, ProGraML-графов, IR2Vec-эмбеддингов, AutoPhase-признаков и
    code2vec-контекстов.
    """

    AUTOPHASE_FEATURE_NAMES = (
        "BBNumArgsHi",
        "BBNumArgsLo",
        "onePred",
        "onePredOneSuc",
        "onePredTwoSuc",
        "oneSuccessor",
        "twoPred",
        "twoPredOneSuc",
        "twoEach",
        "twoSuccessor",
        "morePreds",
        "BB03Phi",
        "BBHiPhi",
        "BBNoPhi",
        "BeginPhi",
        "BranchCount",
        "returnInt",
        "CriticalCount",
        "NumEdges",
        "const32Bit",
        "const64Bit",
        "numConstZeroes",
        "numConstOnes",
        "UncondBranches",
        "binaryConstArg",
        "NumAShrInst",
        "NumAddInst",
        "NumAllocaInst",
        "NumAndInst",
        "BlockMid",
        "BlockLow",
        "NumBitCastInst",
        "NumBrInst",
        "NumCallInst",
        "NumGetElementPtrInst",
        "NumICmpInst",
        "NumLShrInst",
        "NumLoadInst",
        "NumMulInst",
        "NumOrInst",
        "NumPHIInst",
        "NumRetInst",
        "NumSExtInst",
        "NumSelectInst",
        "NumShlInst",
        "NumStoreInst",
        "NumSubInst",
        "NumTruncInst",
        "NumXorInst",
        "NumZExtInst",
        "TotalBlocks",
        "TotalInsts",
        "TotalMemInst",
        "TotalFuncs",
        "ArgsPhi",
        "testUnary",
    )

    def __init__(self, df_path):
        """
        Инициализирует объект, читает входной CSV и настраивает пути
        к внешним инструментам (IR2Vec, SVF, Joern) и списки опкодов.

        :param df_path: путь к CSV-файлу с колонкой ``path``.
        """
        self.df = pd.read_csv(df_path)
        self.OPCODES = [
            "alloca",
            "load",
            "store",
            "getelementptr",
            "call",
            "invoke",
            "br",
            "switch",
            "phi",
            "select",
            "icmp",
            "fcmp",
            "add",
            "sub",
            "mul",
            "udiv",
            "sdiv",
            "fdiv",
            "and",
            "or",
            "xor",
            "shl",
            "lshr",
            "ashr",
            "trunc",
            "zext",
            "sext",
            "ptrtoint",
            "inttoptr",
            "bitcast",
            "ret",
        ]
        self.OPCODE_SET = set(self.OPCODES)

        self.AUTOPHASE_OPCODES = {
            "NumAShrInst": "ashr",
            "NumAddInst": "add",
            "NumAllocaInst": "alloca",
            "NumAndInst": "and",
            "NumBitCastInst": "bitcast",
            "NumBrInst": "br",
            "NumCallInst": "call",
            "NumGetElementPtrInst": "getelementptr",
            "NumICmpInst": "icmp",
            "NumLShrInst": "lshr",
            "NumLoadInst": "load",
            "NumMulInst": "mul",
            "NumOrInst": "or",
            "NumPHIInst": "phi",
            "NumRetInst": "ret",
            "NumSExtInst": "sext",
            "NumSelectInst": "select",
            "NumShlInst": "shl",
            "NumStoreInst": "store",
            "NumSubInst": "sub",
            "NumTruncInst": "trunc",
            "NumXorInst": "xor",
            "NumZExtInst": "zext"
        }

        self.ir2vec_bin = (
            Path(__file__).resolve().parent /
            "IR2Vec/build/bin/ir2vec")

        self.svf_root = (
            Path(__file__).resolve().parent
            / "SVF/Release-build"
        )

        self.svf_bin = self.svf_root / "bin/wpa"

        self.svf_extapi = self.svf_root / "lib/extapi.bc"
        self.svf_ex_bin = self.svf_root / "bin/svf-ex"

        self.source_root = (
            Path(__file__).resolve().parent
            / "ml-guided-static-analysis"
        )
        self.joern_parse = shutil.which("joern-parse")
        self.joern_export = shutil.which("joern-export")

    def extract_llvm_stats(self, path):
        """
        Считает базовые статистики по LLVM-модулю: число функций,
        базовых блоков, инструкций и распределение по опкодам.

        :param path: путь к LLVM IR
        :return: словарь с ключами ``functions``, ``basic_blocks``,
                 ``instructions`` и опкодами из ``self.OPCODES``.
        """
        with load_module(path) as module:

            functions = [
                f for f in module.functions
                if not f.is_declaration
            ]

            blocks = [
                block
                for function in functions
                for block in function.blocks
            ]

            instructions = [
                inst
                for block in blocks
                for inst in block.instructions
            ]

            counts = Counter(
                inst.opcode for inst in instructions
            )

            features = {
                "functions": len(functions),
                "basic_blocks": len(blocks)
            }

            for opcode in self.OPCODES:
                features[opcode] = counts[opcode]

            features["instructions"] = len(instructions)

            return features

    def llvm_stats_df_maker(self):
        """
        Прогоняет :meth:`extract_llvm_stats` по всем ``path`` из ``self.df``
        и возвращает объединённый DataFrame (исходные метаданные +
        статистики по опкодам).

        :return: ``pandas.DataFrame``.
        """
        feature_rows_stats = []

        for i, row in self.df.iterrows():
            features = self.extract_llvm_stats(row["path"])
            feature_rows_stats.append(features)

        features_df_stats = pd.DataFrame(feature_rows_stats)

        data_stats = pd.concat(
            [
                self.df[["cwe", "case", "label", "target"]].reset_index(drop=True),
                features_df_stats.reset_index(drop=True),
            ],
            axis=1,
        )
        return data_stats

    def extract_opcode_sequence(self, path):
        """
        Возвращает последовательность опкодов инструкций LLVM IR
        (порядок: функции → базовые блоки → инструкции).

        Учитываются только опкоды из ``self.OPCODES`` и только
        не-декларационные функции.

        :param path: путь к LLVM IR
        :return: список строк-опкодов.
        """
        opcode_set = set(self.OPCODES)

        with load_module(path) as module:

            sequence = [
                inst.opcode
                for function in module.functions
                if not function.is_declaration
                for block in function.blocks
                for inst in block.instructions
                if inst.opcode in opcode_set
            ]

            return sequence

    def llvm_tf_idf_opcode_df_maker(self):
        """
        Строит TF-IDF-признаки по n-граммам (1..2) опкодов LLVM IR
        для каждого образца из ``self.df``.

        :return: DataFrame с исходными колонками и разреженными
                 TF-IDF-колонками.
        """

        # Трабл пока еще не доделал(( надо сделать разделение на треин тст и возвращать объект векторизатора тфидф
        opcode_texts = []

        for path in self.df["path"]:
            seq = self.extract_opcode_sequence(path)
            opcode_texts.append(" ".join(seq))

        # opcode_texts_tfidf = pd.DataFrame(opcode_texts)

        tfidf = TfidfVectorizer(
            tokenizer=str.split,
            preprocessor=None,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=2,
        )

        X_tf_idf = tfidf.fit_transform(opcode_texts)

        df_tfidf = pd.DataFrame.sparse.from_spmatrix(
            X_tf_idf,
            columns=tfidf.get_feature_names_out(),
            index=self.df.index
        )

        df_tfidf = pd.concat(
            [self.df, df_tfidf],
            axis=1
        )

        return df_tfidf

    def extract_cfg_features(self, path):
        """
        Извлекает агрегированные признаки графа потока управления (CFG):
        число функций, блоков, рёбер, цикломатическую сложность,
        количество условных/безусловных ветвлений, switch, return,
        а также производные отношения (рёбра/узел, инструкции/блок и т.д.).

        :param path: путь к LLVM IR
        :return: словарь с CFG-признаками.
        """
        functions = 0
        nodes = 0
        edges = 0
        total_instructions = 0

        conditional_branches = 0
        unconditional_branches = 0
        switches = 0
        returns = 0
        cyclomatic = 0

        with load_module(path) as module:

            for function in module.functions:

                if function.is_declaration:
                    continue

                functions += 1
                cyclomatic += 1

                for block in function.blocks:

                    nodes += 1

                    instructions = list(block.instructions)

                    total_instructions += len(instructions)

                    terminator = instructions[-1]

                    successors = [
                        operand
                        for operand in terminator.operands
                        if operand.value_kind
                        == llvm.ValueKind.basic_block
                    ]

                    n_successors = len(successors)

                    edges += n_successors

                    cyclomatic += max(0, n_successors - 1)

                    if terminator.opcode == "br":

                        if n_successors == 2:
                            conditional_branches += 1

                        elif n_successors == 1:
                            unconditional_branches += 1

                    elif terminator.opcode == "switch":
                        switches += 1

                    elif terminator.opcode == "ret":
                        returns += 1

        return {
            "functions": functions,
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
                nodes / functions if functions else 0.0
            )
        }

    def llvm_cfg_df_maker(self):

        cfg_rows = []

        for path in self.df["path"]:
            cfg_rows.append(
                self.extract_cfg_features(path)
            )

        cfg_df = pd.DataFrame(cfg_rows)

        cfg_df = pd.concat(
            [self.df, cfg_df],
            axis=1
        )

        return cfg_df

    # ДЕЛАЮ AUTOPHASE https://github.com/ucb-bar/autophase

        """
        Индекс	Признак	Источник в коде
        0	BB с total args для phi > 5	BBNumArgsHi
        1	BB с total args для phi 1..5	BBNumArgsLo
        2	BB с 1 predecessor	onePred
        3	BB с 1 pred и 1 succ	onePredOneSuc
        4	BB с 1 pred и 2 succ	onePredTwoSuc
        5	BB с 1 successor	oneSuccessor
        6	BB с 2 pred	twoPred
        7	BB с 2 pred и 1 succ	twoPredOneSuc
        8	BB с 2 pred и 2 succ	twoEach
        9	BB с 2 succ	twoSuccessor
        10	BB с >2 pred	morePreds
        11	BB с Phi 1..3	BB03Phi
        12	BB с >3 Phi	BBHiPhi
        13	BB без Phi	BBNoPhi
        14	Phi в начале BB	BeginPhi
        15	Number of branches	BranchCount
        16	Calls, возвращающие int	returnInt
        17	Critical edges	CriticalCount
        18	Number of edges	NumEdges
        19	32-bit константы	const32Bit
        20	64-bit константы	const64Bit
        21	Константа 0	numConstZeroes
        22	Константа 1	numConstOnes
        23	Unconditional branches	UncondBranches
        24	Binary ops с константой	binaryConstArg
        25	AShr insts	NumAShrInst
        26	Add insts	NumAddInst
        27	Alloca insts	NumAllocaInst
        28	And insts	NumAndInst
        29	BB с 15..500 инструкций	BlockMid
        30	BB с <15 инструкций	BlockLow
        31	BitCast insts	NumBitCastInst
        32	Br insts	NumBrInst
        33	Call insts	NumCallInst
        34	GetElementPtr insts	NumGetElementPtrInst
        35	ICmp insts	NumICmpInst
        36	LShr insts	NumLShrInst
        37	Load insts	NumLoadInst
        38	Mul insts	NumMulInst
        39	Or insts	NumOrInst
        40	PHI insts	NumPHIInst
        41	Ret insts	NumRetInst
        42	SExt insts	NumSExtInst
        43	Select insts	NumSelectInst
        44	Shl insts	NumShlInst
        45	Store insts	NumStoreInst
        46	Sub insts	NumSubInst
        47	Trunc insts	NumTruncInst
        48	Xor insts	NumXorInst
        49	ZExt insts	NumZExtInst
        50	Number of BB	TotalBlocks
        51	Всего инструкций	TotalInsts
        52	Memory instructions	TotalMemInst
        53	Non-external functions	TotalFuncs
        54	Total args к Phi	ArgsPhi
        55	Unary operations	testUnary
        """

    def auto_phase(self, path):
        """
        Извлечение 56 признаков AutoPhase из LLVM IR (порт InstCount.cc).
        Порядок признаков строго соответствует таблице 2 статьи AutoPhase.

        https://github.com/facebookresearch/CompilerGym/blob/development/compiler_gym/third_party/autophase/InstCount.cc
        ориентировался на это попытался все скопировать
        """
        f = Counter()
        opcodes = Counter()

        mem_ops = {"getelementptr", "load", "store", "call",
                   "invoke", "alloca"}
        binary_ops = {
            "add", "fadd", "sub", "fsub", "mul", "fmul",
            "udiv", "sdiv", "fdiv", "urem", "srem", "frem",
            "shl", "lshr", "ashr", "and", "or", "xor",
        }

        unary_ops = {
            "fneg", "alloca", "load", "va_arg", "extractvalue", "freeze",
            "trunc", "zext", "sext", "fptrunc", "fpext", "fptoui",
            "fptosi", "uitofp", "sitofp", "ptrtoint", "inttoptr",
            "bitcast", "addrspacecast",
        }


        with load_module(path) as module:
            for function in module.functions:
                if function.is_declaration:
                    continue

                f["TotalFuncs"] += 1
                blocks = list(function.blocks)
                instructions = {b: list(b.instructions) for b in blocks}

                succ_map = {}
                pred_count = Counter()
                for block in blocks:
                    terminator = instructions[block][-1]
                    successors = [
                        operand for operand in terminator.operands
                        if operand.value_kind == llvm.ValueKind.basic_block
                    ]
                    succ_map[block] = successors
                    pred_count.update(successors)

                for block in blocks:
                    insts = instructions[block]
                    n_succ = len(succ_map[block])
                    n_pred = pred_count[block]
                    n_inst = len(insts)

                    f["TotalBlocks"] += 1
                    f["TotalInsts"] += n_inst
                    f["NumEdges"] += n_succ
                    if n_succ > 1:
                        f["CriticalCount"] += sum(
                            pred_count[s] > 1 for s in succ_map[block]
                        )

                    f["onePred"] += int(n_pred == 1)
                    f["twoPred"] += int(n_pred == 2)
                    f["morePreds"] += int(n_pred > 2)
                    f["oneSuccessor"] += int(n_succ == 1)
                    f["twoSuccessor"] += int(n_succ == 2)
                    f["onePredOneSuc"] += int(n_pred == 1 and n_succ == 1)
                    f["onePredTwoSuc"] += int(n_pred == 1 and n_succ == 2)
                    f["twoPredOneSuc"] += int(n_pred == 2 and n_succ == 1)
                    f["twoEach"] += int(n_pred == 2 and n_succ == 2)
                    f["BlockLow"] += int(n_inst < 15)
                    f["BlockMid"] += int(15 <= n_inst <= 500)

                    phi_count = 0
                    phi_args = 0

                    f["BeginPhi"] += int(insts[0].opcode == "phi")

                    for inst in insts:
                        op = inst.opcode
                        operands = list(inst.operands)
                        opcodes[op] += 1

                        if op == "br":
                            f["BranchCount"] += 1
                            f["UncondBranches"] += int(n_succ == 1)

                        if op == "phi":
                            phi_count += 1
                            phi_args += len(list(inst.incoming_blocks))

                        for operand in operands:
                            if operand.value_kind != llvm.ValueKind.constant_int:
                                continue
                            width = operand.type.type_width
                            value = operand.get_constant_value()
                            f["const32Bit"] += int(width == 32)
                            f["const64Bit"] += int(width == 64)
                            f["numConstZeroes"] += int(value == 0)
                            f["numConstOnes"] += int(value == 1)

                        if op == "call" and inst.type.type_kind == llvm.TypeKind.integer:
                            f["returnInt"] += 1

                        if op in binary_ops and any(
                                o.is_constant for o in operands):
                            f["binaryConstArg"] += 1
                        if op in unary_ops:
                            f["testUnary"] += 1

                    f["BBNoPhi"] += int(phi_count == 0)
                    f["BB03Phi"] += int(1 <= phi_count <= 3)
                    f["BBHiPhi"] += int(phi_count > 3)
                    f["ArgsPhi"] += phi_args
                    f["BBNumArgsLo"] += int(1 <= phi_args <= 5)
                    f["BBNumArgsHi"] += int(phi_args > 5)

        for name, op in self.AUTOPHASE_OPCODES.items():
            f[name] = opcodes[op]
        f["TotalMemInst"] = sum(opcodes[op] for op in mem_ops)

        return [f[name] for name in self.AUTOPHASE_FEATURE_NAMES]

    def auto_phase_df_maker(self):
        """
        Прогоняет auto_phase по всем путям self.df и возвращает DataFrame
        с колонками ap_0..ap_55, склеенный с исходными колонками.
        """

        rows = []
        for path in self.df["path"]:
            try:
                rows.append(self.auto_phase(path))
            except Exception as exc:
                raise RuntimeError(f"AutoPhase failed for {path}") from exc

        features_df = pd.DataFrame(
            rows,
            columns=[f"ap_{name}" for name in self.AUTOPHASE_FEATURE_NAMES],
            index=self.df.index,
            dtype="int64",
        )
        return pd.concat([self.df, features_df], axis=1)

    def ir2vec_embedding(self, path, mode="sym", dim=300):
        """
        Запускает бинарь IR2Vec и возвращает вектор-эмбеддинг программы.

        :param path: путь к LLVM IR
        :param mode: ``"sym"`` (символический) или ``"fa"`` (flow-aware)
        :param dim: размерность эмбеддинга (75, 100 или 300)
        :return: ``numpy.ndarray`` формы ``(dim,)``
        :raises ValueError: при неизвестном режиме/размерности или
                            некорректном результате.
        """
        if mode not in ("sym", "fa"):
            raise ValueError(f"Unknown mode: {mode}")

        if dim not in (75, 100, 300):
            raise ValueError(f"Unsupported dimension: {dim}")

        path = Path(path).resolve()

        with tempfile.TemporaryDirectory() as tmpdir:

            output = Path(tmpdir) / "embedding.txt"

            subprocess.run(
                [
                    str(self.ir2vec_bin),
                    f"-{mode}",
                    "-dim", str(dim),
                    "-level", "p",
                    "-o", str(output),
                    str(path)
                ],
                check=True,
                capture_output=True,
                text=True
            )

            vector = np.loadtxt(output)

            if vector.shape != (dim,):
                raise ValueError(
                    f"Unexpected shape: {vector.shape}"
                )

            if not np.isfinite(vector).all():
                raise ValueError(f"Invalid embedding: {path}")

            return vector

    def ir2vec_symbolic(self, path):
        """
        Возвращает символический IR2Vec-эмбеддинг (mode="sym", dim=300).

        :param path: путь к LLVM IR
        :return: ``numpy.ndarray`` формы ``(300,)``
        """
        return self.ir2vec_embedding(path, mode="sym")

    def ir2vec_flow_aware(self, path):
        """
        Возвращает flow-aware IR2Vec-эмбеддинг (mode="fa", dim=300).

        :param path: путь к LLVM IR
        :return: ``numpy.ndarray`` формы ``(300,)``
        """
        return self.ir2vec_embedding(path, mode="fa")

    def ir2vec_df_maker(self, mode="sym", dim=300):
        """
        Строит DataFrame с IR2Vec-эмбеддингами для всех ``path`` из
        ``self.df``.

        :param mode: ``"sym"`` или ``"fa"``
        :param dim: размерность эмбеддинга (75/100/300)
        :return: DataFrame с исходными колонками и ``dim`` новыми
                 колонками ``ir2vec_{mode}_{i}``.
        """
        rows = []

        for path in self.df["path"]:
            vector = self.ir2vec_embedding(
                path, mode=mode, dim=dim
            )
            rows.append(vector)

        features = pd.DataFrame(
            rows,
            columns=[
                f"ir2vec_{mode}_{i}"
                for i in range(dim)
            ],
            index=self.df.index
        )

        return pd.concat([self.df, features], axis=1)

    def extract_cfg_graph(self, path):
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

    def cfg_graph_df_maker(self):
        """
        Строит CFG для каждого образца и возвращает DataFrame с колонкой
        ``cfg_graph`` (граф на строку).

        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["cfg_graph"] = [
            self.extract_cfg_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting CFG"
            )
        ]

        return df

    # def extract_icfg_graph(self, path):
    #    # LLVM IR -> SVF -> NetworkX заглушка
    #    pass

    def icfg_graph_df_maker(self):
        """
        Строит ICFG для каждого образца и возвращает DataFrame с колонкой
        ``icfg_graph``.

        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["icfg_graph"] = [
            self.extract_icfg_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting ICFG"
            )
        ]

        return df

    def extract_svf_graphs(self, path):
        """
        Запускает SVF (wpa) и парсит три графа: ICFG, call graph и SVFG.

        :param path: путь к LLVM IR
        :return: словарь с ключами ``icfg_graph``, ``call_graph``,
                 ``svfg_graph`` — соответствующие ``networkx``-графы.
        """
        path = Path(path).resolve()

        with tempfile.TemporaryDirectory() as tmpdir:

            tmpdir = Path(tmpdir)

            subprocess.run(
                [
                    str(self.svf_bin),
                    "-ander",
                    "-svfg",
                    "-dump-icfg",
                    "-dump-vfg",
                    "-dump-callgraph",
                    f"-extapi={self.svf_extapi}",
                    str(path)
                ],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                timeout=300
            )

            files = {
                "icfg_graph": "icfg_initial.dot",
                "call_graph": "callgraph_final.dot",
                "svfg_graph": "svfg_final.dot"
            }

            graphs = {}

            for name, filename in files.items():

                dot_path = tmpdir / filename

                if not dot_path.is_file():
                    raise FileNotFoundError(dot_path)

                graphs[name] = read_dot(dot_path)

            return graphs

    def svf_graphs_df_maker(self):
        """
        Прогоняет :meth:`extract_svf_graphs` по всем ``path`` из ``self.df``
        и возвращает DataFrame, в котором каждая колонка-граф
        (``icfg_graph``, ``call_graph``, ``svfg_graph``) содержит
        объект графа для соответствующего образца.

        :return: ``pandas.DataFrame``.
        """
        rows = []

        for path in tqdm(
            self.df["path"],
            desc="Extracting SVF graphs"
        ):
            rows.append(
                self.extract_svf_graphs(path)
            )

        features = pd.DataFrame(
            rows,
            index=self.df.index
        )

        return pd.concat(
            [self.df, features],
            axis=1
        )

    def extract_icfg_graph(self, path):
        """
        Извлекает ICFG (interprocedural CFG) через SVF.

        :param path: путь к LLVM IR
        :return: ``networkx``-граф ICFG.
        """
        return self.extract_svf_graphs(path)["icfg_graph"]

    def extract_call_graph(self, path):
        """
        Извлекает call graph через SVF.

        :param path: путь к LLVM IR
        :return: ``networkx``-граф вызовов.
        """
        return self.extract_svf_graphs(path)["call_graph"]

    def extract_svfg_graph(self, path):
        """
        Извлекает SVFG (sparse value-flow graph) через SVF.

        :param path: путь к LLVM IR
        :return: ``networkx``-граф SVFG.
        """
        return self.extract_svf_graphs(path)["svfg_graph"]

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

    def dfg_graph_df_maker(self):
        """
        Строит DFG для каждого образца и возвращает DataFrame с колонкой
        ``dfg_graph``.

        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["dfg_graph"] = [
            self.extract_dfg_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting DFG"
            )
        ]

        return df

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
        cfg = self.extract_cfg_graph(path)
        pdg = self.extract_dfg_graph(path)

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

    def pdg_graph_df_maker(self):
        """
        Строит PDG для каждого образца и возвращает DataFrame с колонкой
        ``pdg_graph``.

        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["pdg_graph"] = [
            self.extract_pdg_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting PDG"
            )
        ]

        return df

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

    def programl_graph_df_maker(self):
        """
        Строит ProGraML-подобный граф для каждого образца и возвращает
        DataFrame с колонкой ``programl_graph``.

        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["programl_graph"] = [
            self.extract_programl_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting ProGraML"
            )
        ]

        return df

    def extract_vfg_graph(self, path):
        """
        Извлекает VFG (value-flow graph) с помощью ``svf-ex``.

        Сначала LLVM IR компилируется в биткод (``llvm-as``), затем
        запускается ``svf-ex``, после чего парсится ``vfg_full.dot``.

        :param path: путь к LLVM IR
        :return: ``networkx``-граф VFG.
        """
        path = Path(path).resolve()

        with tempfile.TemporaryDirectory() as tmpdir:

            tmpdir = Path(tmpdir)

            bc_path = tmpdir / "input.bc"

            subprocess.run(
                [
                    "llvm-as-21",
                    str(path),
                    "-o",
                    str(bc_path)
                ],
                check=True,
                capture_output=True,
                text=True
            )

            subprocess.run(
                [
                    str(self.svf_ex_bin),
                    f"-extapi={self.svf_extapi}",
                    str(bc_path)
                ],
                cwd=tmpdir,
                check=True,
                capture_output=True,
                text=True,
                timeout=300
            )

            dot_path = tmpdir / "vfg_full.dot"

            if not dot_path.is_file():
                raise FileNotFoundError(dot_path)

            graph = read_dot(dot_path)

            graph.graph["graph_type"] = "VFG"

            return graph

    def vfg_graph_df_maker(self):
        """
        Строит VFG для каждого образца и возвращает DataFrame с колонкой
        ``vfg_graph``.

        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["vfg_graph"] = [
            self.extract_vfg_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting VFG"
            )
        ]

        return df

    def extract_ast_graph(self, path, extra_args=()):
        """
        Строит граф AST исходного C/C++-файла через
        ``clang -Xclang -ast-dump=json``.

        Отбираются только FunctionDecl/CXXMethodDecl/... из
        соответствующего LLVM-модуля. В корне графа (вершина 0)
        создаётся фиктивный ``ModuleRoot``, а найденные функции
        подвешиваются к нему.

        :param path: путь к LLVM IR (для определения исходника и его
                     варианта ``good``/``bad``)
        :param extra_args: дополнительные флаги компилятора
        :return: ``networkx.DiGraph``.
        """
        path = Path(path).resolve()

        # 1. Получаем исходный файл и функции LLVM

        with load_module(path) as module:

            source = Path(module.source_file)

            function_names = {
                func.name
                for func in module.functions
                if not func.is_declaration
            }

        if not source.is_absolute():
            source = self.source_root / source

        source = source.resolve()

        if not source.is_file():
            raise FileNotFoundError(source)

        # 2. Выбираем компилятор

        compiler = (
            "clang-21"
            if source.suffix == ".c"
            else "clang++-21"
        )

        macros = {
            "good": "-DOMITBAD",
            "bad": "-DOMITGOOD"
        }

        if path.stem not in macros:
            raise ValueError(f"Unknown sample variant: {path}")

        # 3. Находим заголовочные файлы Juliet

        support_dir = None

        for parent in source.parents:

            candidate = parent / "testcasesupport"

            if candidate.is_dir():
                support_dir = candidate
                break

        if support_dir is None:
            raise FileNotFoundError("testcasesupport not found")

        # 4. Получаем AST из Clang из субпроцесса

        result = subprocess.run(
            [
                compiler,
                macros[path.stem],
                "-I", str(support_dir),
                *extra_args,
                "-Xclang", "-ast-dump=json",
                "-fsyntax-only",
                str(source)
            ],
            cwd=self.source_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=120
        )

        ast = json.loads(result.stdout)

        # 5. Создаём граф

        graph = nx.DiGraph()

        graph.graph["graph_type"] = "AST"
        graph.graph["source"] = str(source)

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

        # 7. Выбираем только функции нашего модуля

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

            if (
                node.get("kind") in function_kinds
                and name in function_names
                and name not in matched_functions
                and has_body
            ):

                visit(node, 0, len(matched_functions))

                matched_functions.add(name)

            stack.extend(
                reversed(node.get("inner", []))
            )

        graph.graph["matched_functions"] = sorted(
            matched_functions
        )

        graph.graph["unmatched_functions"] = sorted(
            function_names - matched_functions
        )

        if not matched_functions:
            raise ValueError(
                f"No matching AST functions: {source}"
            )

        return graph

    def ast_graph_df_maker(self, extra_args=()):
        """
        Строит AST-граф для каждого образца и возвращает DataFrame
        с колонкой ``ast_graph``.

        :param extra_args: дополнительные флаги компилятора
        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["ast_graph"] = [
            self.extract_ast_graph(path, extra_args)
            for path in tqdm(
                df["path"],
                desc="Extracting AST"
            )
        ]

        return df

    def extract_cpg_graph(self, path, extra_args=()):
        """
        Строит Code Property Graph (CPG) через Joern.

        Последовательность шагов:
          1. Извлечение исходного файла из LLVM-модуля.
          2. Копирование файла во временный каталог.
          3. ``joern-parse`` → CPG-бинарь.
          4. ``joern-export --format graphml`` → GraphML.
          5. Чтение GraphML в ``networkx.MultiDiGraph``.

        :param path: путь к LLVM IR (вариант ``good``/``bad``)
        :param extra_args: дополнительные аргументы Joern
        :return: ``networkx.MultiDiGraph`` (CPG).
        :raises RuntimeError: если Joern не найден/упал или экспорт
                              вернул неожиданное число GraphML-файлов.
        """
        path = Path(path).resolve()

        # 1. Получаем исходный C/C++ файл

        with load_module(path) as module:
            source = Path(module.source_file)

        if not source.is_absolute():
            source = self.source_root / source

        source = source.resolve()

        if not source.is_file():
            raise FileNotFoundError(source)

        # 2. Макросы Juliet

        macros = {
            "good": "OMITBAD=1",
            "bad": "OMITGOOD=1"
        }

        macro = macros[path.stem]

        support_dir = None

        for parent in source.parents:

            candidate = parent / "testcasesupport"

            if candidate.is_dir():
                support_dir = candidate
                break

        if support_dir is None:
            raise FileNotFoundError("testcasesupport")

        if not self.joern_parse or not self.joern_export:
            raise RuntimeError("Joern executables not found")

        with tempfile.TemporaryDirectory() as tmpdir:

            tmpdir = Path(tmpdir)

            input_dir = tmpdir / "source"
            input_dir.mkdir()

            shutil.copy2(source, input_dir / source.name)

            cpg_path = tmpdir / "cpg.bin"
            export_path = tmpdir / "export"

            # 3. Генерация CPG

            parse_result = subprocess.run(
                [
                    self.joern_parse,
                    str(input_dir),
                    "--language", "C",
                    "--output", str(cpg_path),
                    "--frontend-args",
                    "--define", macro,
                    "--include", str(support_dir),
                    "--include", str(source.parent),
                    *extra_args
                ],
                capture_output=True,
                text=True,
                timeout=300
            )

            if parse_result.returncode != 0 or not cpg_path.is_file():

                raise RuntimeError(
                    f"Joern parse failed: {source}\n"
                    f"{parse_result.stdout}\n"
                    f"{parse_result.stderr}"
                )

            # 4. Экспорт CPG

            export_result = subprocess.run(
                [
                    self.joern_export,
                    str(cpg_path),
                    "--repr", "all",
                    "--format", "graphml",
                    "--out", str(export_path)
                ],
                capture_output=True,
                text=True,
                timeout=300
            )

            if export_result.returncode != 0:

                raise RuntimeError(
                    f"Joern export failed: {source}\n"
                    f"{export_result.stdout}\n"
                    f"{export_result.stderr}"
                )

            # 5. Поиск GraphML независимо от расширения

            exported_files = [
                p for p in export_path.rglob("*")
                if p.is_file()
            ]

            graph_files = []

            for file in exported_files:

                try:

                    with file.open("rb") as stream:

                        _, root = next(
                            ET.iterparse(
                                stream,
                                events=("start",)
                            )
                        )

                        if root.tag.split("}")[-1] == "graphml":
                            graph_files.append(file)

                except (ET.ParseError, StopIteration):
                    continue

            if len(graph_files) != 1:

                raise RuntimeError(
                    f"Unexpected GraphML files: {graph_files}\n"
                    f"Exported files: {exported_files}\n"
                    f"STDOUT: {export_result.stdout}\n"
                    f"STDERR: {export_result.stderr}"
                )

            # 6. Преобразование в NetworkX

            graph = nx.read_graphml(
                graph_files[0],
                force_multigraph=True
            )

            if graph.number_of_nodes() == 0:
                raise ValueError(f"Empty CPG: {source}")

            if not graph.is_directed():
                raise ValueError(f"Unexpected undirected CPG: {source}")

            graph.graph["graph_type"] = "CPG"
            graph.graph["source"] = str(source)

            return graph

    def cpg_graph_df_maker(self):
        """
        Строит CPG для каждого образца и возвращает DataFrame с колонкой
        ``cpg_graph``.

        :return: ``pandas.DataFrame``.
        """
        df = self.df.copy()

        df["cpg_graph"] = [
            self.extract_cpg_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting CPG"
            )
        ]

        return df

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

    def code2vec_contexts_df_maker(self, ast_df):
        """
        Извлекает code2vec-контексты для каждого AST-графа из ``ast_df``
        и возвращает DataFrame с колонкой ``path_contexts``.

        :param ast_df: DataFrame с колонкой ``ast_graph``
        :return: DataFrame без колонки ``ast_graph``, но с добавленной
                 ``path_contexts``.
        """
        df = ast_df.drop(columns=["ast_graph"]).copy()

        df["path_contexts"] = [
            self.extract_code2vec_contexts(G)
            for G in tqdm(
                ast_df["ast_graph"],
                desc="Extracting code2vec contexts"
            )
        ]

        return df
