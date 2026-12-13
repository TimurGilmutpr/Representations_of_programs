import pandas as pd
from pathlib import Path
from collections import Counter
from llvmlite import binding as llvm
from sklearn.feature_extraction.text import TfidfVectorizer
import subprocess
import tempfile
import numpy as np
import networkx as nx

import json
import gzip
from tqdm.auto import tqdm
from networkx.drawing.nx_pydot import read_dot

def load_module(path):
    path = Path(path)

    if path.suffix == ".bc":
        module = llvm.parse_bitcode(path.read_bytes())
    else:
        module = llvm.parse_assembly(path.read_text())

    module.verify()

    return module


class Representations:

    def __init__(self, df_path):
        self.df = pd.read_csv(df_path)
        self.OPCODES = ["alloca", "load", "store", "getelementptr", "call", "invoke", "br", \
                        "switch", "phi", "select", "icmp", "fcmp", "add", "sub", "mul",\
                        "udiv", "sdiv", "fdiv", "and", "or", "xor", "shl", "lshr", "ashr", \
                        "trunc", "zext", "sext", "ptrtoint", "inttoptr", "bitcast", "ret",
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
        self.AUTOPHASE_FEATURE_NAMES = [
            "BBNumArgsHi", "BBNumArgsLo", "onePred", "onePredOneSuc",
            "onePredTwoSuc", "oneSuccessor", "twoPred", "twoPredOneSuc",
            "twoEach", "twoSuccessor", "morePreds", "BB03Phi", "BBHiPhi",
            "BBNoPhi", "BeginPhi", "BranchCount", "returnInt", "CriticalCount",
            "NumEdges", "const32Bit", "const64Bit", "numConstZeroes",
            "numConstOnes", "UncondBranches", "binaryConstArg", "NumAShrInst",
            "NumAddInst", "NumAllocaInst", "NumAndInst", "BlockMid", "BlockLow",
            "NumBitCastInst", "NumBrInst", "NumCallInst", "NumGetElementPtrInst",
            "NumICmpInst", "NumLShrInst", "NumLoadInst", "NumMulInst",
            "NumOrInst", "NumPHIInst", "NumRetInst", "NumSExtInst",
            "NumSelectInst", "NumShlInst", "NumStoreInst", "NumSubInst",
            "NumTruncInst", "NumXorInst", "NumZExtInst", "TotalBlocks",
            "TotalInsts", "TotalMemInst", "TotalFuncs", "ArgsPhi", "testUnary",
        ]

        self.ir2vec_bin = ( Path(__file__).resolve().parent / "IR2Vec/build/bin/ir2vec")

        self.svf_root = (
            Path(__file__).resolve().parent
            / "SVF/Release-build"
        )

        self.svf_bin = self.svf_root / "bin/wpa"

        self.svf_extapi = self.svf_root / "lib/extapi.bc"


    def extract_llvm_stats(self, path):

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

        opcode_texts = []

        for path in self.df["path"]:
            seq = self.extract_opcode_sequence(path)
            opcode_texts.append(" ".join(seq))

        opcode_texts_tfidf = pd.DataFrame(opcode_texts)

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

    def llvm_sfg_df_maker(self):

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
        # Approximate modern LLVM UnaryInstruction class membership.
        unary_ops = {
            "fneg", "alloca", "load", "va_arg", "extractvalue", "freeze",
            "trunc", "zext", "sext", "fptrunc", "fpext", "fptoui",
            "fptosi", "uitofp", "sitofp", "ptrtoint", "inttoptr",
            "bitcast", "addrspacecast",
        }
        opcode_features = {
            "ashr": "NumAShrInst", "add": "NumAddInst",
            "alloca": "NumAllocaInst", "and": "NumAndInst",
            "bitcast": "NumBitCastInst", "br": "NumBrInst",
            "call": "NumCallInst", "getelementptr": "NumGetElementPtrInst",
            "icmp": "NumICmpInst", "lshr": "NumLShrInst",
            "load": "NumLoadInst", "mul": "NumMulInst", "or": "NumOrInst",
            "phi": "NumPHIInst", "ret": "NumRetInst", "sext": "NumSExtInst",
            "select": "NumSelectInst", "shl": "NumShlInst",
            "store": "NumStoreInst", "sub": "NumSubInst",
            "trunc": "NumTruncInst", "xor": "NumXorInst", "zext": "NumZExtInst",
        }

        with load_module(path) as module:
            for function in module.functions:
                if function.is_declaration:
                    continue

                f["TotalFuncs"] += 1
                blocks = list(function.blocks)
                instructions = {b: list(b.instructions) for b in blocks}

                # CFG: keep edge multiplicity (e.g. repeated switch targets).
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
                    # Preserve the convention of the supplied Python port:
                    # count blocks whose first instruction is PHI.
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

                        # Convention: all call instructions returning scalar int.
                        if op == "call" and inst.type.type_kind == llvm.TypeKind.integer:
                            f["returnInt"] += 1

                        if op in binary_ops and any(o.is_constant for o in operands):
                            f["binaryConstArg"] += 1
                        if op in unary_ops:
                            f["testUnary"] += 1

                    f["BBNoPhi"] += int(phi_count == 0)
                    f["BB03Phi"] += int(1 <= phi_count <= 3)
                    f["BBHiPhi"] += int(phi_count > 3)
                    f["ArgsPhi"] += phi_args
                    f["BBNumArgsLo"] += int(1 <= phi_args <= 5)
                    f["BBNumArgsHi"] += int(phi_args > 5)

        for op, name in opcode_features.items():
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
        return self.ir2vec_embedding(path, mode="sym")


    def ir2vec_flow_aware(self, path):
        return self.ir2vec_embedding(path, mode="fa")


    def ir2vec_df_maker(self, mode="sym", dim=300):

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

                # 2. Создание рёбер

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

        # 3. Дополнительные атрибуты

        for node in graph.nodes:

            graph.nodes[node]["in_degree"] = graph.in_degree(node)

            graph.nodes[node]["out_degree"] = graph.out_degree(node)

            graph.nodes[node]["is_exit"] = (
                graph.out_degree(node) == 0
            )

        return graph


    def cfg_graph_df_maker(self):

        df = self.df.copy()

        df["cfg_graph"] = [
            self.extract_cfg_graph(path)
            for path in tqdm(
                df["path"],
                desc="Extracting CFG"
            )
        ]

        return df

    
    def extract_icfg_graph(self, path):
        # LLVM IR -> SVF -> NetworkX
        pass


    def icfg_graph_df_maker(self):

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
        return self.extract_svf_graphs(path)["icfg_graph"]


    def extract_call_graph(self, path):
        return self.extract_svf_graphs(path)["call_graph"]


    def extract_svfg_graph(self, path):
        return self.extract_svf_graphs(path)["svfg_graph"]