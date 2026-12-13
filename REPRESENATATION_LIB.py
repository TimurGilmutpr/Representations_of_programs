import pandas as pd
from pathlib import Path
from collections import Counter
from llvmlite import binding as llvm
from sklearn.feature_extraction.text import TfidfVectorizer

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