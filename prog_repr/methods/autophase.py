from pathlib import Path
from collections import Counter
import numpy as np

from llvmlite import binding as llvm

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module


class AutoPhaseMethod(RepresentationMethod[np.ndarray]):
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
    def __init__(self):
        super().__init__()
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

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="autophase",
            input_formats=(".ll", ".bc"),
            output_format="vector",
            output_type=np.ndarray,
            shape=(56,)
        )

    def supports(self, sample: ProgramSample) -> bool:

        path = sample.ir_path

        return (
            path is not None
            and path.suffix.lower() in self.spec.input_formats
            and path.is_file()
        )

    def transform(self, sample: ProgramSample) -> np.ndarray:

        if not self.supports(sample):
            raise ValueError("LLVM IR is required")

        result = np.asarray(self.auto_phase(sample.ir_path))

        self.spec.validate_output(result)

        return result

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
