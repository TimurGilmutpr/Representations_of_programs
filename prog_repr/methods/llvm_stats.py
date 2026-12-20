from pathlib import Path
from collections import Counter

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module
from ..utils.opcodes import OPCODES

class LLVMStatsMethod(RepresentationMethod[dict[str, int | float]]):
    def __init__(self, opcodes=OPCODES):

        self.opcodes = tuple(opcodes)
    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="llvm_stats",
            input_formats=(".ll", ".bc"),
            output_format="features",
            output_type=dict
        )

    def supports(self, sample: ProgramSample) -> bool:

        path = sample.ir_path

        return (
            path is not None
            and path.suffix.lower() in self.spec.input_formats
            and path.is_file()
        )

    def transform(self, sample: ProgramSample) -> dict[str, int | float]:

        if not self.supports(sample):
            raise ValueError("LLVM IR is required")

        return self.extract_llvm_stats(sample.ir_path)

    def extract_llvm_stats(self, path: Path) -> dict[str, int | float]:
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

            for opcode in self.opcodes:
                features[opcode] = counts[opcode]

            features["instructions"] = len(instructions)

            return features