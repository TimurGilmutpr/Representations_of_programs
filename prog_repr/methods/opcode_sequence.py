from collections.abc import Collection

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module


class OpcodeSequenceMethod(RepresentationMethod[list[str]]):

    def __init__(
        self,
        opcodes: Collection[str] | None = None
    ):

        self.opcodes = (
            frozenset(opcodes)
            if opcodes is not None
            else None
        )

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="opcode_sequence",
            input_formats=(".ll", ".bc"),
            output_format="sequence",
            output_type=list
        )

    def supports(self, sample: ProgramSample) -> bool:

        path = sample.ir_path

        return (
            path is not None
            and path.suffix.lower() in self.spec.input_formats
            and path.is_file()
        )

    def transform(self, sample: ProgramSample) -> list[str]:

        if not self.supports(sample):
            raise ValueError("LLVM IR is required")

        with load_module(sample.ir_path) as module:

            return [
                inst.opcode
                for function in module.functions
                if not function.is_declaration
                for block in function.blocks
                for inst in block.instructions
                if self.opcodes is None
                or inst.opcode in self.opcodes
            ]