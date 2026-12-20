from collections.abc import Collection

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from ..core.sample import ProgramSample
from ..core.dataset import Dataset
from ..core.fittable import FittableRepresentationMethod
from ..core.specification import RepresentationSpec
from ..utils.llvm import load_module
from .opcode_sequence import OpcodeSequenceMethod

class TFIDFMethod(FittableRepresentationMethod[csr_matrix]):

    def __init__(
        self,
        ngram_range=(1, 2),
        min_df=2,
        opcodes: Collection[str] | None = None
    ):

        #self.opcodes = (
        #    frozenset(opcodes)
        #    if opcodes is not None
        #    else None
        #) #устаревшая реализация

        self.opcode_method = OpcodeSequenceMethod(
            opcodes=opcodes
        )

        self.vectorizer = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=ngram_range,
            min_df=min_df
        )

        self._fitted = False

    @property
    def spec(self) -> RepresentationSpec:

        shape = None

        if self._fitted:
            shape = (1, len(self.vectorizer.vocabulary_))

        return RepresentationSpec(
            name="opcode_tfidf",
            input_formats=(".ll", ".bc"),
            output_format="sparse_vector",
            output_type=csr_matrix,
            shape=shape
        )

    #def supports(self, sample: ProgramSample) -> bool:
    #
    #    path = sample.ir_path
    #
    #    return (
    #        path is not None
    #        and path.suffix.lower() in self.spec.input_formats
    #        and path.is_file()
    #    )

    def supports(self, sample: ProgramSample) -> bool:

        return self.opcode_method.supports(sample)

    #def extract_opcode_text(self, sample: ProgramSample) -> str:
    #
    #    if not self.supports(sample):
    #        raise ValueError("LLVM IR is required")
    #
    #    with load_module(sample.ir_path) as module:
    #
    #        sequence = [
    #            inst.opcode
    #            for function in module.functions
    #            if not function.is_declaration
    #            for block in function.blocks
    #            for inst in block.instructions
    #            if self.opcodes is None
    #            or inst.opcode in self.opcodes
    #        ]
    #
    #    return " ".join(sequence)

    def extract_opcode_text(self, sample: ProgramSample) -> str:

        sequence = self.opcode_method.transform(sample)

        return " ".join(sequence)

    def fit(self, dataset: Dataset):

        self._fitted = False

        self.vectorizer.fit(
            self.extract_opcode_text(sample)
            for sample in dataset
        )

        self._fitted = True

        return self

    def transform(self, sample: ProgramSample) -> csr_matrix:

        if not self._fitted:
            raise RuntimeError("Call fit() first")

        text = self.extract_opcode_text(sample)

        result = self.vectorizer.transform([text]).tocsr()

        self.spec.validate_output(result)

        return result