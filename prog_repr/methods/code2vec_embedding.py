from collections.abc import Mapping

import numpy as np
import torch

from ..core.sample import ProgramSample
from ..core.method import RepresentationMethod
from ..core.specification import RepresentationSpec

from ..code2vec_model import Code2Vec, encode_contexts
from .code2vec import Code2VecContextsMethod, PathContext


class Code2VecEmbeddingMethod(
    RepresentationMethod[np.ndarray]
):

    def __init__(
        self,
        model: Code2Vec,
        contexts_method: Code2VecContextsMethod,
        tokens: Mapping[str, int],
        paths: Mapping[tuple[str, ...], int]
    ):

        self.model = model
        self.contexts_method = contexts_method

        self.tokens = dict(tokens)
        self.paths = dict(paths)

    @property
    def spec(self) -> RepresentationSpec:

        return RepresentationSpec(
            name="code2vec_embedding",
            input_formats=self.contexts_method.spec.input_formats,
            output_format="vector",
            output_type=np.ndarray,
            shape=(self.model.vector_dim,)
        )

    def supports(self, sample: ProgramSample) -> bool:

        return self.contexts_method.supports(sample)

    def transform(
        self,
        sample: ProgramSample
    ) -> np.ndarray:

        if not self.supports(sample):
            raise ValueError("Incompatible Code2Vec input")

        contexts = self.contexts_method.transform(sample)

        return self.transform_contexts(contexts)

    def transform_contexts(
        self,
        contexts: list[PathContext]
    ) -> np.ndarray:

        encoded = encode_contexts(
            [contexts],
            self.tokens,
            self.paths,
            max_contexts=self.contexts_method.max_contexts
        )

        device = next(self.model.parameters()).device

        x = torch.from_numpy(encoded).to(device)

        was_training = self.model.training

        self.model.eval()

        try:

            with torch.inference_mode():

                vector = self.model.encode(x)

                result = vector.squeeze(0).cpu().numpy()

        finally:

            self.model.train(was_training)

        self.spec.validate_output(result)

        if not np.isfinite(result).all():
            raise ValueError("Non-finite Code2Vec embedding")

        return result