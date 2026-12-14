

import torch
import torch.nn as nn


class Code2Vec(nn.Module):

    def __init__(
        self,
        num_tokens,
        num_paths,
        embedding_dim=128,
        num_classes=2
    ):

        super().__init__()

        self.vector_dim = 3 * embedding_dim

        self.token_embedding = nn.Embedding(
            num_tokens,
            embedding_dim,
            padding_idx=0
        )

        self.path_embedding = nn.Embedding(
            num_paths,
            embedding_dim,
            padding_idx=0
        )

        self.context_projection = nn.Linear(
            self.vector_dim,
            self.vector_dim
        )

        self.attention = nn.Linear(
            self.vector_dim,
            1,
            bias=False
        )

        self.classifier = nn.Linear(
            self.vector_dim,
            num_classes
        )

    def encode(self, x):

        start = self.token_embedding(x[:, :, 0])

        path = self.path_embedding(x[:, :, 1])

        end = self.token_embedding(x[:, :, 2])

        contexts = torch.cat(
            [start, path, end],
            dim=-1
        )

        contexts = torch.tanh(
            self.context_projection(contexts)
        )

        scores = self.attention(
            contexts
        ).squeeze(-1)

        mask = x[:, :, 1] != 0

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        weights = torch.softmax(
            scores,
            dim=1
        ).unsqueeze(-1)

        vector = torch.sum(
            weights * contexts,
            dim=1
        )

        return vector

    def forward(self, x):

        vector = self.encode(x)

        logits = self.classifier(vector)

        return logits


import numpy as np


def build_vocab(contexts):

    tokens = {}
    paths = {}

    for sample in contexts:

        for start, path, end in sample:

            for token in (start, end):

                if token not in tokens:
                    tokens[token] = len(tokens) + 2

            if path not in paths:
                paths[path] = len(paths) + 2

    return tokens, paths


def encode_contexts(
    samples,
    tokens,
    paths,
    max_contexts=200
):

    X = np.zeros(
        (len(samples), max_contexts, 3),
        dtype=np.int64
    )

    for i, contexts in enumerate(samples):

        if not contexts:

            # Специальный UNK-контекст,
            # чтобы attention не получил пустой вход

            X[i, 0] = [1, 1, 1]

            continue

        for j, (start, path, end) in enumerate(
            contexts[:max_contexts]
        ):

            X[i, j] = [
                tokens.get(start, 1),
                paths.get(path, 1),
                tokens.get(end, 1)
            ]

    return X
