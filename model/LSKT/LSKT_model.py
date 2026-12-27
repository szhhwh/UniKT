"""Learning States enhanced Knowledge Tracing.

The model uses direct D-dimensional scaled dot products in the LEK module.
The extra multi-head Transformer blocks present in the released checkpoint
are not part of this UniKT implementation.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.parametrizations import weight_norm

EmbeddingMethod = Literal["1pl", "2pl", "3pl", "none"]


class CausalChomp1d(nn.Module):
    """Remove right-side padding after a causal convolution."""

    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def forward(self, x: Tensor) -> Tensor:
        if self.size == 0:
            return x
        return x[..., : -self.size].contiguous()


class LSEBlock(nn.Module):
    """One causal residual block from the LSE module."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dropout: float,
    ):
        super().__init__()
        padding = kernel_size - 1
        self.conv = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
            )
        )
        self.chomp = CausalChomp1d(padding)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.dropout = nn.Dropout(dropout)
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.01)
        if isinstance(self.skip, nn.Conv1d):
            nn.init.normal_(self.skip.weight, mean=0.0, std=0.01)
            if self.skip.bias is not None:
                nn.init.zeros_(self.skip.bias)

    def forward(self, x: Tensor) -> Tensor:
        residual = self.skip(x)
        h = self.chomp(self.conv(x))
        # Normalize each temporal feature vector before residual fusion.
        h = F.normalize(h, p=2, dim=1, eps=1e-8)
        h = F.relu(h)
        h = self.dropout(h)
        return self.batch_norm(h + residual)


class LearningStateExtractor(nn.Module):
    """Three-scale causal convolutional learning-state extractor."""

    def __init__(
        self,
        d_model: int,
        channels: tuple[int, ...] = (64, 64, 128),
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = d_model
        for out_channels in channels:
            blocks.append(LSEBlock(in_channels, out_channels, kernel_size, dropout))
            in_channels = out_channels
        self.blocks = nn.ModuleList(blocks)
        self.concat_projection = nn.Conv1d(
            sum(channels),
            d_model,
            kernel_size=1,
        )

    def forward(self, interaction: Tensor) -> Tensor:
        # [B, T, D] -> [B, D, T]
        h = interaction.transpose(1, 2)
        outputs: list[Tensor] = []
        for block in self.blocks:
            h = block(h)
            outputs.append(h)
        # Keep each scale's native channel width and use one pointwise fusion
        # projection for the concatenated multi-scale features.
        return self.concat_projection(torch.cat(outputs, dim=1)).transpose(1, 2)


class LearningStateClusterer(nn.Module):
    """K-means state pool used by Eq. (11) and Eq. (12).

    The pool stores complete learner sequences and excludes the current batch
    from center fitting. The latest fitted centers are tensor buffers so UniKT's
    checkpoint lifecycle can serialize them safely. The sequence pool itself is
    runtime state and is rebuilt after a resumed run.
    """

    def __init__(
        self,
        d_model: int,
        n_clusters: int = 4,
        pool_size: int = 16,
        random_state: int = 42,
        n_iters: int = 20,
    ):
        super().__init__()
        if n_clusters < 1:
            raise ValueError("n_clusters must be positive")
        if pool_size < n_clusters:
            raise ValueError("pool_size must be at least n_clusters")
        self.d_model = d_model
        self.n_clusters = n_clusters
        self.pool_size = pool_size
        self.random_state = random_state
        self.n_iters = n_iters
        self.state_pool: deque[Tensor] = deque(maxlen=pool_size)
        # Keep the latest centers tensor-compatible with UniKT's checkpoint
        # callback. The learner-sequence pool remains runtime state and is
        # rebuilt during a resumed training run.
        self.register_buffer("centers", torch.zeros(n_clusters, d_model))
        self.register_buffer("has_centers", torch.tensor(False, dtype=torch.bool))

    def _fit_centers(self) -> Tensor | None:
        if not self.state_pool:
            return self.centers.detach().cpu() if self.has_centers.item() else None
        points = torch.cat(list(self.state_pool), dim=0).float().cpu()
        if points.size(0) < self.n_clusters:
            return self.centers.detach().cpu() if self.has_centers.item() else None

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.random_state)
        initial_idx = torch.randperm(points.size(0), generator=generator)[
            : self.n_clusters
        ]
        centers = points[initial_idx].clone()

        for _ in range(self.n_iters):
            distances = torch.cdist(points, centers).square()
            labels = distances.argmin(dim=1)
            updated = centers.clone()
            for cluster_id in range(self.n_clusters):
                members = points[labels == cluster_id]
                if members.numel():
                    updated[cluster_id] = members.mean(dim=0)
            if torch.allclose(updated, centers, rtol=1e-5, atol=1e-6):
                centers = updated
                break
            centers = updated

        self.centers.copy_(centers.to(self.centers.device))
        self.has_centers.fill_(True)
        return centers

    def forward(
        self,
        learning_state: Tensor,
        valid_mask: Tensor,
        update_pool: bool,
    ) -> Tensor:
        """Assign current states to historical centers.

        Returns labels with ``-1`` at padded positions. The current batch is
        appended only after assignment, so the current batch does not affect
        center fitting for its own assignments.
        """

        batch_size, seq_len, _ = learning_state.shape
        labels = torch.full(
            (batch_size, seq_len),
            -1,
            dtype=torch.long,
            device=learning_state.device,
        )

        centers = self._fit_centers()
        if centers is not None and valid_mask.any():
            current = learning_state[valid_mask].detach().float().cpu()
            current_labels = torch.cdist(current, centers).square().argmin(dim=1)
            labels[valid_mask] = current_labels.to(labels.device)

        if update_pool:
            for sequence, sequence_mask in zip(learning_state, valid_mask, strict=True):
                current_sequence = sequence[sequence_mask].detach().float().cpu()
                if current_sequence.numel():
                    self.state_pool.append(current_sequence)

        return labels


def _masked_softmax(logits: Tensor, valid_mask: Tensor) -> Tensor:
    """Softmax with exact zeros outside the valid support."""

    floor = torch.finfo(logits.dtype).min
    masked_logits = logits.masked_fill(~valid_mask, floor)
    weights = torch.softmax(masked_logits, dim=-1)
    return weights.masked_fill(~valid_mask, 0.0)


class LearningStateEnhancedKnowledgeExtractor(nn.Module):
    """LEK module implementing Eq. (13)–(16)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(
        self,
        query_exercise: Tensor,
        key_exercise: Tensor,
        query_state: Tensor,
        key_state: Tensor,
        values: Tensor,
        cluster_labels: Tensor,
        valid_key: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        batch_size, seq_len, d_model = query_exercise.shape
        if d_model != self.d_model:
            raise ValueError("LEK feature dimension does not match d_model")

        causal = torch.ones(
            seq_len,
            seq_len,
            dtype=torch.bool,
            device=query_exercise.device,
        ).tril()
        exercise_mask = causal.unsqueeze(0) & valid_key.unsqueeze(1)

        exercise_logits = torch.matmul(
            query_exercise,
            key_exercise.transpose(1, 2),
        ) / math.sqrt(d_model)
        exercise_attention = _masked_softmax(exercise_logits, exercise_mask)

        beta = torch.matmul(query_state, key_state.transpose(1, 2)) / math.sqrt(d_model)
        labels_valid = cluster_labels.ge(0)
        same_cluster = cluster_labels.unsqueeze(2).eq(cluster_labels.unsqueeze(1))
        state_mask = (
            exercise_mask
            & same_cluster
            & labels_valid.unsqueeze(1)
            & labels_valid.unsqueeze(2)
        )
        state_attention = _masked_softmax(beta, state_mask)

        gamma = exercise_attention + state_attention
        knowledge_state = torch.matmul(gamma, values)
        return knowledge_state, gamma, exercise_attention, state_attention


class IRTEmbedding(nn.Module):
    """IRT-based exercise and interaction feature embedding."""

    def __init__(
        self,
        num_questions: int,
        num_skills: int,
        d_model: int,
        method: EmbeddingMethod,
        guess_probability: float,
        guessing_in_eval: bool,
    ):
        super().__init__()
        self.method = method
        self.d_model = d_model
        self.guess_probability = guess_probability
        self.guessing_in_eval = guessing_in_eval

        self.concept_embed = nn.Embedding(num_skills, d_model)
        self.concept_variation_embed = nn.Embedding(num_skills, d_model)
        self.response_embed = nn.Embedding(2, d_model)
        self.response_variation_embed = nn.Embedding(2, d_model)

        if method != "none":
            self.difficulty_embed = nn.Embedding(num_questions + 1, 1, padding_idx=0)
            self.discrimination_embed = nn.Embedding(
                num_questions + 1, d_model, padding_idx=0
            )
            self.w1 = nn.Linear(2 * d_model, d_model)
            self.w2 = nn.Linear(2 * d_model, d_model)
            if method in {"2pl", "3pl"}:
                self.w3 = nn.Linear(d_model, d_model)
                self.w4 = nn.Linear(2 * d_model, d_model)
                self.w5 = nn.Linear(2 * d_model, d_model)
            if method == "3pl":
                self.w6 = nn.Linear(2 * d_model, d_model)

    def _guess_feature(self, concept: Tensor) -> Tensor:
        next_concept = self.concept_embed(concept[:, 1:])
        if not self.training and not self.guessing_in_eval:
            return F.pad(next_concept, (0, 0, 0, 1))
        random_response = self.response_embed(
            torch.randint(
                0,
                2,
                next_concept.shape[:2],
                device=concept.device,
            )
        )
        gate = (
            torch.rand(next_concept.shape[:2], device=concept.device)
            < self.guess_probability
        ).unsqueeze(-1)
        guess = next_concept + random_response * gate
        return F.pad(guess, (0, 0, 0, 1))

    def forward(
        self,
        concept: Tensor,
        response: Tensor,
        pid: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        concept = concept.clamp_min(0)
        response = response.clamp(0, 1)
        base_concept = self.concept_embed(concept)
        concept_variation = self.concept_variation_embed(concept)
        base_interaction = base_concept + self.response_embed(response)
        interaction_variation = concept_variation + self.response_variation_embed(
            response
        )

        if self.method == "none" or pid is None:
            return base_concept, base_interaction

        pid = pid.clamp_min(0)
        difficulty = self.difficulty_embed(pid).expand(-1, -1, self.d_model)
        if self.method == "1pl":
            exercise = self.w1(
                torch.cat([base_concept, difficulty * concept_variation], dim=-1)
            )
            interaction = self.w2(
                torch.cat(
                    [base_interaction, difficulty * interaction_variation], dim=-1
                )
            )
            return exercise, interaction

        discrimination = self.w3(self.discrimination_embed(pid))
        irt_context = torch.cat([difficulty, discrimination], dim=-1)
        exercise = base_concept + self.w4(irt_context) * concept_variation

        if self.method == "2pl":
            interaction = (
                base_interaction + self.w5(irt_context) * interaction_variation
            )
        else:
            interaction = (
                base_interaction
                + self.w6(irt_context) * interaction_variation
                + self._guess_feature(concept)
            )
        return exercise, interaction


class LSKT(nn.Module):
    """Learning States enhanced Knowledge Tracing network."""

    def __init__(
        self,
        num_questions: int,
        num_skills: int,
        d_model: int = 128,
        d_fc: int = 256,
        dropout: float = 0.2,
        embedding_method: EmbeddingMethod = "3pl",
        num_clusters: int = 4,
        pool_size: int = 16,
        lse_kernel_size: int = 3,
        guess_probability: float = 0.5,
        guessing_in_eval: bool = False,
        random_state: int = 42,
    ):
        super().__init__()
        self.num_questions = num_questions
        self.num_skills = num_skills
        self.d_model = d_model
        self.n_pid = num_questions
        self.embedding_method = embedding_method

        self.embedding = IRTEmbedding(
            num_questions=num_questions,
            num_skills=num_skills,
            d_model=d_model,
            method=embedding_method,
            guess_probability=guess_probability,
            guessing_in_eval=guessing_in_eval,
        )
        self.lse = LearningStateExtractor(
            d_model=d_model,
            channels=(64, 64, 128),
            kernel_size=lse_kernel_size,
            dropout=dropout,
        )
        self.clusterer = LearningStateClusterer(
            d_model=d_model,
            n_clusters=num_clusters,
            pool_size=pool_size,
            random_state=random_state,
        )
        self.lek = LearningStateEnhancedKnowledgeExtractor(d_model)
        self.w7 = nn.Linear(2 * d_model, d_model)
        self.predictor = nn.Sequential(
            nn.Linear(2 * d_model, d_fc),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fc, d_fc // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fc // 2, 1),
        )

    def predict(
        self,
        sequence: Tensor,
        response: Tensor,
        mask: Tensor,
        pid_data: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        batch_size, seq_len = sequence.shape
        if seq_len < 2:
            return (
                torch.zeros(
                    (batch_size, seq_len),
                    dtype=torch.float32,
                    device=sequence.device,
                ),
                {},
            )

        exercise, interaction = self.embedding(sequence, response, pid_data)
        learning_state = self.lse(interaction)

        exercise_history = exercise[:, :-1]
        exercise_query = exercise[:, 1:]
        interaction_history = interaction[:, :-1]
        state_history = learning_state[:, :-1]
        history_mask = mask[:, :-1].bool()

        labels = self.clusterer(
            state_history,
            history_mask,
            update_pool=self.training,
        )
        knowledge_state, gamma, exercise_attention, state_attention = self.lek(
            query_exercise=exercise_query,
            key_exercise=exercise_history,
            query_state=state_history,
            key_state=state_history,
            values=interaction_history,
            cluster_labels=labels,
            valid_key=history_mask,
        )

        fusion_state = self.w7(torch.cat([knowledge_state, state_history], dim=-1))
        next_logits = self.predictor(
            torch.cat([fusion_state, exercise_query], dim=-1)
        ).squeeze(-1)
        logits = torch.zeros(
            (batch_size, seq_len),
            dtype=next_logits.dtype,
            device=next_logits.device,
        )
        logits[:, 1:] = next_logits
        probabilities = torch.sigmoid(logits)

        return probabilities, {
            "exercise": exercise,
            "interaction": interaction,
            "learning_state": learning_state,
            "knowledge_state": knowledge_state,
            "fusion_state": fusion_state,
            "cluster_labels": labels,
            "gamma": gamma,
            "exercise_attention": exercise_attention,
            "state_attention": state_attention,
        }

    def forward(
        self,
        sequence: Tensor,
        response: Tensor,
        mask: Tensor | None = None,
        pid_data: Tensor | None = None,
    ) -> Tensor:
        if mask is None:
            mask = torch.ones_like(sequence, dtype=torch.bool)
        probabilities, _ = self.predict(sequence, response, mask, pid_data)
        return probabilities


__all__ = [
    "LSKT",
    "IRTEmbedding",
    "LearningStateExtractor",
    "LearningStateClusterer",
    "LearningStateEnhancedKnowledgeExtractor",
]
