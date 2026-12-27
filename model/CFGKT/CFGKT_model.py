"""State-aware coarse-fine-grained knowledge tracing model."""

import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """Multi-head attention."""

    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        dropout: float,
        kq_same: bool = True,
    ):
        super().__init__()
        if emb_size % num_heads != 0:
            raise ValueError("emb_size must be divisible by num_heads")
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_size = emb_size // num_heads
        self.kq_same = kq_same
        self.key_projection = nn.Linear(emb_size, emb_size)
        self.value_projection = nn.Linear(emb_size, emb_size)
        self.query_projection = None if kq_same else nn.Linear(emb_size, emb_size)
        self.output_projection = nn.Linear(emb_size, emb_size)
        self.dropout = nn.Dropout(dropout)
        self.gammas = nn.Parameter(torch.zeros(num_heads, 1, 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.key_projection.weight)
        nn.init.xavier_uniform_(self.value_projection.weight)
        nn.init.zeros_(self.key_projection.bias)
        nn.init.zeros_(self.value_projection.bias)
        if self.query_projection is not None:
            nn.init.xavier_uniform_(self.query_projection.weight)
            nn.init.zeros_(self.query_projection.bias)
        nn.init.xavier_uniform_(self.gammas)
        nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        query_input: torch.Tensor,
        key_input: torch.Tensor,
        value_input: torch.Tensor,
        allowed_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = query_input.size(0)
        query_projection = (
            self.key_projection
            if self.query_projection is None
            else self.query_projection
        )
        query = query_projection(query_input).view(
            batch_size, -1, self.num_heads, self.head_size
        )
        key = self.key_projection(key_input).view(
            batch_size, -1, self.num_heads, self.head_size
        )
        value = self.value_projection(value_input).view(
            batch_size, -1, self.num_heads, self.head_size
        )
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        with torch.no_grad():
            scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(
                self.head_size
            )
            mask = allowed_mask.to(dtype=torch.bool, device=scores.device)
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
            attended = torch.matmul(weights, value)
            attended = (
                attended.transpose(1, 2)
                .contiguous()
                .view(batch_size, -1, self.emb_size)
            )
        return self.output_projection(attended)


class TransformerLayer(nn.Module):
    """Transformer attention and feed-forward layer."""

    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        d_ff: int,
        dropout: float,
        kq_same: bool,
    ):
        super().__init__()
        self.attention = MultiHeadAttention(
            emb_size, num_heads, dropout, kq_same=kq_same
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(emb_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(emb_size, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, emb_size),
        )
        self.feed_forward_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(emb_size)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        allow_current: bool,
        apply_feed_forward: bool,
    ) -> torch.Tensor:
        seq_len = query.size(1)
        diagonal = 1 if allow_current else 0
        blocked = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=query.device),
            diagonal=diagonal,
        )
        attended = self.attention(query, key, value, ~blocked)
        hidden = self.attention_norm(query + self.attention_dropout(attended))
        if not apply_feed_forward:
            return hidden
        feed_forward = self.feed_forward(hidden)
        return self.feed_forward_norm(hidden + self.feed_forward_dropout(feed_forward))


class CoarseGrainedBlock(nn.Module):
    """Alternating decoder, encoder, and cross-attention blocks."""

    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        n_blocks: int,
        d_ff: int,
        dropout: float,
        kq_same: bool,
    ):
        super().__init__()
        self.decoder_blocks = nn.ModuleList(
            [
                TransformerLayer(emb_size, num_heads, d_ff, dropout, kq_same=kq_same)
                for _ in range(n_blocks)
            ]
        )
        self.encoder_cross_blocks = nn.ModuleList(
            [
                TransformerLayer(emb_size, num_heads, d_ff, dropout, kq_same=kq_same)
                for _ in range(n_blocks * 2)
            ]
        )

    def forward(self, exercise: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
        response_context = response
        for block in self.decoder_blocks:
            response_context = block(
                response_context,
                response_context,
                response_context,
                allow_current=True,
                apply_feed_forward=True,
            )

        exercise_context = exercise
        for index, block in enumerate(self.encoder_cross_blocks):
            if index % 2 == 0:
                exercise_context = block(
                    exercise_context,
                    exercise_context,
                    exercise_context,
                    allow_current=True,
                    apply_feed_forward=False,
                )
            else:
                exercise_context = block(
                    exercise_context,
                    response_context,
                    response_context,
                    allow_current=False,
                    apply_feed_forward=True,
                )
        return exercise_context


class ExperienceAcquisition(nn.Module):
    """Recurrent experience acquisition with a one-step shift."""

    def __init__(self, emb_size: int):
        super().__init__()
        self.initial_experience = nn.Parameter(torch.empty(1, emb_size))
        self.gate_projection = nn.Linear(2 * emb_size, emb_size)
        self.knowledge_projection = nn.Linear(2 * emb_size, emb_size)
        self.reset_projection = nn.Linear(2 * emb_size, emb_size)
        nn.init.xavier_uniform_(self.initial_experience)

    def forward(
        self,
        exercise: torch.Tensor,
        response: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = exercise.shape
        experience = self.initial_experience.expand(batch_size, -1)
        previous_exercise = torch.cat(
            [torch.zeros_like(exercise[:, :1]), exercise[:, :-1]], dim=1
        )
        previous_response = torch.cat(
            [torch.zeros_like(response[:, :1]), response[:, :-1]], dim=1
        )
        states = [experience.unsqueeze(1)]
        for step in range(1, seq_len):
            interaction = torch.cat(
                [previous_response[:, step], previous_exercise[:, step]], dim=-1
            )
            gate = torch.sigmoid(self.gate_projection(interaction))
            knowledge = torch.tanh(self.knowledge_projection(interaction))
            gain = gate * knowledge
            reset = torch.sigmoid(self.reset_projection(interaction))
            experience = reset * experience + (1.0 - reset) * gain
            states.append(experience.unsqueeze(1))
        return torch.cat(states, dim=1)


class ExternalMemory(nn.Module):
    """External memory returning the state before the current update."""

    def __init__(self, emb_size: int, memory_size: int):
        super().__init__()
        self.dynamic_memory = nn.Parameter(torch.empty(memory_size, emb_size))
        self.erase_projection = nn.Linear(emb_size, emb_size)
        self.add_projection = nn.Linear(emb_size, emb_size)
        nn.init.kaiming_normal_(self.dynamic_memory)

    def forward(
        self,
        exercise: torch.Tensor,
        candidate: torch.Tensor,
        static_memory: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = exercise.shape
        memory = self.dynamic_memory.unsqueeze(0).expand(batch_size, -1, -1)
        weights = torch.softmax(
            torch.matmul(exercise, static_memory.transpose(0, 1)), dim=-1
        )
        erase = torch.sigmoid(self.erase_projection(candidate))
        add = torch.tanh(self.add_projection(candidate))

        states = [memory]
        for step in range(seq_len):
            step_weight = weights[:, step].unsqueeze(-1)
            step_erase = erase[:, step].unsqueeze(1)
            step_add = add[:, step].unsqueeze(1)
            memory = memory * (1.0 - step_weight * step_erase)
            memory = memory + step_weight * step_add
            states.append(memory)
        states_before_update = torch.stack(states, dim=1)[:, :-1]
        return (weights.unsqueeze(-1) * states_before_update).sum(dim=-2)


class StateFusionAttention(nn.Module):
    """State-fusion selection attention."""

    def __init__(self, emb_size: int, num_heads: int):
        super().__init__()
        if emb_size % num_heads != 0:
            raise ValueError("emb_size must be divisible by num_heads")
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.head_size = emb_size // num_heads
        self.query_projection = nn.Linear(emb_size, emb_size)
        self.key_projection = nn.Linear(emb_size, emb_size)
        self.value_projection = nn.Linear(emb_size, emb_size)
        self.output_projection = nn.Linear(emb_size, emb_size)
        nn.init.xavier_uniform_(self.query_projection.weight)
        nn.init.xavier_uniform_(self.key_projection.weight)
        nn.init.xavier_uniform_(self.value_projection.weight)

    def forward(
        self,
        fine_state: torch.Tensor,
        coarse_state: torch.Tensor,
        response: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = fine_state.shape
        query = self.query_projection(fine_state)
        key = self.key_projection(coarse_state)
        value = self.value_projection(response)
        query = query.view(
            batch_size, seq_len, self.num_heads, self.head_size
        ).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.num_heads, self.head_size).transpose(
            1, 2
        )
        value = value.view(
            batch_size, seq_len, self.num_heads, self.head_size
        ).transpose(1, 2)

        allowed = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=fine_state.device)
        )
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_size)
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * allowed.to(scores.dtype)
        row_counts = torch.arange(
            1, seq_len + 1, device=fine_state.device, dtype=scores.dtype
        )
        row_average = allowed.to(scores.dtype) / row_counts.view(1, -1, 1)
        selected_scores = torch.where(weights >= row_average, weights, 0.0)
        output = torch.matmul(selected_scores, value)
        output = (
            output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.emb_size)
        )
        return self.output_projection(output)


class CFGKT(nn.Module):
    """State-aware coarse-fine-grained knowledge tracing model."""

    def __init__(
        self,
        num_questions: int,
        num_concepts: int,
        emb_size: int = 256,
        n_blocks: int = 4,
        num_heads: int = 8,
        dropout: float = 0.05,
        d_ff: int = 1024,
        final_fc_dim: int = 512,
        memory_size: int = 60,
        max_response_time: int = 300,
        max_interval: int = 1440,
    ):
        super().__init__()
        if num_heads <= 0 or emb_size % num_heads != 0:
            raise ValueError("emb_size must be divisible by a positive num_heads")

        self.model_name = "cfgkt"
        self.emb_size = emb_size
        self.num_questions = num_questions
        self.num_concepts = num_concepts
        self.max_response_time = max_response_time
        self.max_interval = max_interval

        self.difficult_param = nn.Embedding(num_questions + 1, 1)
        self.concept_embedding = nn.Embedding(num_concepts + 1, emb_size)
        self.exercise_discrepancy = nn.Embedding(num_concepts + 1, emb_size)
        self.response_embedding = nn.Embedding(2 * (num_concepts + 1), emb_size)
        self.response_discrepancy = nn.Embedding(2 * (num_concepts + 1), emb_size)
        self.response_time_embedding = nn.Embedding(
            max_response_time + 2, emb_size, padding_idx=max_response_time + 1
        )
        self.interval_embedding = nn.Embedding(
            max_interval + 2, emb_size, padding_idx=max_interval + 1
        )
        self.exercise_projection = nn.Linear(3 * emb_size, emb_size)
        self.response_projection = nn.Linear(3 * emb_size, emb_size)

        self.coarse_block = CoarseGrainedBlock(
            emb_size,
            num_heads,
            n_blocks,
            d_ff,
            dropout,
            kq_same=True,
        )
        self.experience_acquisition = ExperienceAcquisition(emb_size)

        self.static_memory = nn.Parameter(torch.empty(memory_size, emb_size))
        self.coarse_memory = ExternalMemory(emb_size, memory_size)
        self.fine_memory = ExternalMemory(emb_size, memory_size)
        nn.init.kaiming_normal_(self.static_memory)

        self.state_fusion = StateFusionAttention(emb_size, num_heads)
        self.final_attention = nn.MultiheadAttention(
            embed_dim=emb_size,
            num_heads=4,
            dropout=dropout,
            batch_first=True,
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(2 * emb_size, final_fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(final_fc_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Initialize the difficulty parameters at zero.
        with torch.no_grad():
            self.difficult_param.weight.zero_()
            self.concept_embedding.weight[0].zero_()
            self.exercise_discrepancy.weight[0].zero_()
            self.response_embedding.weight[0].zero_()
            self.response_discrepancy.weight[0].zero_()
            self.response_time_embedding.weight[-1].zero_()
            self.interval_embedding.weight[-1].zero_()

    def _embed_inputs(
        self,
        question: torch.Tensor,
        response: torch.Tensor,
        concept: torch.Tensor,
        response_time: torch.Tensor,
        interval: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mask is None:
            valid = torch.ones_like(question, dtype=torch.bool)
        else:
            valid = mask.to(torch.bool)
        question_id = torch.where(
            valid,
            question.clamp(0, self.num_questions - 1),
            torch.full_like(question, self.num_questions),
        )
        concept_id = torch.where(
            valid,
            concept.clamp(0, self.num_concepts),
            torch.zeros_like(concept),
        )
        answer = response.to(torch.long).clamp(0, 1)
        difficulty = self.difficult_param(question_id)
        concept_embed = self.concept_embedding(concept_id)
        exercise_discrepancy = self.exercise_discrepancy(concept_id)
        response_index = concept_id + answer * (self.num_concepts + 1)
        response_embed = self.response_embedding(response_index)
        response_discrepancy = self.response_discrepancy(response_index)
        concept_discrepancy = self.exercise_discrepancy(concept_id)
        response_embed = response_embed + concept_embed
        exercise = concept_embed + difficulty * exercise_discrepancy
        response = response_embed + difficulty * (
            response_discrepancy + concept_discrepancy
        )

        response_time = response_time.clamp(0, self.max_response_time + 1)
        interval = interval.clamp(0, self.max_interval + 1)
        response_time_embed = self.response_time_embedding(response_time)
        interval_embed = self.interval_embedding(interval)
        exercise = self.exercise_projection(
            torch.cat([exercise, response_time_embed, interval_embed], dim=-1)
        )
        response = self.response_projection(
            torch.cat([response, response_time_embed, interval_embed], dim=-1)
        )
        return exercise, response

    def forward(
        self,
        question: torch.Tensor,
        response: torch.Tensor,
        concept: torch.Tensor,
        response_time: torch.Tensor,
        interval: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        exercise, response_repr = self._embed_inputs(
            question,
            response,
            concept,
            response_time,
            interval,
            mask,
        )
        coarse_state = self.coarse_block(exercise, response_repr)
        experience_state = self.experience_acquisition(exercise, response_repr)
        coarse_state = self.coarse_memory(exercise, coarse_state, self.static_memory)
        experience_state = self.fine_memory(
            exercise, experience_state, self.static_memory
        )

        response_shift = torch.cat(
            [torch.zeros_like(response_repr[:, :1]), response_repr[:, :-1]], dim=1
        )
        fused_state = self.state_fusion(experience_state, coarse_state, response_shift)
        attention_mask = torch.triu(
            torch.ones(
                fused_state.size(1),
                fused_state.size(1),
                dtype=torch.bool,
                device=fused_state.device,
            ),
            diagonal=1,
        )
        fused_state, _ = self.final_attention(
            experience_state,
            fused_state,
            response_shift,
            attn_mask=attention_mask,
            need_weights=False,
        )
        prediction_input = torch.cat([fused_state, exercise], dim=-1)
        full_predictions = torch.sigmoid(
            self.prediction_head(prediction_input)
        ).squeeze(-1)
        return full_predictions[:, 1:]
