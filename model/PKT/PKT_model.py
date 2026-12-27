"""Progressive Knowledge Tracing network.

The implementation follows Sun et al. (2024) and keeps the three stages
explicitly separated.

1. Historical concept-answer and question-answer encoding
2. Concept mastery, question solving, and answering behavior decoding
3. Question-level prediction from the next item's associated concepts
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class PKT(nn.Module):
    """Progressive Knowledge Tracing with paper-aligned 2PLM decoding."""

    def __init__(
        self,
        num_questions: int,
        num_skills: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
        question_scale: float = 4.0,
        concept_reduction: str = "mean",
    ) -> None:
        super().__init__()
        if concept_reduction != "mean":
            raise ValueError("PKT uses masked mean concept aggregation")

        self.num_questions = num_questions
        self.num_skills = num_skills
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.question_scale = question_scale
        self.concept_reduction = concept_reduction

        # ID zero is reserved for padding. Valid IDs are shifted by one.
        self.encoder_skill_answer = nn.Embedding(
            2 * num_skills + 1,
            hidden_dim,
            padding_idx=0,
        )
        self.encoder_question_answer = nn.Embedding(
            2 * num_questions + 1,
            hidden_dim,
            padding_idx=0,
        )
        self.rnn = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.encoder_next_skill = nn.Embedding(
            num_skills + 1,
            hidden_dim,
            padding_idx=0,
        )
        self.encoder_next_question = nn.Embedding(
            num_questions + 1,
            hidden_dim,
            padding_idx=0,
        )

        full_dim = 2 * hidden_dim
        self.trans_l = nn.Linear(full_dim, num_skills)
        self.trans_diff = nn.Linear(hidden_dim, num_skills)
        self.trans_alpha = nn.Linear(hidden_dim, num_skills)
        self.trans_g = nn.Linear(full_dim, num_skills)
        self.trans_s = nn.Linear(full_dim, num_skills)

    def _reduce_skill_embeddings(
        self,
        embeddings: torch.Tensor,
        skills: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate embeddings for the concept set of each question."""
        valid = skills.ge(0).unsqueeze(-1)
        masked = embeddings * valid
        count = valid.sum(dim=-2).clamp_min(1)
        return masked.sum(dim=-2) / count

    def _shift_skill_ids(
        self, skills: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = skills.ge(0)
        safe = torch.where(valid, skills + 1, torch.zeros_like(skills))
        return safe, valid

    def _encode_history(
        self,
        question: torch.Tensor,
        response: torch.Tensor,
        skills: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        skill_ids, skill_valid = self._shift_skill_ids(skills)
        question_ids = torch.where(mask, question + 1, torch.zeros_like(question))

        skill_answer_ids = torch.where(
            skill_valid,
            skill_ids + response.unsqueeze(-1) * self.num_skills,
            torch.zeros_like(skill_ids),
        )
        question_answer_ids = question_ids + response * self.num_questions
        question_answer_ids = torch.where(
            mask,
            question_answer_ids,
            torch.zeros_like(question_answer_ids),
        )

        skill_answer = torch.sigmoid(self.encoder_skill_answer(skill_answer_ids))
        question_answer = torch.sigmoid(
            self.encoder_question_answer(question_answer_ids)
        )
        concept_answer = self._reduce_skill_embeddings(skill_answer, skills)
        return concept_answer * (1.0 + question_answer)

    def _encode_next_item(
        self,
        question: torch.Tensor,
        skills: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        skill_ids, skill_valid = self._shift_skill_ids(skills)
        question_ids = torch.where(mask, question + 1, torch.zeros_like(question))

        next_skill = self._reduce_skill_embeddings(
            self.encoder_next_skill(skill_ids),
            skills,
        )
        next_question = torch.sigmoid(self.encoder_next_question(question_ids))
        next_input = next_skill * (1.0 + next_question)
        concept_mask = F.one_hot(skills.clamp_min(0), num_classes=self.num_skills).to(
            next_input.dtype
        )
        concept_mask = (concept_mask * skill_valid.unsqueeze(-1)).amax(dim=-2)
        return next_input, next_question, concept_mask.bool()

    def forward(
        self,
        question: torch.Tensor,
        response: torch.Tensor,
        skills: torch.Tensor,
        mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Predict responses at positions ``1..S-1`` from positions ``0..S-2``."""
        history_question = question[:, :-1]
        history_response = response[:, :-1]
        history_skills = skills[:, :-1]
        history_mask = mask[:, :-1]

        next_question = question[:, 1:]
        next_skills = skills[:, 1:]
        next_mask = mask[:, 1:]

        rnn_input = self._encode_history(
            history_question,
            history_response,
            history_skills,
            history_mask,
        )
        state, _ = self.rnn(rnn_input)

        next_input, next_question_embedding, next_concept_mask = self._encode_next_item(
            next_question,
            next_skills,
            next_mask,
        )
        full_info = torch.cat([state, next_input], dim=-1)

        concept_mastery = torch.sigmoid(self.trans_l(full_info))
        difficulty = torch.sigmoid(self.trans_diff(next_question_embedding))
        discrimination = torch.sigmoid(self.trans_alpha(next_question_embedding))
        guessing = torch.sigmoid(self.trans_g(full_info))
        slipping = torch.sigmoid(self.trans_s(full_info))

        # Paper Eq. (5): sigmoid(4 * alpha * L_c - beta).
        question_solving = torch.sigmoid(
            self.question_scale * discrimination * concept_mastery - difficulty
        )
        prediction_all_concepts = (
            question_solving * (1.0 - slipping) + (1.0 - question_solving) * guessing
        )

        # The paper and the source code do not specify a scalar reducer for
        # multi-concept question probabilities. UniKT uses masked mean here so
        # the result remains a valid Bernoulli probability.
        concept_mask = next_concept_mask.to(prediction_all_concepts.dtype)
        concept_count = concept_mask.sum(dim=-1).clamp_min(1.0)
        prediction = (prediction_all_concepts * concept_mask).sum(
            dim=-1
        ) / concept_count

        return {
            "prediction": prediction,
            "prediction_all_concepts": prediction_all_concepts,
            "concept_mastery": concept_mastery,
            "difficulty": difficulty,
            "discrimination": discrimination,
            "question_solving": question_solving,
            "guessing": guessing,
            "slipping": slipping,
            "next_concept_mask": next_concept_mask,
        }
