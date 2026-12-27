"""Question-level data preparation for the LSKT model."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset
from typing_extensions import override

from utils.core import get_logger
from utils.data_process import DataSource
from utils.model_data import QuestionModelData

logger = get_logger(__name__)

ConceptReduction = Literal["first", "error"]


def select_question_concepts(
    skills: np.ndarray,
    valid_mask: np.ndarray,
    policy: ConceptReduction = "first",
) -> np.ndarray:
    """Reduce each question event to one explicit concept ID.

    LSKT uses one concept ``c_t`` per event. UniKT stores the original KC
    annotations as ``[N, T, K]``. The data path therefore chooses a policy
    before model input construction. ``first`` follows the common UniKT
    reduction and logs the number of multi-KC events. ``error`` is available
    when the dataset is expected to contain one KC per question.
    """

    if policy not in {"first", "error"}:
        raise ValueError(f"Unsupported concept_reduction policy: {policy}")
    if skills.ndim != 3:
        raise ValueError(f"Expected skills with shape [N,T,K], got {skills.shape}")

    valid_skill_count = (skills >= 0).sum(axis=-1)
    multi_kc = (valid_skill_count > 1) & valid_mask
    multi_count = int(multi_kc.sum())
    if multi_count and policy == "error":
        raise ValueError(
            "LSKT requires one concept per question event, but found "
            f"{multi_count} valid multi-KC events. Set concept_reduction=first "
            "to apply an explicit first-KC reduction."
        )
    if multi_count:
        logger.warning(
            "LSKT question-level data contains %d multi-KC events. "
            "Using the first annotated KC explicitly because "
            "concept_reduction=first.",
            multi_count,
        )

    concepts = skills[..., 0].astype(np.int64, copy=True)
    concepts[concepts < 0] = 0
    return concepts


class LSKTDataset(Dataset):
    """Question-level samples consumed during training and validation."""

    def __init__(
        self,
        concepts: np.ndarray,
        responses: np.ndarray,
        masks: np.ndarray,
        questions: np.ndarray,
    ):
        self.concepts = concepts
        self.responses = responses
        self.masks = masks
        self.questions = questions

    def __len__(self) -> int:
        return len(self.concepts)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.concepts[idx], dtype=torch.long),
            torch.tensor(self.responses[idx], dtype=torch.long),
            torch.tensor(self.masks[idx], dtype=torch.bool),
            torch.tensor(self.questions[idx], dtype=torch.long),
        )


class LSKTModelData(QuestionModelData):
    """Prepare LSKT on the question interaction timeline.

    ``QuestionModelData`` is intentional here. The model event is
    ``(exercise/question, concept, response)`` and must preserve one row per
    question interaction through training, validation, truncation and test
    window construction.
    """

    def __init__(
        self,
        data_src: DataSource,
        concept_reduction: ConceptReduction = "first",
    ):
        super().__init__(data_src)
        self.concept_reduction = concept_reduction

    @override
    def prepare_data(self, rc: Any) -> tuple:
        sequences = self.load_sequences()
        partition = sequences.partition(rc.data.fold)
        concepts = select_question_concepts(
            sequences.skills,
            sequences.mask,
            policy=self.concept_reduction,
        )

        dataset = LSKTDataset(
            concepts,
            sequences.response,
            sequences.mask,
            sequences.question,
        )
        # Apply the standard K-fold train/validation/test partition.
        train_dataset, val_dataset, test_dataset = partition.apply(dataset)
        return train_dataset, val_dataset, test_dataset


__all__ = [
    "ConceptReduction",
    "LSKTDataset",
    "LSKTModelData",
    "select_question_concepts",
]
