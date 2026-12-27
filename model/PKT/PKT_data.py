"""Question-level data adapter for Progressive Knowledge Tracing."""

from typing import Any

import torch
from torch.utils.data import Dataset
from typing_extensions import override

from utils.model_data import QuestionModelData


class PKTDataset(Dataset):
    """Packed question sequences with the full concept annotation per item."""

    def __init__(self, questions, responses, masks, skills):
        self.questions = torch.from_numpy(questions).long()
        self.responses = torch.from_numpy(responses).long()
        self.masks = torch.from_numpy(masks).bool()
        self.skills = torch.from_numpy(skills).long()

    def __len__(self) -> int:
        return self.questions.shape[0]

    def __getitem__(self, index: int):
        return (
            self.questions[index],
            self.responses[index],
            self.masks[index],
            self.skills[index],
        )


class PKTModelData(QuestionModelData):
    """Prepare question sequences and preserve multi-concept annotations."""

    @override
    def prepare_data(self, rc: Any) -> tuple:
        sequences = self.load_sequences()
        dataset = PKTDataset(
            sequences.question,
            sequences.response,
            sequences.mask,
            sequences.skills,
        )
        train, val, test = sequences.partition(rc.data.fold).apply(dataset)
        return train, val, test
