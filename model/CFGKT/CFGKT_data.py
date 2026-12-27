"""Question-level data preparation for CFGKT."""

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from typing_extensions import override

from utils.core import get_logger
from utils.model_data import QuestionModelData
from utils.model_data.packed_sequences import to_first_skill_ids

logger = get_logger(__name__)


class CFGKTDataset(Dataset):
    """Packed question, response, concept and temporal sequences."""

    def __init__(
        self,
        questions: np.ndarray,
        responses: np.ndarray,
        concepts: np.ndarray,
        response_times: np.ndarray,
        intervals: np.ndarray,
        masks: np.ndarray,
    ):
        self.questions = torch.from_numpy(questions).long()
        self.responses = torch.from_numpy(responses).long()
        self.concepts = torch.from_numpy(concepts).long()
        self.response_times = torch.from_numpy(response_times).long()
        self.intervals = torch.from_numpy(intervals).long()
        self.masks = torch.from_numpy(masks).bool()

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, index: int):
        return (
            self.questions[index],
            self.responses[index],
            self.concepts[index],
            self.response_times[index],
            self.intervals[index],
            self.masks[index],
        )


class CFGKTModelData(QuestionModelData):
    """Prepare CFGKT's question-level features."""

    def __init__(self, data_src, max_response_time: int, max_interval: int):
        super().__init__(data_src)
        self.max_response_time = max_response_time
        self.max_interval = max_interval

    @override
    def prepare_data(self, rc: Any) -> tuple:
        sequences = self.load_sequences(optional=("ms_first_response", "timestamp"))
        partition = sequences.partition(rc.data.fold)

        response_times, intervals = self._build_time_sequences(sequences)
        concepts = to_first_skill_ids(sequences.skills, offset=1)
        dataset = CFGKTDataset(
            sequences.question,
            sequences.response,
            concepts,
            response_times,
            intervals,
            sequences.mask,
        )
        train, val, test = partition.apply(dataset)
        logger.info(
            "CFGKT data prepared: train=%s, val=%s, test=%s",
            len(train),
            len(val),
            len(test),
        )
        return train, val, test

    def _build_time_sequences(self, sequences):
        valid = sequences.mask
        response_time_padding = self.max_response_time + 1
        interval_padding = self.max_interval + 1
        response_times = np.full(valid.shape, response_time_padding, dtype=np.int64)
        intervals = np.full(valid.shape, interval_padding, dtype=np.int64)

        if "ms_first_response" in sequences.features:
            milliseconds = np.nan_to_num(
                sequences.features["ms_first_response"].astype(np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            response_seconds = np.floor(milliseconds / 1000.0)
            response_seconds = np.clip(
                response_seconds, 0, self.max_response_time
            ).astype(np.int64)
            response_times[valid] = response_seconds[valid]

        if "timestamp" in sequences.features:
            timestamps = np.nan_to_num(
                sequences.features["timestamp"].astype(np.float64),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            differences = np.zeros_like(timestamps)
            differences[:, 1:] = timestamps[:, 1:] - timestamps[:, :-1]
            intervals_minutes = np.floor(differences / 60000.0)
            intervals_minutes = np.clip(intervals_minutes, 0, self.max_interval).astype(
                np.int64
            )
            intervals[valid] = intervals_minutes[valid]

        return response_times, intervals
