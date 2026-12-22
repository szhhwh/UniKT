"""Question sequences with post-response times for ClusterKT."""

import numpy as np
import torch
from torch.utils.data import TensorDataset

from utils.core import get_logger
from utils.model_data import QuestionModelData

logger = get_logger(__name__)


class ClusterKTModelData(QuestionModelData):
    def prepare_data(self, rc):
        seq = self.load_sequences(
            required=("timestamp",), optional=("ms_first_response",)
        )
        valid = seq.mask
        m = rc.model
        spent = np.full(valid.shape, m.n_st + 1, dtype=np.int64)
        elapsed = np.full(valid.shape, m.n_et + 1, dtype=np.int64)
        duration = seq.features.get("ms_first_response")
        if duration is not None:
            has_duration = valid & np.isfinite(duration) & (duration >= 0)
            spent[has_duration] = np.minimum(duration[has_duration] // 1000, m.n_st)
        gaps = np.diff(seq.features["timestamp"], axis=1)
        pair = valid[:, 1:] & valid[:, :-1] & np.isfinite(gaps) & (gaps >= 0)
        elapsed[:, 1:][pair] = np.minimum(gaps[pair] // 60000, m.n_et)

        dataset = TensorDataset(
            torch.from_numpy(seq.skills),
            torch.from_numpy(seq.question),
            torch.from_numpy(seq.response),
            torch.from_numpy(valid),
            torch.from_numpy(spent),
            torch.from_numpy(elapsed),
        )
        return seq.partition(rc.data.fold).apply(dataset)
