from dataclasses import field

import torch

from utils.config import ModelConfig
from utils.core import get_logger, register_model_config, register_trainer
from utils.training import BaseTrainer, RuntimeComponents

logger = get_logger(__name__)

__all__ = ["BDGKTTrainer", "BDGKTConfig"]


@register_model_config("BDGKT")
class BDGKTConfig(ModelConfig):
    """BDGKT model configuration.

    Args:
        hidden_dim: Hidden layer dimension.
        layer_num: Number of GNN layers.
        drop1: Feature dropout rate.
        drop2: Attention dropout rate.
        question_max_length: Student history length l_s.
        student_max_length: Top similar students per question l_q.
        target_max_length: Extended target history l_t (defaults to l_s).
        learning_rate: Learning rate.
        weight_decay: Weight decay.
        batch_size: Batch size.
        epochs: Number of training epochs.
    """

    hidden_dim: int = field(
        default=128,
        metadata={"optuna": {"type": "categorical", "choices": [64, 128, 256]}},
    )
    layer_num: int = field(
        default=2,
        metadata={"optuna": {"type": "int", "low": 1, "high": 4}},
    )
    drop1: float = field(
        default=0.3,
        metadata={"optuna": {"type": "float", "low": 0.0, "high": 0.5}},
    )
    drop2: float = field(
        default=0.3,
        metadata={"optuna": {"type": "float", "low": 0.0, "high": 0.5}},
    )
    question_max_length: int = 20
    student_max_length: int = 5
    target_max_length: int | None = None
    learning_rate: float = field(
        default=0.001,
        metadata={"optuna": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}},
    )
    weight_decay: float = field(
        default=1e-4,
        metadata={"optuna": {"type": "float", "low": 1e-6, "high": 1e-3, "log": True}},
    )
    batch_size: int = field(
        default=2000,
        metadata={"optuna": {"type": "categorical", "choices": [1000, 2000, 4000]}},
    )
    epochs: int = 100


@register_trainer("BDGKT")
class BDGKTTrainer(BaseTrainer):
    """One scored interaction per sampled subgraph."""

    def build_components(self, rc, data_src) -> RuntimeComponents:
        from model.BDGKT.BDGKT_data import BDGKTModelData
        from model.BDGKT.BDGKT_model import BDGKT

        data = BDGKTModelData(data_src, cache=rc.general.cache)
        train, val, test = data.prepare_data(rc)
        m = rc.model
        model = BDGKT(
            data_src.get_metadata("num_users"),
            data_src.get_metadata("num_questions"),
            data_src.get_metadata("num_skills"),
            m,
        )
        return RuntimeComponents(
            model=model,
            optimizer=torch.optim.Adam(
                model.parameters(), lr=m.learning_rate, weight_decay=m.weight_decay
            ),
            loss_fn=torch.nn.BCELoss(),
            train_data=train,
            val_data=val,
            test_data=test,
            collate_fn=train.dataset.collate,
        )

    def forward_pass(self, batch_data):
        labels, blocks = batch_data
        blocks = [
            {key: self._move_tensor_to_device(value) for key, value in block.items()}
            for block in blocks
        ]
        pred = self.model(blocks)
        return {
            "y_hat": pred,
            "y_label": self._move_tensor_to_device(labels, pred.dtype),
            "y_predict": self._generate_binary_predictions(pred, threshold=0.5),
            "y_score": pred,
            "y_prob": pred,
        }
