from dataclasses import field

import torch

from utils.config import ModelConfig
from utils.core import get_logger, register_model_config, register_trainer
from utils.training import BaseTrainer, RuntimeComponents

logger = get_logger(__name__)

__all__ = ["ClusterKTTrainer", "ClusterKTConfig"]


@register_model_config("ClusterKT")
class ClusterKTConfig(ModelConfig):
    """Online clusters with answer times in seconds and elapsed times in minutes."""

    d_model: int = field(
        default=256,
        metadata={"optuna": {"type": "categorical", "choices": [128, 256]}},
    )
    n_blocks: int = field(
        default=1,
        metadata={"optuna": {"type": "int", "low": 1, "high": 4}},
    )
    n_heads: int = field(
        default=8,
        metadata={"optuna": {"type": "categorical", "choices": [4, 8, 16]}},
    )
    dropout: float = field(
        default=0.05,
        metadata={"optuna": {"type": "float", "low": 0.0, "high": 0.5}},
    )
    d_ff: int = 1024
    cluster_size: int = field(
        default=10,
        metadata={
            "optuna": {"type": "categorical", "choices": [10, 20, 30, 40, 50, 60]}
        },
    )
    n_st: int = 300
    n_et: int = 1440
    cluster_loss_weight: float = 0.001
    epochs: int = 100
    learning_rate: float = field(
        default=1e-3,
        metadata={"optuna": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True}},
    )
    lr_decay: float = 0.1
    # categorical so the default 0.0 stays inside the space
    weight_decay: float = field(
        default=0.0,
        metadata={
            "optuna": {"type": "categorical", "choices": [0.0, 1e-5, 1e-4, 1e-3]}
        },
    )
    batch_size: int = field(
        default=64,
        metadata={"optuna": {"type": "categorical", "choices": [32, 64, 128]}},
    )


@register_trainer("ClusterKT")
class ClusterKTTrainer(BaseTrainer):
    """ClusterKT model trainer."""

    def build_components(self, rc, data_src) -> RuntimeComponents:
        from model.ClusterKT.ClusterKT_data import ClusterKTModelData
        from model.ClusterKT.ClusterKT_model import ClusterKT

        train, val, test = ClusterKTModelData(data_src).prepare_data(rc)
        m = rc.model
        model = ClusterKT(
            data_src.get_metadata("num_skills"),
            data_src.get_metadata("num_questions"),
            m,
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=m.learning_rate, weight_decay=m.weight_decay
        )
        return RuntimeComponents(
            model=model,
            optimizer=optimizer,
            loss_fn=torch.nn.BCEWithLogitsLoss(),
            lr_scheduler=torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=4, gamma=m.lr_decay
            ),
            train_data=train,
            val_data=val,
            test_data=test,
        )

    def forward_pass(self, batch_data):
        data = tuple(self._move_tensor_to_device(x) for x in batch_data)
        response, mask = data[2:4]
        logits, cluster_loss = self.model(*data)
        y_hat, y_label, _ = self._extract_valid_predictions(
            logits, response, mask, same_position=True
        )
        y_hat, y_label = self._handle_empty_batch(y_hat, y_label)
        return {
            "y_hat": y_hat,
            "y_label": y_label,
            "y_predict": self._generate_binary_predictions(y_hat, threshold=0.0),
            "y_score": y_hat,
            "y_prob": torch.sigmoid(y_hat),
            "cluster_loss": cluster_loss,
        }

    def _compute_loss(self, outputs):
        prediction = self.loss(outputs["y_hat"], outputs["y_label"])
        # Normalize both sums in Eq. 24 by the same number of scored answers.
        auxiliary = outputs["cluster_loss"] / outputs["y_label"].numel()
        return prediction + self.run_config.model.cluster_loss_weight * auxiliary
