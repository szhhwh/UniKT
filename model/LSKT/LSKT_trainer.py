"""UniKT trainer registration for the LSKT model."""

from dataclasses import field
from typing import Literal

import torch

from utils.config import ModelConfig
from utils.core import get_logger, register_model_config, register_trainer
from utils.training import BaseTrainer, RuntimeComponents

logger = get_logger(__name__)


@register_model_config("LSKT")
class LSKTConfig(ModelConfig):
    """Hyperparameters for the LSKT implementation."""

    d_model: int = field(
        default=128,
        metadata={"optuna": {"type": "categorical", "choices": [64, 128, 256]}},
    )
    d_fc: int = 256
    dropout: float = field(
        default=0.2,
        metadata={"optuna": {"type": "float", "low": 0.0, "high": 0.5}},
    )
    embedding_method: Literal["1pl", "2pl", "3pl", "none"] = "3pl"
    num_clusters: int = 4
    pool_size: int = 16
    lse_kernel_size: int = 3
    guess_probability: float = 0.5
    guessing_in_eval: bool = False
    concept_reduction: Literal["first", "error"] = "first"
    epochs: int = 100
    learning_rate: float = field(
        default=1e-3,
        metadata={"optuna": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True}},
    )
    weight_decay: float = 1e-5
    batch_size: int = field(
        default=16,
        metadata={"optuna": {"type": "categorical", "choices": [16, 32, 64]}},
    )


@register_trainer("LSKT")
class LSKTTrainer(BaseTrainer):
    """Trainer using UniKT's standard metrics and checkpoint lifecycle."""

    def build_components(self, rc, data_src) -> RuntimeComponents:
        from model.LSKT.LSKT_data import LSKTModelData
        from model.LSKT.LSKT_model import LSKT

        m = rc.model
        train_data, val_data, test_data = LSKTModelData(
            data_src,
            concept_reduction=m.concept_reduction,
        ).prepare_data(rc)
        metadata = data_src.get_metadata()

        logger.info(
            "Initializing LSKT with d_model=%s, embedding_method=%s, "
            "clusters=%s, pool_size=%s",
            m.d_model,
            m.embedding_method,
            m.num_clusters,
            m.pool_size,
        )
        model = LSKT(
            num_questions=metadata["num_questions"],
            num_skills=metadata["num_skills"],
            d_model=m.d_model,
            d_fc=m.d_fc,
            dropout=m.dropout,
            embedding_method=m.embedding_method,
            num_clusters=m.num_clusters,
            pool_size=m.pool_size,
            lse_kernel_size=m.lse_kernel_size,
            guess_probability=m.guess_probability,
            guessing_in_eval=m.guessing_in_eval,
            random_state=rc.general.seed,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=m.learning_rate,
            weight_decay=m.weight_decay,
        )
        return RuntimeComponents(
            model=model,
            optimizer=optimizer,
            loss_fn=torch.nn.BCELoss(),
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            max_clip_grad_norm=1.0,
        )

    @staticmethod
    def _build_pid_data(question: torch.Tensor) -> torch.Tensor:
        """Reserve zero for padding while keeping question 0 valid."""
        return question + 1

    @staticmethod
    def _extract_next_item_predictions(
        probabilities: torch.Tensor,
        response: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask[:, 1:]
        y_hat = torch.masked_select(probabilities[:, 1:], valid)
        y_label = torch.masked_select(response[:, 1:], valid).float()
        return y_hat, y_label

    def forward_pass(
        self, batch_data: tuple[torch.Tensor, ...]
    ) -> dict[str, torch.Tensor]:
        sequence, response, mask, question = batch_data
        sequence = self._move_tensor_to_device(sequence)
        response = self._move_tensor_to_device(response)
        mask = self._move_tensor_to_device(mask)
        question = self._move_tensor_to_device(question)

        pid_data = self._build_pid_data(question).masked_fill(~mask, 0)
        probabilities = self.model(sequence, response, mask, pid_data)
        y_hat, y_label = self._extract_next_item_predictions(
            probabilities, response, mask
        )
        y_hat, y_label = self._handle_empty_batch(y_hat, y_label)
        return {
            "y_hat": y_hat,
            "y_label": y_label,
            "y_predict": self._generate_binary_predictions(y_hat, threshold=0.5),
            "y_score": y_hat,
            "y_prob": y_hat,
        }


__all__ = ["LSKTConfig", "LSKTTrainer"]
