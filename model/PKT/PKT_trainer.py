"""UniKT trainer and configuration for Progressive Knowledge Tracing."""

from dataclasses import field
from typing import Literal

import torch
from torch import nn

from utils.config import ModelConfig
from utils.core import register_model_config, register_trainer
from utils.training import BaseTrainer, RuntimeComponents


@register_model_config("PKT")
class PKTConfig(ModelConfig):
    """Configuration for the paper-aligned PKT implementation."""

    hidden_dim: int = field(
        default=128,
        metadata={"optuna": {"type": "categorical", "choices": [64, 128, 256]}},
    )
    num_layers: int = 1
    dropout: float = field(
        default=0.0,
        metadata={"optuna": {"type": "float", "low": 0.0, "high": 0.5}},
    )
    question_scale: float = 4.0
    concept_reduction: Literal["mean"] = "mean"
    concept_forward_threshold: float = 0.7
    concept_backward_threshold: float = 0.3
    guessing_rate: float = 0.4
    slipping_rate: float = 0.4
    regularization_weight: float = 1.0
    epochs: int = 600
    learning_rate: float = field(
        default=1e-4,
        metadata={"optuna": {"type": "float", "low": 1e-5, "high": 1e-3, "log": True}},
    )
    weight_decay: float = 0.0
    batch_size: int = field(
        default=10,
        metadata={"optuna": {"type": "categorical", "choices": [10, 32, 64]}},
    )


@register_trainer("PKT")
class PKTTrainer(BaseTrainer):
    """Trainer with paper-style concept, guessing, and slipping penalties."""

    def build_components(self, rc, data_src) -> RuntimeComponents:
        from model.PKT.PKT_data import PKTModelData
        from model.PKT.PKT_model import PKT

        train, val, test = PKTModelData(data_src).prepare_data(rc)
        metadata = data_src.get_metadata()
        model = PKT(
            num_questions=metadata["num_questions"],
            num_skills=metadata["num_skills"],
            hidden_dim=rc.model.hidden_dim,
            num_layers=rc.model.num_layers,
            dropout=rc.model.dropout,
            question_scale=rc.model.question_scale,
            concept_reduction=rc.model.concept_reduction,
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=rc.model.learning_rate,
            weight_decay=rc.model.weight_decay,
        )
        return RuntimeComponents(
            model=model,
            optimizer=optimizer,
            # The source training code uses a summed BCE. Validation and test
            # losses are overridden below to remain mean-reduced in UniKT logs.
            loss_fn=nn.BCELoss(reduction="sum"),
            train_data=train,
            val_data=val,
            test_data=test,
        )

    def forward_pass(self, batch_data: tuple) -> dict[str, torch.Tensor]:
        question, response, mask, skills = (
            self._move_tensor_to_device(tensor) for tensor in batch_data
        )
        full = self.model(question, response, skills, mask)
        prediction, label, valid_mask = self._extract_valid_predictions(
            self._pad_to_full_sequence(full["prediction"]),
            response,
            mask,
        )
        prediction, label = self._handle_empty_batch(prediction, label)
        result = {
            "y_hat": prediction,
            "y_label": label,
            "y_predict": self._generate_binary_predictions(prediction, threshold=0.5),
            "y_score": prediction,
            "y_prob": prediction,
            "valid_mask": valid_mask,
        }
        for name in (
            "concept_mastery",
            "guessing",
            "slipping",
            "next_concept_mask",
        ):
            result[name] = full[name]
        return result

    def _compute_loss(self, outputs: dict) -> torch.Tensor:
        prediction_loss = self.loss(outputs["y_hat"], outputs["y_label"])
        valid = outputs["valid_mask"]
        concept_mask = outputs["next_concept_mask"] & valid.unsqueeze(-1)
        concept_mask_float = concept_mask.to(outputs["concept_mastery"].dtype)

        mastery = outputs["concept_mastery"]
        delta = mastery[:, 1:] - mastery[:, :-1]
        transition_valid = valid[:, 1:] & valid[:, :-1]
        transition_valid = transition_valid.unsqueeze(-1)
        forward_penalty = torch.where(
            delta > self.run_config.model.concept_forward_threshold,
            delta.square(),
            torch.zeros_like(delta),
        )
        backward_penalty = torch.where(
            delta < -self.run_config.model.concept_backward_threshold,
            delta.square(),
            torch.zeros_like(delta),
        )
        mastery_loss = ((forward_penalty + backward_penalty) * transition_valid).sum()

        guessing = outputs["guessing"]
        slipping = outputs["slipping"]
        counts = concept_mask_float.sum(dim=1)
        guessing_sum = (guessing * concept_mask_float).sum(dim=1)
        slipping_sum = (slipping * concept_mask_float).sum(dim=1)
        guessing_loss = torch.relu(
            guessing_sum - self.run_config.model.guessing_rate * counts
        ).sum()
        slipping_loss = torch.relu(
            slipping_sum - self.run_config.model.slipping_rate * counts
        ).sum()

        auxiliary = mastery_loss + guessing_loss + slipping_loss
        return prediction_loss + self.run_config.model.regularization_weight * auxiliary

    def _compute_eval_loss(self, outputs: dict) -> torch.Tensor:
        """Report mean BCE while keeping source-style summed train loss."""
        return torch.nn.functional.binary_cross_entropy(
            outputs["y_hat"], outputs["y_label"]
        )
