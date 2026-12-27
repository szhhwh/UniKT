"""CFGKT configuration and UniKT trainer."""

from dataclasses import field

import torch

from utils.config import ModelConfig
from utils.core import get_logger, register_model_config, register_trainer
from utils.training import BaseTrainer, RuntimeComponents

logger = get_logger(__name__)


@register_model_config("CFGKT")
class CFGKTConfig(ModelConfig):
    """Configuration for CFGKT."""

    emb_size: int = field(
        default=256,
        metadata={"optuna": {"type": "categorical", "choices": [64, 128, 256]}},
    )
    n_blocks: int = field(
        default=4,
        metadata={"optuna": {"type": "int", "low": 1, "high": 6}},
    )
    num_heads: int = field(
        default=8,
        metadata={"optuna": {"type": "categorical", "choices": [4, 8]}},
    )
    dropout: float = field(
        default=0.05,
        metadata={"optuna": {"type": "float", "low": 0.0, "high": 0.5}},
    )
    d_ff: int = 1024
    final_fc_dim: int = 512
    memory_size: int = 50
    max_response_time: int = 300
    max_interval: int = 1440
    epochs: int = 100
    learning_rate: float = field(
        default=1e-3,
        metadata={"optuna": {"type": "float", "low": 1e-5, "high": 3e-3, "log": True}},
    )
    lr_decay_step: int = 4
    lr_decay_rate: float = 0.9
    weight_decay: float = 0.0
    batch_size: int = field(
        default=64,
        metadata={"optuna": {"type": "categorical", "choices": [32, 64, 128]}},
    )


@register_trainer("CFGKT")
class CFGKTTrainer(BaseTrainer):
    """CFGKT trainer."""

    def build_components(self, rc, data_src) -> RuntimeComponents:
        from model.CFGKT.CFGKT_data import CFGKTModelData
        from model.CFGKT.CFGKT_model import CFGKT

        m = rc.model
        model_data = CFGKTModelData(
            data_src,
            max_response_time=m.max_response_time,
            max_interval=m.max_interval,
        )
        train, val, test = model_data.prepare_data(rc)
        metadata = data_src.get_metadata()
        model = CFGKT(
            num_questions=metadata["num_questions"],
            num_concepts=metadata["num_skills"],
            emb_size=m.emb_size,
            n_blocks=m.n_blocks,
            num_heads=m.num_heads,
            dropout=m.dropout,
            d_ff=m.d_ff,
            final_fc_dim=m.final_fc_dim,
            memory_size=m.memory_size,
            max_response_time=m.max_response_time,
            max_interval=m.max_interval,
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=m.learning_rate, weight_decay=m.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=m.lr_decay_step, gamma=m.lr_decay_rate
        )
        return RuntimeComponents(
            model=model,
            optimizer=optimizer,
            loss_fn=torch.nn.BCELoss(),
            lr_scheduler=scheduler,
            train_data=train,
            val_data=val,
            test_data=test,
        )

    def forward_pass(self, batch_data):
        question, response, concept, response_time, interval, mask = (
            self._move_tensor_to_device(tensor) for tensor in batch_data
        )
        predictions = self._pad_to_full_sequence(
            self.model(
                question,
                response,
                concept,
                response_time,
                interval,
                mask,
            )
        )
        y_hat, y_label, _ = self._extract_valid_predictions(predictions, response, mask)
        y_hat, y_label = self._handle_empty_batch(y_hat, y_label)
        return {
            "y_hat": y_hat,
            "y_label": y_label,
            "y_predict": self._generate_binary_predictions(y_hat, threshold=0.5),
            "y_score": y_hat,
            "y_prob": y_hat,
        }
