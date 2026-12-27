"""Original loss and collation for weighted training."""
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import math


class AssistantOnlyCollator:
    def __init__(self, pad_token_id: int, torch_module: Any):
        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool):
            raise ValueError("pad_token_id must be an integer")
        self.pad_token_id = pad_token_id
        self.torch = torch_module

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        if not features:
            raise ValueError("collator batch must be non-empty")
        maximum = max(len(feature["input_ids"]) for feature in features)
        input_ids = []
        attention_mask = []
        labels = []
        weighted = ["loss_weight" in feature for feature in features]
        if any(weighted) and not all(weighted):
            raise ValueError("loss_weight must be present for every feature or none")
        loss_weights = []
        for feature in features:
            ids = list(feature["input_ids"])
            mask = list(feature["attention_mask"])
            loss_labels = list(feature["labels"])
            if not ids or len(ids) != len(mask) or len(ids) != len(loss_labels):
                raise ValueError("encoded SFT feature lengths must match")
            padding = maximum - len(ids)
            input_ids.append(ids + [self.pad_token_id] * padding)
            attention_mask.append(mask + [0] * padding)
            labels.append(loss_labels + [-100] * padding)
            if weighted[0]:
                weight = _finite_number(feature["loss_weight"], "loss_weight")
                if weight <= 0:
                    raise ValueError("loss_weight must be positive")
                loss_weights.append(weight)
        result = {
            "input_ids": self.torch.tensor(input_ids, dtype=self.torch.long),
            "attention_mask": self.torch.tensor(attention_mask, dtype=self.torch.long),
            "labels": self.torch.tensor(labels, dtype=self.torch.long),
        }
        if weighted[0]:
            result["loss_weight"] = self.torch.tensor(loss_weights, dtype=self.torch.float32)
        return result


def cap_labels_to_token_budget(labels: Any, remaining_tokens: int, torch_module: Any):
    """Mask assistant labels after an exact remaining target-token budget."""
    if isinstance(remaining_tokens, bool) or not isinstance(remaining_tokens, int) or remaining_tokens < 0:
        raise ValueError("remaining target-token budget must be non-negative")
    capped = labels.clone()
    mask = capped.ne(-100)
    total = int(mask.sum().item())
    consumed = min(total, remaining_tokens)
    if consumed < total:
        flattened = capped.view(-1)
        positions = mask.view(-1).nonzero(as_tuple=False).view(-1)
        flattened[positions[consumed:]] = -100
    return capped, consumed


def _weighted_trainer_class(
    base_trainer: Any, torch_module: Any, training_token_budget: Optional[int] = None
):
    class WeightedTrainer(base_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.processed_train_target_tokens = 0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            values = dict(inputs)
            weights = values.pop("loss_weight", None)
            if weights is None:
                raise ValueError("weighted trainer requires loss_weight")
            labels = values.get("labels")
            training_mode = bool(getattr(model, "training", False))
            consumed = 0
            if training_mode and training_token_budget is not None:
                remaining = max(0, training_token_budget - self.processed_train_target_tokens)
                if remaining == 0:
                    raise RuntimeError("trainer received a batch after reaching the target-token budget")
                labels, consumed = cap_labels_to_token_budget(labels, remaining, torch_module)
                values["labels"] = labels
            outputs = model(**values)
            logits = (
                outputs.get("logits") if isinstance(outputs, Mapping) else getattr(outputs, "logits", None)
            )
            if logits is None or labels is None:
                raise ValueError("weighted trainer requires logits and labels")
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            token_loss = torch_module.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.size())
            mask = shift_labels.ne(-100)
            counts = mask.sum(dim=1).clamp_min(1)
            example_loss = (token_loss * mask).sum(dim=1) / counts
            # Dividing by weights.sum() cancels every weight when the
            # configured batch size is one, which is the v7 setting.
            loss = weighted_example_loss(example_loss, weights)
            if training_mode and training_token_budget is not None:
                self.processed_train_target_tokens += consumed
                if self.processed_train_target_tokens == training_token_budget:
                    control = getattr(self, "control", None)
                    if control is not None:
                        control.should_training_stop = True
            return (loss, outputs) if return_outputs else loss

    return WeightedTrainer


def weighted_example_loss(example_loss: Any, weights: Any) -> Any:
    """Apply absolute per-example weights, including for a one-item batch."""
    return (example_loss * weights).mean()


def _finite_number(value: Any, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(field + " must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(field + " must be finite")
    return result
