"""Small real PyTorch MLP and cautious serialization (state_dict, weights_only)."""
import copy
import numpy as np
import torch
from torch import nn

from .features import FEATURE_NAMES


class LegalSimilarityNet(nn.Module):
    def __init__(self, input_dim=None):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim or len(FEATURE_NAMES), 24), nn.ReLU(),
                                    nn.Linear(24, 12), nn.ReLU(), nn.Linear(12, 1))

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def train_network(x: np.ndarray, y: np.ndarray, epochs: int = 90, seed: int = 42,
                  *, validation=None, patience: int = 25, return_diagnostics: bool = False,
                  class_weight_power: float = 1.0):
    if not 0.0 <= class_weight_power <= 1.0:
        raise ValueError("class_weight_power must be in [0,1]")
    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
        raise ValueError("Invalid training feature array")
    if len(np.unique(y)) != 2:
        raise ValueError("Training labels must include both classes")
    torch.manual_seed(seed)
    # Limiting CPU threads improves predictability on laptops.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = LegalSimilarityNet()
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.001)
    tensor_x = torch.as_tensor(x, dtype=torch.float32)
    tensor_y = torch.as_tensor(y, dtype=torch.float32)
    positives = float(y.sum())
    weight = torch.tensor(((len(y) - positives) / max(positives, 1.0)) ** class_weight_power, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    val_x = val_y = None
    if validation is not None:
        vx, vy = validation
        if (vx.ndim != 2 or vx.shape[1] != len(FEATURE_NAMES) or not len(vx) or
            not np.isfinite(vx).all() or len(vy) != len(vx)):
            raise ValueError('Invalid validation split')
        val_x = torch.as_tensor(vx, dtype=torch.float32)
        val_y = torch.as_tensor(vy, dtype=torch.float32)
    best_state = None
    best_loss = float('inf')
    best_epoch = 0
    bad_epochs = 0
    executed = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimiser.zero_grad()
        loss = criterion(model(tensor_x), tensor_y)
        loss.backward()
        optimiser.step()
        executed = epoch
        if val_x is not None:
            model.eval()
            with torch.no_grad():
                # Validation never supplies gradients or optimizer updates.
                val_loss = float(nn.functional.binary_cross_entropy_with_logits(model(val_x),val_y))
            if val_loss + 1e-4 < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    diagnostics = {'epochs_requested': epochs, 'epochs_executed': executed,
                   'best_validation_epoch': best_epoch if val_x is not None else None,
                   'validation_loss': round(best_loss, 6) if val_x is not None else None,
                   'early_stopped': executed < epochs,
                   'validation_selection': val_x is not None,
                   'test_used_for_training': False,
                   'class_weight_power': class_weight_power,
                   'positive_weight': round(float(weight), 5)}
    return (model, diagnostics) if return_diagnostics else model


def probabilities(model: LegalSimilarityNet, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(model(torch.as_tensor(x, dtype=torch.float32))).numpy()


def metrics(y: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict:
    pred = scores >= threshold
    truth = y.astype(bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    tn = int(np.sum(~pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(y), "accuracy": round((tp + tn) / len(y), 4) if len(y) else None,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "caution": "Evaluation applies only to the given annotated dataset and split."}
