"""Training / evaluation of the surrogate models (PyTorch).

Data-leakage policy
-------------------
The train / validation / test split is performed FIRST (seeded permutation
of sample indices), and the target normalizer (mean / std of ``rcsr_db`` and
``uniformity``) is fitted on the TRAIN split only, then applied to all
splits. No statistic of validation or test data influences training.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from config import Config, get_device, seed_everything
from dataset.generate_data import load_or_generate
from models.surrogate import build_model
from physics.array_factor import build_phase_matrix, full_power, pattern_metrics


# ---------------------------------------------------------------------------
# Target normalization (fitted on the train split only)
# ---------------------------------------------------------------------------
class TargetNormalizer:
    """Standardizes the scalar targets with train-split statistics."""

    def __init__(self) -> None:
        self.rcsr_mean = 0.0
        self.rcsr_std = 1.0
        self.unif_mean = 0.0
        self.unif_std = 1.0

    def fit(self, rcsr: np.ndarray, unif: np.ndarray) -> "TargetNormalizer":
        self.rcsr_mean = float(np.mean(rcsr))
        self.rcsr_std = float(np.std(rcsr)) or 1.0
        self.unif_mean = float(np.mean(unif))
        self.unif_std = float(np.std(unif)) or 1.0
        return self

    def transform(self, rcsr: np.ndarray, unif: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r_n = (rcsr - self.rcsr_mean) / self.rcsr_std
        u_n = (unif - self.unif_mean) / self.unif_std
        return r_n.astype(np.float32), u_n.astype(np.float32)

    def inverse_rcsr(self, rcsr_norm: np.ndarray) -> np.ndarray:
        return np.asarray(rcsr_norm) * self.rcsr_std + self.rcsr_mean

    def state_dict(self) -> Dict[str, float]:
        return {
            "rcsr_mean": self.rcsr_mean,
            "rcsr_std": self.rcsr_std,
            "unif_mean": self.unif_mean,
            "unif_std": self.unif_std,
        }

    def load_state_dict(self, state: Dict[str, float]) -> None:
        self.rcsr_mean = float(state["rcsr_mean"])
        self.rcsr_std = float(state["rcsr_std"])
        self.unif_mean = float(state["unif_mean"])
        self.unif_std = float(state["unif_std"])


# ---------------------------------------------------------------------------
# Data pipeline (split BEFORE normalization)
# ---------------------------------------------------------------------------
def build_dataloaders(
    data: Dict[str, np.ndarray],
    cfg: Config,
) -> Tuple[DataLoader, DataLoader, DataLoader, TargetNormalizer]:
    """Create train / val / test loaders and a train-fitted normalizer.

    Split order: seeded index permutation, 70/15/15 split, normalizer fitted
    on the train subset, then all subsets standardized with those statistics.
    """
    bits = data["bits"]
    rcsr = data["rcsr_db"].astype(np.float32)
    unif = data["uniformity"].astype(np.float32)
    pattern = data["pattern"].astype(np.float32)
    n = bits.shape[0]

    rng = np.random.default_rng(cfg.data.seed)
    perm = rng.permutation(n)
    n_train = int(round(cfg.data.train_ratio * n))
    n_val = int(round(cfg.data.val_ratio * n))
    idx_train = perm[:n_train]
    idx_val = perm[n_train : n_train + n_val]
    idx_test = perm[n_train + n_val :]

    norm = TargetNormalizer().fit(rcsr[idx_train], unif[idx_train])
    rcsr_n, unif_n = norm.transform(rcsr, unif)

    x = (1.0 - 2.0 * bits.astype(np.float32)).astype(np.float32)

    def make_loader(idx: np.ndarray, shuffle: bool, batch: int) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(x[idx]),
            torch.from_numpy(rcsr_n[idx]),
            torch.from_numpy(unif_n[idx]),
            torch.from_numpy(pattern[idx]),
        )
        return DataLoader(
            ds, batch_size=batch, shuffle=shuffle,
            num_workers=cfg.train.num_workers, drop_last=False,
        )

    train_loader = make_loader(idx_train, True, cfg.train.batch_size)
    val_loader = make_loader(idx_val, False, cfg.train.batch_size)
    test_loader = make_loader(idx_test, False, cfg.train.batch_size)
    return train_loader, val_loader, test_loader, norm


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
class SurrogateLoss(nn.Module):
    """Weighted multi-task MSE on (rcsr, uniformity, pattern)."""

    def __init__(self, weights: Tuple[float, float, float]) -> None:
        super().__init__()
        self.w = weights

    def forward(
        self,
        rcsr_pred: torch.Tensor,
        unif_pred: torch.Tensor,
        pattern_pred: torch.Tensor,
        rcsr_true: torch.Tensor,
        unif_true: torch.Tensor,
        pattern_true: torch.Tensor,
    ) -> torch.Tensor:
        l_r = torch.nn.functional.mse_loss(rcsr_pred, rcsr_true)
        l_u = torch.nn.functional.mse_loss(unif_pred, unif_true)
        l_p = torch.nn.functional.mse_loss(pattern_pred, pattern_true)
        return self.w[0] * l_r + self.w[1] * l_u + self.w[2] * l_p


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
@dataclass
class TrainHistory:
    train_losses: List[float]
    val_losses: List[float]
    best_val_loss: float
    best_epoch: int


class Trainer:
    """AdamW + ReduceLROnPlateau + early stopping, saves the best model."""

    def __init__(self, cfg: Config, device: torch.device | None = None) -> None:
        self.cfg = cfg
        self.device = device or get_device()
        self.criterion = SurrogateLoss(cfg.train.loss_weights)

    def _run_epoch(self, model: nn.Module, loader: DataLoader, optimize: bool) -> float:
        model.train(optimize)
        total, count = 0.0, 0
        for x, r, u, p in loader:
            x = x.to(self.device, non_blocking=True)
            r = r.to(self.device, non_blocking=True)
            u = u.to(self.device, non_blocking=True)
            p = p.to(self.device, non_blocking=True)
            if optimize:
                pr, pu, pp = model(x)
                loss = self.criterion(pr, pu, pp, r, u, p)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                self.optimizer.step()
            else:
                with torch.no_grad():
                    pr, pu, pp = model(x)
                    loss = self.criterion(pr, pu, pp, r, u, p)
            total += float(loss.item()) * x.size(0)
            count += x.size(0)
        return total / max(count, 1)

    def fit(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[object] = None,
    ) -> TrainHistory:
        cfg = self.cfg
        model = model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.train.learning_rate, weight_decay=cfg.train.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=3
        )

        history = TrainHistory([], [], float("inf"), -1)
        epochs_no_improve = 0
        best_state: Dict[str, torch.Tensor] | None = None

        for epoch in tqdm(range(1, cfg.train.epochs + 1), desc="Training"):
            train_loss = self._run_epoch(model, train_loader, optimize=True)
            val_loss = self._run_epoch(model, val_loader, optimize=False)
            scheduler.step(val_loss)
            history.train_losses.append(train_loss)
            history.val_losses.append(val_loss)

            if val_loss < history.best_val_loss - 1e-6:
                history.best_val_loss = val_loss
                history.best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= cfg.train.patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)
        return history


# ---------------------------------------------------------------------------
# Test evaluation + speedup
# ---------------------------------------------------------------------------
def evaluate_on_test(
    model: nn.Module,
    test_loader: DataLoader,
    norm: TargetNormalizer,
    device: torch.device | None = None,
) -> Dict[str, object]:
    """Full evaluation on the held-out test split.

    Returns MAE / RMSE / R^2 for both scalar targets (in physical units)
    plus the prediction / ground-truth arrays used for the scatter plots.
    """
    device = device or get_device()
    model = model.to(device).eval()
    preds_r, preds_u, preds_p = [], [], []
    trues_r, trues_u = [], []
    with torch.no_grad():
        for x, r, u, p in test_loader:
            x = x.to(device)
            pr, pu, _ = model(x)
            preds_r.append(pr.cpu().numpy())
            preds_u.append(pu.cpu().numpy())
            trues_r.append(r.numpy())
            trues_u.append(u.numpy())
    pr = np.concatenate(preds_r)
    pu = np.concatenate(preds_u)
    tr = np.concatenate(trues_r)
    tu = np.concatenate(trues_u)

    pr_db = norm.inverse_rcsr(pr)
    tr_db = norm.inverse_rcsr(tr)
    pu_val = pu * norm.unif_std + norm.unif_mean
    tu_val = tu * norm.unif_std + norm.unif_mean

    def _metrics(y: np.ndarray, t: np.ndarray) -> Dict[str, float]:
        err = y - t
        return {
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err**2))),
            "R2": float(r2_score(t, y)),
        }

    return {
        "rcsr": _metrics(pr_db, tr_db),
        "uniformity": _metrics(pu_val, tu_val),
        "y_true_rcsr": tr_db,
        "y_pred_rcsr": pr_db,
        "n_test": int(tr_db.size),
    }


def measure_speedup(
    model: nn.Module,
    cfg: Config,
    device: torch.device | None = None,
    n_samples: int = 1024,
    batch: int = 512,
) -> float:
    """Acceleration factor: exact NumPy physics time / NN inference time.

    Both timings are performed on the same batch of random binary patterns.
    """
    device = device or get_device()
    rng = np.random.default_rng(cfg.opt.seed)
    bits = rng.integers(0, 2, size=(n_samples, cfg.num_cells)).astype(np.int8)
    x_np = (1.0 - 2.0 * bits.astype(np.float32)).astype(np.float32)

    # Exact physics (chunked matrix product with the steering matrix).
    E = build_phase_matrix(cfg)
    start = time.perf_counter()
    rcsr, _ = pattern_metrics(full_power(bits, E, chunk=batch), cfg.num_cells)
    t_physics = time.perf_counter() - start

    # Neural inference.
    model = model.to(device).eval()
    x = torch.from_numpy(x_np)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, n_samples, batch):
            _ = model(x[i : i + batch].to(device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_nn = time.perf_counter() - start

    return float(t_physics / max(t_nn, 1e-12))


# ---------------------------------------------------------------------------
# End-to-end training entry point
# ---------------------------------------------------------------------------
def run_training(
    cfg: Config,
    data: Optional[Dict[str, np.ndarray]] = None,
    device: torch.device | None = None,
) -> Dict[str, object]:
    """Generate/load data, train the surrogate, evaluate and save everything.

    Returns a dict with the trained model, history, test metrics, normalizer
    and measured speedup. The best weights are stored in
    ``outputs/models/best_model.pt``.
    """
    seed_everything(cfg.opt.seed)
    device = device or get_device()
    data = data if data is not None else load_or_generate(cfg)

    train_loader, val_loader, test_loader, norm = build_dataloaders(data, cfg)
    model = build_model(cfg)
    trainer = Trainer(cfg, device=device)
    history = trainer.fit(model, train_loader, val_loader, save_path=cfg.model_file())

    cfg.model_file().parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": cfg.train.model_name,
            "mode": cfg.mode,
            "size": cfg.size,
            "pattern_dim": cfg.pattern_dim,
            "normalizer": norm.state_dict(),
            "config": {
                "samples": cfg.data.samples,
                "epochs": cfg.train.epochs,
                "batch_size": cfg.train.batch_size,
                "learning_rate": cfg.train.learning_rate,
            },
            "history": {
                "train_losses": history.train_losses,
                "val_losses": history.val_losses,
                "best_val_loss": history.best_val_loss,
                "best_epoch": history.best_epoch,
            },
        },
        cfg.model_file(),
    )

    test_metrics = evaluate_on_test(model, test_loader, norm, device=device)
    speedup = measure_speedup(model, cfg, device=device)

    print("\n=== Test metrics (physical units) ===")
    print(f"RCSR  : MAE={test_metrics['rcsr']['MAE']:.4f} dB  "
          f"RMSE={test_metrics['rcsr']['RMSE']:.4f} dB  "
          f"R2={test_metrics['rcsr']['R2']:.4f}")
    print(f"Unif. : MAE={test_metrics['uniformity']['MAE']:.4f}  "
          f"RMSE={test_metrics['uniformity']['RMSE']:.4f}  "
          f"R2={test_metrics['uniformity']['R2']:.4f}")
    print(f"Speedup (exact physics / NN inference): {speedup:.1f}x")
    if speedup < 1.0:
        print(
            "  (note: for small 1D surfaces the fully vectorized simulator is a tiny\n"
            "   matrix product that beats NN inference on CPU; the surrogate pays\n"
            "   off on larger 2D surfaces where the steering matrix is much heavier)"
        )

    return {
        "model": model,
        "history": history,
        "test_metrics": test_metrics,
        "normalizer": norm,
        "speedup": speedup,
        "loaders": (train_loader, val_loader, test_loader),
    }
