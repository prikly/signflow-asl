"""Train ASLResNetMLP on cleaned landmark splits and export self-contained ONNX."""

from __future__ import annotations

import json
import random
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from ml.config import (
    BATCH_SIZE,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    FEATURE_DIM,
    FRONTEND_PUBLIC_MODELS,
    HIDDEN_DIM,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODELS_DIR,
    NUM_CLASSES,
    ONNX_MODEL_PATH,
    PYTORCH_MODEL_PATH,
    SEED,
    SPLITS_PATH,
    WEIGHT_DECAY,
)
from ml.features import augment_landmarks, extract_features, extract_features_batch, mirror_landmarks
from ml.model import ASLResNetMLP


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ASLLandmarkDataset(Dataset):
    def __init__(
        self,
        landmarks: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        seed: int = SEED,
    ) -> None:
        self.landmarks = landmarks.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self._cached_features = None if augment else extract_features_batch(self.landmarks)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.augment:
            lm = augment_landmarks(self.landmarks[idx], self.rng)
            feat = extract_features(lm)
        else:
            feat = self._cached_features[idx]
        return torch.from_numpy(feat), torch.tensor(self.labels[idx], dtype=torch.long)


@torch.no_grad()
def evaluate_features(
    model: nn.Module, features: np.ndarray, labels: np.ndarray, device: torch.device
) -> tuple[float, float]:
    model.eval()
    x = torch.from_numpy(features).to(device)
    logits = model(x)
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    return acc, macro_f1


def export_onnx(model: ASLResNetMLP) -> None:
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, FEATURE_DIM, dtype=torch.float32)

    # Remove stale artifacts (including any external .onnx.data file)
    if ONNX_MODEL_PATH.exists():
        ONNX_MODEL_PATH.unlink()
    data_sidecar = ONNX_MODEL_PATH.with_suffix(".onnx.data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    torch.onnx.export(
        model_cpu,
        dummy,
        str(ONNX_MODEL_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )
    assert not data_sidecar.exists(), "ONNX model should be a single self-contained file."
    size_kb = ONNX_MODEL_PATH.stat().st_size / 1024
    print(f"[onnx] Exported single-file model: {ONNX_MODEL_PATH} ({size_kb:.1f} KB)")

    FRONTEND_PUBLIC_MODELS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ONNX_MODEL_PATH, FRONTEND_PUBLIC_MODELS / ONNX_MODEL_PATH.name)
    print(f"[onnx] Copied to {FRONTEND_PUBLIC_MODELS / ONNX_MODEL_PATH.name}")


def main() -> None:
    seed_everything(SEED)
    device = select_device()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[train] Using device: {device}")

    data = np.load(SPLITS_PATH, allow_pickle=True)
    X_train_lm = data["X_train_lm"]
    y_train = data["y_train"]
    X_val_lm = data["X_val_lm"]
    y_val = data["y_val"]
    print(f"[train] Loaded splits: train={len(X_train_lm)} val={len(X_val_lm)}")

    # Compute normalization stats ONLY on training data (+ mirrored training copies)
    X_train_orig = extract_features_batch(X_train_lm)
    X_train_mir = extract_features_batch(np.stack([mirror_landmarks(x) for x in X_train_lm], axis=0))
    X_stat = np.concatenate([X_train_orig, X_train_mir], axis=0)
    feat_mean = torch.from_numpy(X_stat.mean(axis=0).astype(np.float32))
    feat_std = torch.from_numpy(np.maximum(X_stat.std(axis=0), 1e-5).astype(np.float32))

    # Validation features (both unmirrored and mirrored for ambidextrous monitoring)
    X_val_orig = extract_features_batch(X_val_lm)
    X_val_mir = extract_features_batch(np.stack([mirror_landmarks(x) for x in X_val_lm], axis=0))

    # Inverse-sqrt class weights to keep rare letters balanced without destabilizing
    class_counts = np.bincount(y_train, minlength=NUM_CLASSES).astype(np.float32)
    class_weights = np.power(np.maximum(class_counts, 1.0), -0.5)
    class_weights = class_weights / class_weights.mean()
    weight_tensor = torch.from_numpy(class_weights.astype(np.float32)).to(device)

    train_ds = ASLLandmarkDataset(X_train_lm, y_train, augment=True, seed=SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    model = ASLResNetMLP(
        in_features=FEATURE_DIM,
        num_classes=NUM_CLASSES,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
    )
    model.set_normalization(feat_mean, feat_std)
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-5)

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict] = []
    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(by)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        val_acc, val_f1 = evaluate_features(model, X_val_orig, y_val, device)
        val_mir_acc, val_mir_f1 = evaluate_features(model, X_val_mir, y_val, device)
        combined_f1 = 0.5 * (val_f1 + val_mir_f1)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_f1": round(val_f1, 5),
            "val_mirrored_acc": round(val_mir_acc, 5),
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
        })

        if combined_f1 > best_f1:
            best_f1 = combined_f1
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "in_features": FEATURE_DIM,
                    "num_classes": NUM_CLASSES,
                    "hidden_dim": HIDDEN_DIM,
                    "dropout": DROPOUT,
                    "best_epoch": best_epoch,
                    "best_combined_f1": best_f1,
                    "device_trained": str(device),
                },
                PYTORCH_MODEL_PATH,
            )
        else:
            no_improve += 1

        if epoch == 1 or epoch % 10 == 0 or no_improve == 0:
            print(
                f"Epoch {epoch:3d}/{MAX_EPOCHS} | loss={train_loss:.4f} "
                f"| val_acc={val_acc*100:.2f}% val_f1={val_f1*100:.2f}% "
                f"| mir_acc={val_mir_acc*100:.2f}%"
                + (" *" if no_improve == 0 else "")
            )

        if no_improve >= EARLY_STOPPING_PATIENCE:
            print(f"[early-stop] No improvement for {EARLY_STOPPING_PATIENCE} epochs.")
            break

    elapsed = time.time() - start_time
    print(f"[done] Training finished in {elapsed:.1f}s | best_epoch={best_epoch} best_combined_f1={best_f1*100:.2f}%")

    # Reload best checkpoint and export ONNX
    ckpt = torch.load(PYTORCH_MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    export_onnx(model)

    hist_path = MODELS_DIR / "training_history.json"
    hist_path.write_text(json.dumps({"history": history, "elapsed_seconds": round(elapsed, 2)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
