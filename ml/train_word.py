"""Train ASLConversationNet on 75 curated conversational ASL Citizen pose sequences."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from ml.word_config import (
    CONVERSATIONAL_SIGNS,
    DEMO_WORD_SEQUENCES_PATH,
    REPORTS_DIR,
    SEQ_LEN,
    SIGN_CATEGORIES,
    SIGN_TO_CATEGORY,
    WORD_CM_PATH,
    WORD_DATASET_NPZ,
    WORD_EVAL_PATH,
    WORD_FEATURE_DIM,
    WORD_HISTORY_PATH,
    WORD_METADATA_PATH,
    WORD_ONNX_PATH,
    WORD_PT_PATH,
)
from ml.word_features import extract_word_sequence_features, mirror_raw_sequence
from ml.word_model import ASLConversationNet


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def augment_raw_sequence(
    pose: np.ndarray,
    lh: np.ndarray,
    rh: np.ndarray,
    lp: np.ndarray,
    rp: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p = pose.astype(np.float32).copy()
    l = lh.astype(np.float32).copy()
    r = rh.astype(np.float32).copy()
    lp_f = lp.astype(np.float32).copy()
    rp_f = rp.astype(np.float32).copy()

    # 1. Horizontal mirror (50%) for left- & right-handed signer + camera-mirror invariance
    if rng.random() < 0.5:
        p, l, r, lp_f, rp_f = mirror_raw_sequence(p, l, r, lp_f, rp_f)

    # 2. Temporal crop (80-100%)
    t_len = p.shape[0]
    if rng.random() < 0.85 and t_len > 24:
        keep = int(rng.integers(int(t_len * 0.78), t_len + 1))
        start = int(rng.integers(0, t_len - keep + 1))
        p = p[start : start + keep]
        l = l[start : start + keep]
        r = r[start : start + keep]
        lp_f = lp_f[start : start + keep]
        rp_f = rp_f[start : start + keep]

    # 3. Mild non-linear time warp (speed variation inside clip)
    if rng.random() < 0.5 and p.shape[0] >= 12:
        t_cur = p.shape[0]
        gamma = float(rng.uniform(0.82, 1.22))
        u = np.linspace(0.0, 1.0, t_cur)
        idx = np.clip(np.round((u**gamma) * (t_cur - 1)).astype(np.int32), 0, t_cur - 1)
        p = p[idx]
        l = l[idx]
        r = r[idx]
        lp_f = lp_f[idx]
        rp_f = rp_f[idx]

    # 4. Random 2D rotation (+/- 10 deg) & scale (0.90-1.10) around median torso center
    if rng.random() < 0.8:
        angle = float(rng.uniform(-10.0, 10.0) * math.pi / 180.0)
        scale = float(rng.uniform(0.90, 1.10))
        ca, sa = math.cos(angle) * scale, math.sin(angle) * scale
        cx = float(np.median(0.5 * (p[:, 5, 0] + p[:, 6, 0])))
        cy = float(np.median(0.5 * (p[:, 5, 1] + p[:, 6, 1])))
        shift_x = float(rng.uniform(-0.04, 0.04))
        shift_y = float(rng.uniform(-0.04, 0.04))

        def _xform(arr: np.ndarray, mask: np.ndarray | None = None):
            dx = arr[:, :, 0] - cx
            dy = arr[:, :, 1] - cy
            nx = ca * dx - sa * dy + cx + shift_x
            ny = sa * dx + ca * dy + cy + shift_y
            out = np.stack([nx, ny], axis=-1)
            if mask is not None:
                out[mask < 0.5] = 0.0
            return out

        p = _xform(p)
        l = _xform(l, lp_f)
        r = _xform(r, rp_f)

    # 5. Small coordinate jitter
    if rng.random() < 0.7:
        sigma = float(rng.uniform(0.002, 0.009))
        p += rng.normal(0.0, sigma, size=p.shape).astype(np.float32)
        l_mask = lp_f >= 0.5
        r_mask = rp_f >= 0.5
        if np.any(l_mask):
            l[l_mask] += rng.normal(0.0, sigma, size=l[l_mask].shape).astype(np.float32)
        if np.any(r_mask):
            r[r_mask] += rng.normal(0.0, sigma, size=r[r_mask].shape).astype(np.float32)

    # 6. Random hand-frame dropout (simulates brief MediaPipe occlusion)
    if rng.random() < 0.25 and p.shape[0] > 10:
        n_drop = int(rng.integers(1, 3))
        drop_idx = rng.integers(0, p.shape[0], size=n_drop)
        if rng.random() < 0.5:
            lp_f[drop_idx] = 0.0
            l[drop_idx] = 0.0
        else:
            rp_f[drop_idx] = 0.0
            r[drop_idx] = 0.0

    return p, l, r, lp_f, rp_f


class WordSequenceDataset(Dataset):
    def __init__(
        self,
        pose: np.ndarray,
        lh: np.ndarray,
        rh: np.ndarray,
        lh_p: np.ndarray,
        rh_p: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        mirror_eval: bool = False,
        seed: int = 42,
    ) -> None:
        self.pose = pose
        self.lh = lh
        self.rh = rh
        self.lh_p = lh_p
        self.rh_p = rh_p
        self.labels = labels
        self.augment = augment
        self.mirror_eval = mirror_eval
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        p = self.pose[idx].astype(np.float32)
        l = self.lh[idx].astype(np.float32)
        r = self.rh[idx].astype(np.float32)
        lp = self.lh_p[idx].astype(np.float32)
        rp = self.rh_p[idx].astype(np.float32)

        if self.augment:
            p, l, r, lp, rp = augment_raw_sequence(p, l, r, lp, rp, self.rng)
        elif self.mirror_eval:
            p, l, r, lp, rp = mirror_raw_sequence(p, l, r, lp, rp)

        feats = extract_word_sequence_features(p, l, r, lp, rp, SEQ_LEN)
        return torch.from_numpy(feats), torch.tensor(int(self.labels[idx]), dtype=torch.long)


class PrecomputedDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def export_onnx(model: ASLConversationNet, onnx_path: Path) -> None:
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, SEQ_LEN, WORD_FEATURE_DIM, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove stale sidecar if any
    sidecar = Path(str(onnx_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["sequence"],
        output_names=["logits"],
        dynamic_axes={"sequence": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def save_demo_word_sequences(
    test_pose: np.ndarray,
    test_lh: np.ndarray,
    test_rh: np.ndarray,
    test_lp: np.ndarray,
    test_rp: np.ndarray,
    test_labels: np.ndarray,
    preds_probs: np.ndarray,
    out_path: Path,
) -> None:
    """Save 1 high-confidence real held-out test sequence per sign (32 frames, 3 decimals)."""
    demo: dict[str, dict] = {}
    for cls_idx, sign in enumerate(CONVERSATIONAL_SIGNS):
        idxs = np.where(test_labels == cls_idx)[0]
        if idxs.size == 0:
            continue
        # Prefer correctly predicted clips with highest confidence
        correct = [i for i in idxs if int(np.argmax(preds_probs[i])) == cls_idx]
        pool = correct if correct else list(idxs)
        best_i = max(pool, key=lambda i: float(preds_probs[i, cls_idx]))

        # Subsample 48 -> 24 frames (smoothly resampled to 32 by predictor) to keep JSON compact
        step = np.linspace(0, test_pose.shape[1] - 1, 24).round().astype(np.int32)
        p_s = np.round(test_pose[best_i, step].astype(np.float32), 3).tolist()
        l_s = np.round(test_lh[best_i, step].astype(np.float32), 3).tolist()
        r_s = np.round(test_rh[best_i, step].astype(np.float32), 3).tolist()
        lp_s = [int(v >= 0.5) for v in test_lp[best_i, step]]
        rp_s = [int(v >= 0.5) for v in test_rp[best_i, step]]
        demo[sign] = {
            "category": SIGN_TO_CATEGORY[sign],
            "pose": p_s,
            "lh": l_s,
            "rh": r_s,
            "lp": lp_s,
            "rp": rp_s,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(demo, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {len(demo)} demo test sequences -> {out_path} ({out_path.stat().st_size / 1e3:.0f} KB)")


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 16), dpi=120)
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    sns.heatmap(
        cm_norm,
        xticklabels=CONVERSATIONAL_SIGNS,
        yticklabels=CONVERSATIONAL_SIGNS,
        cmap="mako",
        vmin=0.0,
        vmax=1.0,
        cbar=True,
        square=True,
        ax=ax,
    )
    ax.set_title("SignFlow Conversational ASL (75 Signs) — Normalized Confusion Matrix", fontsize=14)
    ax.set_xlabel("Predicted Sign")
    ax.set_ylabel("True Sign")
    plt.xticks(rotation=90, fontsize=6.5)
    plt.yticks(rotation=0, fontsize=6.5)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_probs, all_y = [], []
    for x, y in loader:
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
        all_y.append(y.numpy())
    probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_y, axis=0)
    top1 = int((np.argmax(probs, axis=1) == y_true).sum()) / len(y_true)
    top3_hits = sum(
        int(y_true[i]) in np.argsort(probs[i])[-3:] for i in range(len(y_true))
    )
    top5_hits = sum(
        int(y_true[i]) in np.argsort(probs[i])[-5:] for i in range(len(y_true))
    )
    macro_f1 = float(f1_score(y_true, np.argmax(probs, axis=1), average="macro", zero_division=0))
    return {
        "probs": probs,
        "y_true": y_true,
        "top1": float(top1),
        "top3": float(top3_hits / len(y_true)),
        "top5": float(top5_hits / len(y_true)),
        "macro_f1": macro_f1,
    }


def _build_aug_bank(
    pose: np.ndarray,
    lh: np.ndarray,
    rh: np.ndarray,
    lh_p: np.ndarray,
    rh_p: np.ndarray,
    labels: np.ndarray,
    n_aug_views: int = 8,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact unaug + mirror + random augmented views in float16 for fast MPS training."""
    from concurrent.futures import ThreadPoolExecutor

    n = len(labels)
    total_views = 2 + n_aug_views
    bank_x = np.empty((n * total_views, SEQ_LEN, WORD_FEATURE_DIM), dtype=np.float16)
    bank_y = np.empty((n * total_views,), dtype=np.int64)

    def _work(idx: int):
        rng = np.random.default_rng(seed + idx * 97)
        p = pose[idx].astype(np.float32)
        l = lh[idx].astype(np.float32)
        r = rh[idx].astype(np.float32)
        lp = lh_p[idx].astype(np.float32)
        rp = rh_p[idx].astype(np.float32)
        base = idx * total_views
        lbl = int(labels[idx])

        bank_x[base] = extract_word_sequence_features(p, l, r, lp, rp, SEQ_LEN).astype(np.float16)
        bank_y[base] = lbl
        pm, lm, rm, lpm, rpm = mirror_raw_sequence(p, l, r, lp, rp)
        bank_x[base + 1] = extract_word_sequence_features(pm, lm, rm, lpm, rpm, SEQ_LEN).astype(np.float16)
        bank_y[base + 1] = lbl
        for v in range(n_aug_views):
            pa, la, ra, lpa, rpa = augment_raw_sequence(p, l, r, lp, rp, rng)
            bank_x[base + 2 + v] = extract_word_sequence_features(pa, la, ra, lpa, rpa, SEQ_LEN).astype(np.float16)
            bank_y[base + 2 + v] = lbl

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_work, range(n)))
    return bank_x, bank_y


def train(epochs: int = 85, batch_size: int = 64, lr: float = 1.6e-3) -> dict:
    set_seed(42)
    device = select_device()
    print(f"Training ASLConversationNet on device={device}")

    data = np.load(WORD_DATASET_NPZ, allow_pickle=False)
    pose = data["pose"]
    lh = data["lh"]
    rh = data["rh"]
    lh_p = data["lh_present"]
    rh_p = data["rh_present"]
    labels = data["labels"]
    n_total = len(labels)
    print(f"Loaded {n_total} clips across {len(CONVERSATIONAL_SIGNS)} conversational signs.")

    # Stratified split: 75% train, 10% val, 15% test
    idx_all = np.arange(n_total)
    idx_trainval, idx_test = train_test_split(
        idx_all, test_size=0.15, stratify=labels, random_state=42
    )
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=0.10 / 0.85, stratify=labels[idx_trainval], random_state=42
    )
    print(f"Split sizes: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

    # Build augmented feature bank once (float16, ~380 MB) so MPS stays 100% saturated
    t_prep = time.perf_counter()
    print("Building 10-view augmented training bank (exact unaug + mirror + 8 aug views)...")
    bank_x, bank_y = _build_aug_bank(
        pose[idx_train], lh[idx_train], rh[idx_train], lh_p[idx_train], rh_p[idx_train],
        labels[idx_train], n_aug_views=8, seed=42,
    )
    # Exact scaler stats from unaug + mirror views (stride 10: offsets 0 and 1)
    stat_idx = np.concatenate([np.arange(0, len(bank_x), 10), np.arange(1, len(bank_x), 10)])
    stat_arr = bank_x[stat_idx].astype(np.float32).reshape(-1, WORD_FEATURE_DIM)
    feat_mean = stat_arr.mean(axis=0).astype(np.float32)
    feat_std = np.maximum(stat_arr.std(axis=0), 1e-3).astype(np.float32)
    print(f"Aug bank ready: {bank_x.shape} ({bank_x.nbytes / 1e6:.0f} MB) in {time.perf_counter() - t_prep:.1f}s")

    # Precompute val & test (normal + mirrored)
    def _precompute(indices, mirror: bool = False):
        xs = [
            extract_word_sequence_features(
                *(
                    mirror_raw_sequence(
                        pose[i].astype(np.float32),
                        lh[i].astype(np.float32),
                        rh[i].astype(np.float32),
                        lh_p[i].astype(np.float32),
                        rh_p[i].astype(np.float32),
                    )
                    if mirror
                    else (
                        pose[i].astype(np.float32),
                        lh[i].astype(np.float32),
                        rh[i].astype(np.float32),
                        lh_p[i].astype(np.float32),
                        rh_p[i].astype(np.float32),
                    )
                ),
                SEQ_LEN,
            )
            for i in indices
        ]
        return np.stack(xs, axis=0), labels[indices]

    x_val, y_val = _precompute(idx_val, mirror=False)
    x_test, y_test = _precompute(idx_test, mirror=False)
    x_test_m, y_test_m = _precompute(idx_test, mirror=True)

    # Move compact training views fast by sampling 1 random view per clip each epoch
    n_train = len(idx_train)
    val_loader = DataLoader(PrecomputedDataset(x_val, y_val), batch_size=64, shuffle=False)
    test_loader = DataLoader(PrecomputedDataset(x_test, y_test), batch_size=64, shuffle=False)
    test_m_loader = DataLoader(PrecomputedDataset(x_test_m, y_test_m), batch_size=64, shuffle=False)

    model = ASLConversationNet(
        in_features=WORD_FEATURE_DIM,
        num_classes=len(CONVERSATIONAL_SIGNS),
        seq_len=SEQ_LEN,
        d_model=192,
        n_heads=4,
        n_layers=2,
        dropout=0.25,
    ).to(device)
    model.set_scaler(torch.from_numpy(feat_mean).to(device), torch.from_numpy(feat_std).to(device))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    warmup_epochs = 5

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    history = []
    t0 = time.perf_counter()
    rng_ep = np.random.default_rng(42)

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        seen = 0
        # Randomly draw 1 augmented view per training clip (or 2x every epoch for fast strong coverage)
        views = rng_ep.integers(0, 10, size=n_train)
        ep_indices = np.arange(n_train) * 10 + views
        rng_ep.shuffle(ep_indices)

        for start in range(0, len(ep_indices), batch_size):
            b_idx = ep_indices[start : start + batch_size]
            bx = torch.from_numpy(bank_x[b_idx].astype(np.float32)).to(device)
            by = torch.from_numpy(bank_y[b_idx]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item()) * by.size(0)
            correct += int((logits.argmax(dim=-1) == by).sum().item())
            seen += int(by.size(0))
        scheduler.step()

        train_loss = loss_sum / seen
        train_acc = correct / seen
        val_metrics = evaluate_loader(model, val_loader, device)
        val_acc = val_metrics["top1"]
        val_top3 = val_metrics["top3"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4),
                "val_top3": round(val_top3, 4),
                "lr": round(scheduler.get_last_lr()[0], 6),
            }
        )

        score = val_acc + 0.05 * val_top3
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            elapsed = time.perf_counter() - t0
            print(
                f"Epoch {epoch:3d}/{epochs} | loss={train_loss:.3f} | tr={train_acc*100:5.1f}% "
                f"| val={val_acc*100:5.1f}% (top3={val_top3*100:5.1f}%) | best={best_epoch} | {elapsed:.0f}s"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    test_res = evaluate_loader(model, test_loader, device)
    test_m_res = evaluate_loader(model, test_m_loader, device)
    # TTA average of normal + mirrored (for reference)
    tta_probs = 0.5 * (test_res["probs"] + test_m_res["probs"])
    tta_top1 = float((np.argmax(tta_probs, axis=1) == y_test).mean())
    tta_top3 = float(
        np.mean([int(y_test[i]) in np.argsort(tta_probs[i])[-3:] for i in range(len(y_test))])
    )

    print("=" * 68)
    print(f"TEST Top-1 Acc   : {test_res['top1']*100:.2f}% (best epoch {best_epoch})")
    print(f"TEST Top-3 Acc   : {test_res['top3']*100:.2f}%")
    print(f"TEST Top-5 Acc   : {test_res['top5']*100:.2f}%")
    print(f"TEST Macro F1    : {test_res['macro_f1']*100:.2f}%")
    print(f"TEST Mirrored    : {test_m_res['top1']*100:.2f}% (top3={test_m_res['top3']*100:.2f}%)")
    print(f"TEST TTA (norm+m): {tta_top1*100:.2f}% (top3={tta_top3*100:.2f}%)")
    print("=" * 68)

    # Per-class accuracies
    y_pred = np.argmax(test_res["probs"], axis=1)
    per_class = {}
    for i, s in enumerate(CONVERSATIONAL_SIGNS):
        mask = y_test == i
        if np.any(mask):
            per_class[s] = round(float(accuracy_score(y_test[mask], y_pred[mask])), 4)
    worst = sorted(per_class.items(), key=lambda kv: kv[1])[:12]
    print("Lowest per-class test acc:", worst)

    # Save checkpoints & ONNX
    WORD_PT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "signs": CONVERSATIONAL_SIGNS,
            "seq_len": SEQ_LEN,
            "in_features": WORD_FEATURE_DIM,
            "d_model": 192,
            "n_heads": 4,
            "n_layers": 2,
            "best_epoch": best_epoch,
            "test_top1": test_res["top1"],
        },
        WORD_PT_PATH,
    )
    export_onnx(model, WORD_ONNX_PATH)
    onnx_mb = WORD_ONNX_PATH.stat().st_size / 1e6
    print(f"Exported single-file ONNX -> {WORD_ONNX_PATH} ({onnx_mb:.2f} MB)")

    # Save confusion matrix & demo sequences
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CONVERSATIONAL_SIGNS))))
    plot_confusion_matrix(cm, WORD_CM_PATH)

    save_demo_word_sequences(
        pose[idx_test],
        lh[idx_test],
        rh[idx_test],
        lh_p[idx_test],
        rh_p[idx_test],
        y_test,
        test_res["probs"],
        DEMO_WORD_SEQUENCES_PATH,
    )

    metadata = {
        "model_name": "ASLConversationNet (Conv1D + Transformer)",
        "dataset": "SorensenAI/asl-citizen-poses (curated 75 everyday conversational signs)",
        "num_classes": len(CONVERSATIONAL_SIGNS),
        "signs": CONVERSATIONAL_SIGNS,
        "categories": SIGN_CATEGORIES,
        "seq_len": SEQ_LEN,
        "feature_dim": WORD_FEATURE_DIM,
        "params": n_params,
        "onnx_size_mb": round(onnx_mb, 2),
        "train_samples": int(len(idx_train)),
        "val_samples": int(len(idx_val)),
        "test_samples": int(len(idx_test)),
        "best_epoch": int(best_epoch),
        "accuracy": round(test_res["top1"], 4),
        "top3_accuracy": round(test_res["top3"], 4),
        "top5_accuracy": round(test_res["top5"], 4),
        "macro_f1": round(test_res["macro_f1"], 4),
        "mirrored_accuracy": round(test_m_res["top1"], 4),
        "tta_accuracy": round(tta_top1, 4),
        "tta_top3_accuracy": round(tta_top3, 4),
        "training_seconds": round(time.perf_counter() - t0, 1),
    }
    WORD_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    WORD_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    summary = {**metadata, "per_class_accuracy": per_class, "lowest_classes": worst}
    WORD_EVAL_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    train()
