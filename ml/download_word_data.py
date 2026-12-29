"""Download and parse curated 75 conversational ASL clips from SorensenAI/asl-citizen-poses."""

from __future__ import annotations

import re
import struct
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ml.word_config import (
    CONVERSATIONAL_SIGNS,
    DATA_WORD_DIR,
    GITATTR_URL,
    INTERMEDIATE_LEN,
    NUM_HAND,
    NUM_POSE,
    POSE_INDICES,
    RESOLVE_BASE_URL,
    SIGN_TO_IDX,
    WORD_DATASET_NPZ,
)


def parse_gloss_from_path(path: str) -> str:
    stem = path.rsplit("/", 1)[-1]
    if stem.endswith(".pose"):
        stem = stem[:-5]
    gloss = stem.split("-", 1)[1] if "-" in stem else stem
    gloss = re.sub(r"^seed", "", gloss)
    gloss = gloss.replace("[[:space:]]", " ")
    gloss = re.sub(r"\s*\d+$", "", gloss).strip().upper()
    return gloss


def list_matching_pose_paths(target_signs: set[str]) -> list[tuple[str, str]]:
    print(f"Fetching file index from {GITATTR_URL} ...")
    txt = urllib.request.urlopen(GITATTR_URL, timeout=30).read().decode("utf-8", "ignore")
    matches: list[tuple[str, str]] = []
    for line in txt.splitlines():
        if "poses_batches/" not in line or ".pose " not in line:
            continue
        raw_path = line.split(" filter=", 1)[0].strip()
        gloss = parse_gloss_from_path(raw_path)
        if gloss in target_signs:
            clean_path = raw_path.replace("[[:space:]]", " ")
            matches.append((clean_path, gloss))
    return matches


def decode_pose_v020(data: bytes) -> dict:
    """Pure-Python parser for pose-format v0.20 binary (.pose) files."""
    pos = 0

    def read_fmt(fmt: str):
        nonlocal pos
        sz = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, data, pos)
        pos += sz
        return vals

    (_version,) = read_fmt("<f")
    w, h, _d = read_fmt("<HHH")
    (n_components,) = read_fmt("<H")
    total_pts = 0
    offsets: dict[str, tuple[int, int]] = {}
    for _ in range(n_components):
        (name_len,) = read_fmt("<H")
        name = data[pos : pos + name_len].decode("utf-8")
        pos += name_len
        (fmt_len,) = read_fmt("<H")
        pos += fmt_len
        n_pts, n_limbs, n_colors = read_fmt("<HHH")
        for _ in range(n_pts):
            (plen,) = read_fmt("<H")
            pos += plen
        pos += n_limbs * 4 + n_colors * 6
        offsets[name] = (total_pts, total_pts + n_pts)
        total_pts += n_pts

    fps, n_frames, n_people = read_fmt("<fIH")
    if n_frames <= 0 or n_people <= 0:
        raise ValueError(f"Invalid frame/people count: {n_frames}/{n_people}")

    body_count = n_frames * n_people * total_pts * 3
    conf_count = n_frames * n_people * total_pts
    coords = np.frombuffer(data, dtype="<f4", count=body_count, offset=pos).reshape(
        n_frames, n_people, total_pts, 3
    )
    conf = np.frombuffer(
        data, dtype="<f4", count=conf_count, offset=pos + body_count * 4
    ).reshape(n_frames, n_people, total_pts)

    ps, pe = offsets["POSE_LANDMARKS"]
    ls, le = offsets["LEFT_HAND_LANDMARKS"]
    rs, re = offsets["RIGHT_HAND_LANDMARKS"]
    return {
        "w": float(w),
        "h": float(h),
        "fps": float(fps),
        "pose": coords[:, 0, ps:pe, :2].copy(),
        "pose_conf": conf[:, 0, ps:pe].copy(),
        "lh": coords[:, 0, ls:le, :2].copy(),
        "lh_conf": conf[:, 0, ls:le].copy(),
        "rh": coords[:, 0, rs:re, :2].copy(),
        "rh_conf": conf[:, 0, rs:re].copy(),
    }


def _resample_clip(
    pose_11: np.ndarray,
    lh: np.ndarray,
    rh: np.ndarray,
    lh_present: np.ndarray,
    rh_present: np.ndarray,
    target_len: int = INTERMEDIATE_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_in = pose_11.shape[0]
    if t_in == target_len:
        return pose_11, lh, rh, lh_present, rh_present

    xs = np.linspace(0.0, float(t_in - 1), target_len, dtype=np.float32)
    i0 = np.floor(xs).astype(np.int32)
    i1 = np.minimum(i0 + 1, t_in - 1)
    alpha = (xs - i0)[:, None, None]

    pose_out = (1.0 - alpha) * pose_11[i0] + alpha * pose_11[i1]

    def interp_hand(h_arr: np.ndarray, p_arr: np.ndarray):
        nearest = np.round(xs).astype(np.int32)
        p_out = (p_arr[nearest] >= 0.5).astype(np.float32)
        h_out = np.zeros((target_len, NUM_HAND, 2), dtype=np.float32)
        for k in range(target_len):
            a_ok = p_arr[i0[k]] >= 0.5
            b_ok = p_arr[i1[k]] >= 0.5
            if a_ok and b_ok:
                w = float(xs[k] - i0[k])
                h_out[k] = (1.0 - w) * h_arr[i0[k]] + w * h_arr[i1[k]]
                p_out[k] = 1.0
            elif p_out[k] >= 0.5:
                h_out[k] = h_arr[nearest[k]]
        return h_out, p_out

    lh_out, lh_p_out = interp_hand(lh, lh_present)
    rh_out, rh_p_out = interp_hand(rh, rh_present)
    return pose_out.astype(np.float32), lh_out, rh_out, lh_p_out, rh_p_out


def process_pose_clip(decoded: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    h = max(decoded["h"], 1.0)
    pose_11 = np.nan_to_num(decoded["pose"][:, POSE_INDICES, :], nan=0.0, posinf=0.0, neginf=0.0) / h
    lh = np.nan_to_num(decoded["lh"], nan=0.0, posinf=0.0, neginf=0.0) / h
    rh = np.nan_to_num(decoded["rh"], nan=0.0, posinf=0.0, neginf=0.0) / h

    lh_conf = np.nan_to_num(decoded["lh_conf"], nan=0.0)
    rh_conf = np.nan_to_num(decoded["rh_conf"], nan=0.0)

    lh_valid_pts = np.any(np.abs(lh) > 1e-6, axis=(1, 2))
    rh_valid_pts = np.any(np.abs(rh) > 1e-6, axis=(1, 2))
    lh_present = ((lh_conf.mean(axis=1) >= 0.1) & lh_valid_pts).astype(np.float32)
    rh_present = ((rh_conf.mean(axis=1) >= 0.1) & rh_valid_pts).astype(np.float32)

    lh[lh_present < 0.5] = 0.0
    rh[rh_present < 0.5] = 0.0

    # Active-segment trim: keep frames between first and last frame with at least one hand
    active = np.where((lh_present > 0.5) | (rh_present > 0.5))[0]
    if active.size < 6:
        return None
    start = max(0, int(active[0]) - 2)
    end = min(pose_11.shape[0], int(active[-1]) + 3)
    if end - start < 6:
        return None

    pose_11 = pose_11[start:end]
    lh = lh[start:end]
    rh = rh[start:end]
    lh_present = lh_present[start:end]
    rh_present = rh_present[start:end]

    # Sanity check shoulder width
    sh_l = pose_11[:, 5, :]  # POSE_INDICES[5] == 11 (left shoulder)
    sh_r = pose_11[:, 6, :]  # POSE_INDICES[6] == 12 (right shoulder)
    sh_d = np.hypot(sh_l[:, 0] - sh_r[:, 0], sh_l[:, 1] - sh_r[:, 1])
    if float(np.median(sh_d)) < 0.05 or not np.all(np.isfinite(pose_11)):
        return None

    return _resample_clip(pose_11, lh, rh, lh_present, rh_present, INTERMEDIATE_LEN)


def _download_and_parse(item: tuple[str, str], retries: int = 3):
    rel_path, gloss = item
    url = RESOLVE_BASE_URL + urllib.parse.quote(rel_path)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SignFlow/2.0"})
            data = urllib.request.urlopen(req, timeout=25).read()
            decoded = decode_pose_v020(data)
            processed = process_pose_clip(decoded)
            if processed is None:
                return None, "filtered"
            return (processed, gloss, rel_path), None
        except Exception as exc:
            last_err = exc
            time.sleep(0.35 * (attempt + 1))
    return None, f"error: {last_err}"


def download_and_build(force: bool = False, max_workers: int = 16) -> Path:
    DATA_WORD_DIR.mkdir(parents=True, exist_ok=True)
    if WORD_DATASET_NPZ.exists() and not force:
        print(f"[skip] Dataset already exists at {WORD_DATASET_NPZ}")
        return WORD_DATASET_NPZ

    target_set = set(CONVERSATIONAL_SIGNS)
    matches = list_matching_pose_paths(target_set)
    print(f"Found {len(matches)} clips across {len(target_set)} conversational signs.")

    poses, lhs, rhs, lh_ps, rh_ps, labels, clip_ids = [], [], [], [], [], [], []
    filtered_count = 0
    error_count = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_download_and_parse, item) for item in matches]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading .pose clips"):
            res, status = fut.result()
            if res is None:
                if status == "filtered":
                    filtered_count += 1
                else:
                    error_count += 1
                continue
            (pose_11, lh, rh, lh_p, rh_p), gloss, rel_path = res
            poses.append(pose_11.astype(np.float16))
            lhs.append(lh.astype(np.float16))
            rhs.append(rh.astype(np.float16))
            lh_ps.append(lh_p.astype(np.uint8))
            rh_ps.append(rh_p.astype(np.uint8))
            labels.append(SIGN_TO_IDX[gloss])
            clip_ids.append(rel_path.rsplit("/", 1)[-1])

    print(
        f"Saved {len(labels)} valid clips | filtered={filtered_count} | errors={error_count} "
        f"| error_rate={error_count / max(len(matches), 1) * 100:.2f}%"
    )
    if len(labels) < 1500:
        raise RuntimeError(f"Too few valid clips downloaded ({len(labels)}).")

    np.savez_compressed(
        WORD_DATASET_NPZ,
        pose=np.stack(poses, axis=0),           # (N, 48, 11, 2) float16
        lh=np.stack(lhs, axis=0),               # (N, 48, 21, 2) float16
        rh=np.stack(rhs, axis=0),               # (N, 48, 21, 2) float16
        lh_present=np.stack(lh_ps, axis=0),     # (N, 48) uint8
        rh_present=np.stack(rh_ps, axis=0),     # (N, 48) uint8
        labels=np.asarray(labels, dtype=np.int64),
        clip_ids=np.asarray(clip_ids),
        signs=np.asarray(CONVERSATIONAL_SIGNS),
    )
    size_mb = WORD_DATASET_NPZ.stat().st_size / 1e6
    print(f"Wrote {WORD_DATASET_NPZ} ({size_mb:.1f} MB)")

    # Print per-class distribution check
    counts = np.bincount(np.asarray(labels), minlength=len(CONVERSATIONAL_SIGNS))
    low = [(CONVERSATIONAL_SIGNS[i], int(counts[i])) for i in range(len(CONVERSATIONAL_SIGNS)) if counts[i] < 20]
    print(f"Class clip count: min={int(counts.min())}, median={int(np.median(counts))}, max={int(counts.max())}")
    if low:
        print(f"Classes with <20 clips: {low}")
    return WORD_DATASET_NPZ


if __name__ == "__main__":
    download_and_build()
