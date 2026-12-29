/**
 * Exact TypeScript mirror of `ml/word_features.py`.
 * Produces a flat Float32Array of length SEQ_LEN * WORD_FEATURE_DIM (32 * 298 = 9536).
 */

export const NUM_POSE = 11;
export const NUM_HAND = 21;
export const SEQ_LEN = 32;
export const BODY_POS_DIM = (NUM_POSE + NUM_HAND + NUM_HAND) * 2; // 106
export const WORD_FEATURE_DIM = BODY_POS_DIM + NUM_HAND * 2 * 2 + 2 + BODY_POS_DIM; // 298

// Upper-body MediaPipe Pose indices: nose, eyes, mouth, shoulders, elbows, wrists
export const POSE_INDICES: ReadonlyArray<number> = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16];

export type Point2D = [number, number];

export interface ConversationFrameData {
  pose: Point2D[]; // 11 aspect-corrected [x, y] points
  lh: Point2D[];   // 21 aspect-corrected [x, y] points
  rh: Point2D[];   // 21 aspect-corrected [x, y] points
  lp: number;      // 0 or 1
  rp: number;      // 0 or 1
  handsDetected: number;
  handsActive: boolean;
  motionEnergy: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function median(vals: number[]): number {
  if (vals.length === 0) return 0;
  const s = vals.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function makeZeroHand(): Point2D[] {
  return Array.from({ length: NUM_HAND }, () => [0, 0] as Point2D);
}

/** Resample raw variable-length sequence to fixed `targetLen` frames. */
export function resampleSequence(
  frames: ReadonlyArray<Pick<ConversationFrameData, "pose" | "lh" | "rh" | "lp" | "rp">>,
  targetLen = SEQ_LEN
): Array<{ pose: Point2D[]; lh: Point2D[]; rh: Point2D[]; lp: number; rp: number }> {
  const tIn = frames.length;
  if (tIn === 0) throw new Error("Cannot resample empty sequence.");

  const cloneFrame = (f: Pick<ConversationFrameData, "pose" | "lh" | "rh" | "lp" | "rp">) => ({
    pose: f.pose.map((p) => [p[0], p[1]] as Point2D),
    lh: f.lh.map((p) => [p[0], p[1]] as Point2D),
    rh: f.rh.map((p) => [p[0], p[1]] as Point2D),
    lp: f.lp >= 0.5 ? 1 : 0,
    rp: f.rp >= 0.5 ? 1 : 0,
  });

  if (tIn === 1) {
    return Array.from({ length: targetLen }, () => cloneFrame(frames[0]));
  }
  if (tIn === targetLen) {
    return frames.map(cloneFrame);
  }

  const out: Array<{ pose: Point2D[]; lh: Point2D[]; rh: Point2D[]; lp: number; rp: number }> = [];
  for (let k = 0; k < targetLen; k++) {
    const x = (k * (tIn - 1)) / (targetLen - 1);
    const i0 = Math.floor(x);
    const i1 = Math.min(i0 + 1, tIn - 1);
    const w = x - i0;
    const nearest = Math.round(x);

    const f0 = frames[i0];
    const f1 = frames[i1];
    const fn = frames[nearest];

    const pose: Point2D[] = new Array(NUM_POSE);
    for (let i = 0; i < NUM_POSE; i++) {
      pose[i] = [
        (1 - w) * f0.pose[i][0] + w * f1.pose[i][0],
        (1 - w) * f0.pose[i][1] + w * f1.pose[i][1],
      ];
    }

    let lh: Point2D[] = makeZeroHand();
    let lp = 0;
    if (f0.lp >= 0.5 && f1.lp >= 0.5) {
      for (let i = 0; i < NUM_HAND; i++) {
        lh[i] = [(1 - w) * f0.lh[i][0] + w * f1.lh[i][0], (1 - w) * f0.lh[i][1] + w * f1.lh[i][1]];
      }
      lp = 1;
    } else if (fn.lp >= 0.5) {
      lh = fn.lh.map((p) => [p[0], p[1]] as Point2D);
      lp = 1;
    }

    let rh: Point2D[] = makeZeroHand();
    let rp = 0;
    if (f0.rp >= 0.5 && f1.rp >= 0.5) {
      for (let i = 0; i < NUM_HAND; i++) {
        rh[i] = [(1 - w) * f0.rh[i][0] + w * f1.rh[i][0], (1 - w) * f0.rh[i][1] + w * f1.rh[i][1]];
      }
      rp = 1;
    } else if (fn.rp >= 0.5) {
      rh = fn.rh.map((p) => [p[0], p[1]] as Point2D);
      rp = 1;
    }

    out.push({ pose, lh, rh, lp, rp });
  }
  return out;
}

/**
 * Extract flattened (SEQ_LEN * WORD_FEATURE_DIM) Float32Array features.
 * Matches Python `extract_word_sequence_features` to < 1e-4 precision.
 */
export function extractWordSequenceFeatures(
  frames: ReadonlyArray<Pick<ConversationFrameData, "pose" | "lh" | "rh" | "lp" | "rp">>,
  seqLen = SEQ_LEN
): Float32Array {
  const resampled = resampleSequence(frames, seqLen);

  // Median torso anchor across frames with valid shoulders (pose[5]=L_sh, pose[6]=R_sh)
  const midXs: number[] = [];
  const midYs: number[] = [];
  const shWs: number[] = [];
  for (let t = 0; t < seqLen; t++) {
    const sl = resampled[t].pose[5];
    const sr = resampled[t].pose[6];
    const sw = Math.hypot(sl[0] - sr[0], sl[1] - sr[1]);
    if (sw > 1e-4) {
      midXs.push(0.5 * (sl[0] + sr[0]));
      midYs.push(0.5 * (sl[1] + sr[1]));
      shWs.push(sw);
    }
  }

  const refCx = midXs.length > 0 ? median(midXs) : 0.5;
  const refCy = midYs.length > 0 ? median(midYs) : 0.5;
  const refScale = shWs.length > 0 ? Math.max(median(shWs), 1e-4) : 0.25;

  const feats = new Float32Array(seqLen * WORD_FEATURE_DIM);
  const bodyPos = new Float32Array(seqLen * BODY_POS_DIM);

  const lhShapeOff = BODY_POS_DIM;
  const rhShapeOff = BODY_POS_DIM + NUM_HAND * 2;
  const presOff = BODY_POS_DIM + NUM_HAND * 4;
  const velOff = presOff + 2;
  const poseDim = NUM_POSE * 2;

  for (let t = 0; t < seqLen; t++) {
    const f = resampled[t];
    const bOff = t * BODY_POS_DIM;
    const fOff = t * WORD_FEATURE_DIM;

    // 1. Pose in torso frame (22)
    for (let i = 0; i < NUM_POSE; i++) {
      bodyPos[bOff + 2 * i] = clamp((f.pose[i][0] - refCx) / refScale, -5, 5);
      bodyPos[bOff + 2 * i + 1] = clamp((f.pose[i][1] - refCy) / refScale, -5, 5);
    }

    // 2. Left hand body frame + wrist shape (42 + 42)
    const lhOk = f.lp >= 0.5;
    if (lhOk) {
      const wx = f.lh[0][0];
      const wy = f.lh[0][1];
      const palm = Math.max(Math.hypot(f.lh[9][0] - wx, f.lh[9][1] - wy), 1e-4);
      const baseB = poseDim;
      for (let i = 0; i < NUM_HAND; i++) {
        bodyPos[bOff + baseB + 2 * i] = clamp((f.lh[i][0] - refCx) / refScale, -5, 5);
        bodyPos[bOff + baseB + 2 * i + 1] = clamp((f.lh[i][1] - refCy) / refScale, -5, 5);
        feats[fOff + lhShapeOff + 2 * i] = clamp((f.lh[i][0] - wx) / palm, -4, 4);
        feats[fOff + lhShapeOff + 2 * i + 1] = clamp((f.lh[i][1] - wy) / palm, -4, 4);
      }
    }

    // 3. Right hand body frame + wrist shape (42 + 42)
    const rhOk = f.rp >= 0.5;
    if (rhOk) {
      const wx = f.rh[0][0];
      const wy = f.rh[0][1];
      const palm = Math.max(Math.hypot(f.rh[9][0] - wx, f.rh[9][1] - wy), 1e-4);
      const baseB = poseDim + NUM_HAND * 2;
      for (let i = 0; i < NUM_HAND; i++) {
        bodyPos[bOff + baseB + 2 * i] = clamp((f.rh[i][0] - refCx) / refScale, -5, 5);
        bodyPos[bOff + baseB + 2 * i + 1] = clamp((f.rh[i][1] - refCy) / refScale, -5, 5);
        feats[fOff + rhShapeOff + 2 * i] = clamp((f.rh[i][0] - wx) / palm, -4, 4);
        feats[fOff + rhShapeOff + 2 * i + 1] = clamp((f.rh[i][1] - wy) / palm, -4, 4);
      }
    }

    // Copy bodyPos into [0..106]
    for (let j = 0; j < BODY_POS_DIM; j++) {
      feats[fOff + j] = bodyPos[bOff + j];
    }

    // 4. Presence flags [190..192]
    feats[fOff + presOff] = lhOk ? 1 : 0;
    feats[fOff + presOff + 1] = rhOk ? 1 : 0;

    // 5. Velocity [192..298]
    if (t > 0) {
      const pOff = (t - 1) * BODY_POS_DIM;
      const prev = resampled[t - 1];
      for (let j = 0; j < poseDim; j++) {
        feats[fOff + velOff + j] = bodyPos[bOff + j] - bodyPos[pOff + j];
      }
      if (lhOk && prev.lp >= 0.5) {
        const s = poseDim;
        const e = poseDim + NUM_HAND * 2;
        for (let j = s; j < e; j++) {
          feats[fOff + velOff + j] = bodyPos[bOff + j] - bodyPos[pOff + j];
        }
      }
      if (rhOk && prev.rp >= 0.5) {
        const s = poseDim + NUM_HAND * 2;
        for (let j = s; j < BODY_POS_DIM; j++) {
          feats[fOff + velOff + j] = bodyPos[bOff + j] - bodyPos[pOff + j];
        }
      }
    }
  }

  for (let i = 0; i < feats.length; i++) {
    if (!Number.isFinite(feats[i])) feats[i] = 0;
  }
  return feats;
}
