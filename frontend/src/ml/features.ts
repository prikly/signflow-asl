/**
 * Deterministic 88-dim hand landmark feature extractor.
 * Mirrors `ml/features.py` bit-for-bit and is verified against `tests/parity_fixture.json`.
 */

export type Landmark = { x: number; y: number; z: number };

const JOINT_ANGLE_TRIPLES: ReadonlyArray<readonly [number, number, number]> = [
  [0, 1, 2], [1, 2, 3], [2, 3, 4],          // Thumb
  [0, 5, 6], [5, 6, 7], [6, 7, 8],          // Index
  [0, 9, 10], [9, 10, 11], [10, 11, 12],    // Middle
  [0, 13, 14], [13, 14, 15], [14, 15, 16],  // Ring
  [0, 17, 18], [17, 18, 19], [18, 19, 20],  // Pinky
];

const DISTANCE_PAIRS: ReadonlyArray<readonly [number, number]> = [
  [4, 0], [8, 0], [12, 0], [16, 0], [20, 0],
  [4, 8], [4, 12], [4, 16], [4, 20],
  [8, 12],
];

const EPS = 1e-6;

export const FEATURE_DIM = 88;
export const CLASSES: string[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

export function extractFeatures(landmarks: ReadonlyArray<Landmark>): Float32Array {
  if (landmarks.length !== 21) {
    throw new Error(`Expected 21 landmarks, got ${landmarks.length}`);
  }

  const wx = landmarks[0].x;
  const wy = landmarks[0].y;
  const wz = landmarks[0].z;

  const relX = new Float32Array(21);
  const relY = new Float32Array(21);
  const relZ = new Float32Array(21);

  let maxDist = 0;
  for (let i = 0; i < 21; i++) {
    const dx = landmarks[i].x - wx;
    const dy = landmarks[i].y - wy;
    const dz = landmarks[i].z - wz;
    relX[i] = dx;
    relY[i] = dy;
    relZ[i] = dz;
    const d = Math.hypot(dx, dy, dz);
    if (d > maxDist) maxDist = d;
  }

  const scale = maxDist < EPS ? EPS : maxDist;
  const out = new Float32Array(FEATURE_DIM);

  // [0:63] wrist-centered, max-radius-normalized (x, y, z) coordinates
  const normX = new Float32Array(21);
  const normY = new Float32Array(21);
  const normZ = new Float32Array(21);
  for (let i = 0; i < 21; i++) {
    normX[i] = relX[i] / scale;
    normY[i] = relY[i] / scale;
    normZ[i] = relZ[i] / scale;
    out[i * 3] = normX[i];
    out[i * 3 + 1] = normY[i];
    out[i * 3 + 2] = normZ[i];
  }

  // [63:78] 15 finger joint flexion cosine similarities
  for (let idx = 0; idx < JOINT_ANGLE_TRIPLES.length; idx++) {
    const [a, b, c] = JOINT_ANGLE_TRIPLES[idx];
    const v1x = normX[a] - normX[b];
    const v1y = normY[a] - normY[b];
    const v1z = normZ[a] - normZ[b];
    const v2x = normX[c] - normX[b];
    const v2y = normY[c] - normY[b];
    const v2z = normZ[c] - normZ[b];
    const n1 = Math.hypot(v1x, v1y, v1z);
    const n2 = Math.hypot(v2x, v2y, v2z);
    const dot = v1x * v2x + v1y * v2y + v1z * v2z;
    const cos = dot / (n1 * n2 + EPS);
    out[63 + idx] = cos < -1 ? -1 : cos > 1 ? 1 : cos;
  }

  // [78:88] 10 normalized pairwise distances
  for (let idx = 0; idx < DISTANCE_PAIRS.length; idx++) {
    const [i, j] = DISTANCE_PAIRS[idx];
    out[78 + idx] = Math.hypot(
      normX[i] - normX[j],
      normY[i] - normY[j],
      normZ[i] - normZ[j]
    );
  }

  return out;
}

export function tuplesToLandmarks(tuples: ReadonlyArray<[number, number, number]>): Landmark[] {
  return tuples.map(([x, y, z]) => ({ x, y, z }));
}
