import { FilesetResolver, HandLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import type { Landmark } from "./features";
import {
  NUM_HAND,
  NUM_POSE,
  POSE_INDICES,
  type ConversationFrameData,
  type Point2D,
} from "./wordFeatures";

export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

// Connections inside our 11-point pose slice:
// 0=nose, 1=l_eye, 2=r_eye, 3=l_mouth, 4=r_mouth,
// 5=l_sh, 6=r_sh, 7=l_elb, 8=r_elb, 9=l_wr, 10=r_wr
const POSE_SLICE_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [5, 6],
  [5, 7], [7, 9],
  [6, 8], [8, 10],
  [1, 0], [2, 0],
  [3, 4],
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

interface TrailPoint {
  x: number;
  y: number;
  t: number;
}

function zeroHand(): Point2D[] {
  return Array.from({ length: NUM_HAND }, () => [0, 0] as Point2D);
}

function zeroPose(): Point2D[] {
  return Array.from({ length: NUM_POSE }, () => [0, 0] as Point2D);
}

export class HandTracker {
  private videoLandmarker: HandLandmarker | null = null;
  private imageLandmarker: HandLandmarker | null = null;
  private poseVideoLandmarker: PoseLandmarker | null = null;
  private indexTrail: TrailPoint[] = [];
  private pinkyTrail: TrailPoint[] = [];
  private prevWrists: { lx: number; ly: number; rx: number; ry: number; lp: number; rp: number } | null = null;

  async load(): Promise<void> {
    const vision = await FilesetResolver.forVisionTasks("/mediapipe/wasm");

    const createHands = async (mode: "VIDEO" | "IMAGE", numHands: number) => {
      try {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/models/hand_landmarker.task",
            delegate: "GPU",
          },
          runningMode: mode,
          numHands,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      } catch {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/models/hand_landmarker.task",
            delegate: "CPU",
          },
          runningMode: mode,
          numHands,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      }
    };

    const createPose = async () => {
      try {
        return await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/models/pose_landmarker_lite.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.45,
          minPosePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      } catch {
        return await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/models/pose_landmarker_lite.task",
            delegate: "CPU",
          },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.45,
          minPosePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      }
    };

    const [vl, il, pl] = await Promise.all([
      createHands("VIDEO", 2),
      createHands("IMAGE", 1),
      createPose().catch(() => null),
    ]);
    this.videoLandmarker = vl;
    this.imageLandmarker = il;
    this.poseVideoLandmarker = pl;
  }

  get isLoaded(): boolean {
    return this.videoLandmarker !== null;
  }

  get hasPose(): boolean {
    return this.poseVideoLandmarker !== null;
  }

  /** Single-hand detection for Fingerspelling (A–Z) mode. */
  detectVideo(video: HTMLVideoElement, timestampMs: number): Landmark[] | null {
    if (!this.videoLandmarker) return null;
    const result = this.videoLandmarker.detectForVideo(video, timestampMs);
    if (!result.landmarks || result.landmarks.length === 0) {
      this.trimTrails(timestampMs, true);
      return null;
    }
    const lm = result.landmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z }));
    this.indexTrail.push({ x: lm[8].x, y: lm[8].y, t: timestampMs });
    this.pinkyTrail.push({ x: lm[20].x, y: lm[20].y, t: timestampMs });
    this.trimTrails(timestampMs, false);
    return lm;
  }

  /**
   * Dual-hand + upper-body pose detection for Conversational ASL mode.
   * Coordinates are converted to aspect-preserving square space (x * w/h, y)
   * matching `ml/download_word_data.py` exactly.
   */
  detectConversationFrame(video: HTMLVideoElement, timestampMs: number): ConversationFrameData {
    const aspect = video.videoHeight > 0 ? video.videoWidth / video.videoHeight : 4 / 3;
    const handRes = this.videoLandmarker?.detectForVideo(video, timestampMs);
    const poseRes = this.poseVideoLandmarker?.detectForVideo(video, timestampMs);

    let pose: Point2D[] = zeroPose();
    let hasPose = false;
    if (poseRes?.landmarks && poseRes.landmarks.length > 0) {
      const fullPose = poseRes.landmarks[0];
      pose = POSE_INDICES.map((idx) => [fullPose[idx].x * aspect, fullPose[idx].y] as Point2D);
      hasPose = true;
    } else {
      // Fallback neutral upper-body anchor if pose momentarily drops
      pose[5] = [0.68 * aspect, 0.72];
      pose[6] = [0.32 * aspect, 0.72];
      pose[0] = [0.5 * aspect, 0.34];
    }

    let lh: Point2D[] = zeroHand();
    let rh: Point2D[] = zeroHand();
    let lp = 0;
    let rp = 0;
    const detected = handRes?.landmarks ?? [];
    const handedness = handRes?.handedness ?? [];

    const toAspectHand = (pts: ReadonlyArray<{ x: number; y: number }>): Point2D[] =>
      pts.map((p) => [p.x * aspect, p.y] as Point2D);

    if (detected.length === 1) {
      const h = toAspectHand(detected[0]);
      let assignLeft = false;
      if (hasPose) {
        const dL = Math.hypot(h[0][0] - pose[9][0], h[0][1] - pose[9][1]);
        const dR = Math.hypot(h[0][0] - pose[10][0], h[0][1] - pose[10][1]);
        assignLeft = dL <= dR;
      } else {
        const label = handedness[0]?.[0]?.categoryName?.toLowerCase() ?? "right";
        // MediaPipe unmirrored front camera reports mirrored handedness label
        assignLeft = label === "left";
      }
      if (assignLeft) {
        lh = h;
        lp = 1;
      } else {
        rh = h;
        rp = 1;
      }
    } else if (detected.length >= 2) {
      const h0 = toAspectHand(detected[0]);
      const h1 = toAspectHand(detected[1]);
      if (hasPose) {
        const cost0L1R =
          Math.hypot(h0[0][0] - pose[9][0], h0[0][1] - pose[9][1]) +
          Math.hypot(h1[0][0] - pose[10][0], h1[0][1] - pose[10][1]);
        const cost0R1L =
          Math.hypot(h0[0][0] - pose[10][0], h0[0][1] - pose[10][1]) +
          Math.hypot(h1[0][0] - pose[9][0], h1[0][1] - pose[9][1]);
        if (cost0L1R <= cost0R1L) {
          lh = h0;
          rh = h1;
        } else {
          rh = h0;
          lh = h1;
        }
      } else {
        // Larger X in unmirrored camera frame is anatomically person's left hand
        if (h0[0][0] >= h1[0][0]) {
          lh = h0;
          rh = h1;
        } else {
          rh = h0;
          lh = h1;
        }
      }
      lp = 1;
      rp = 1;
    }

    // Compute motion energy from wrist displacement relative to shoulder width
    const shW = Math.max(Math.hypot(pose[5][0] - pose[6][0], pose[5][1] - pose[6][1]), 0.15);
    let motionEnergy = 0;
    let movedCount = 0;
    if (this.prevWrists) {
      if (lp && this.prevWrists.lp) {
        motionEnergy += Math.hypot(lh[0][0] - this.prevWrists.lx, lh[0][1] - this.prevWrists.ly) / shW;
        movedCount += 1;
      }
      if (rp && this.prevWrists.rp) {
        motionEnergy += Math.hypot(rh[0][0] - this.prevWrists.rx, rh[0][1] - this.prevWrists.ry) / shW;
        movedCount += 1;
      }
      if (movedCount > 0) motionEnergy /= movedCount;
    }
    this.prevWrists = { lx: lh[0][0], ly: lh[0][1], rx: rh[0][0], ry: rh[0][1], lp, rp };

    // Hand is active when visible and roughly above the lower torso resting line
    const restLineY = hasPose ? Math.max(pose[5][1], pose[6][1]) + shW * 0.65 : 0.96;
    const lhActive = lp === 1 && lh[0][1] < restLineY;
    const rhActive = rp === 1 && rh[0][1] < restLineY;

    return {
      pose,
      lh,
      rh,
      lp,
      rp,
      handsDetected: lp + rp,
      handsActive: lhActive || rhActive,
      motionEnergy,
    };
  }

  resetMotionState(): void {
    this.prevWrists = null;
  }

  detectImage(img: HTMLImageElement): Landmark[] | null {
    if (!this.imageLandmarker) return null;
    const result = this.imageLandmarker.detect(img);
    if (!result.landmarks || result.landmarks.length === 0) return null;
    return result.landmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z }));
  }

  private trimTrails(nowMs: number, clear: boolean): void {
    if (clear) {
      this.indexTrail = [];
      this.pinkyTrail = [];
      return;
    }
    const cutoff = nowMs - 850;
    this.indexTrail = this.indexTrail.filter((p) => p.t >= cutoff);
    this.pinkyTrail = this.pinkyTrail.filter((p) => p.t >= cutoff);
  }

  /** Lightweight trajectory booster for dynamic letters J (pinky hook) & Z (index zig-zag). */
  detectMotionBoost(lm: ReadonlyArray<Landmark>): { letter: "J" | "Z"; strength: number } | null {
    if (this.indexTrail.length >= 10) {
      let dirChanges = 0;
      let prevSign = 0;
      let totalDx = 0;
      for (let i = 2; i < this.indexTrail.length; i += 2) {
        const dx = this.indexTrail[i].x - this.indexTrail[i - 2].x;
        totalDx += Math.abs(dx);
        if (Math.abs(dx) > 0.025) {
          const sign = dx > 0 ? 1 : -1;
          if (prevSign !== 0 && sign !== prevSign) dirChanges += 1;
          prevSign = sign;
        }
      }
      if (dirChanges >= 2 && totalDx > 0.18 && lm[8].y < lm[6].y && lm[12].y > lm[10].y) {
        return { letter: "Z", strength: 0.48 };
      }
    }

    if (this.pinkyTrail.length >= 8) {
      const start = this.pinkyTrail[0];
      const end = this.pinkyTrail[this.pinkyTrail.length - 1];
      const dy = end.y - start.y;
      const dx = Math.abs(end.x - start.x);
      if (dy > 0.09 && dx > 0.05 && lm[20].y < lm[18].y && lm[8].y > lm[6].y) {
        return { letter: "J", strength: 0.45 };
      }
    }
    return null;
  }

  dispose(): void {
    this.videoLandmarker?.close();
    this.imageLandmarker?.close();
    this.poseVideoLandmarker?.close();
    this.videoLandmarker = null;
    this.imageLandmarker = null;
    this.poseVideoLandmarker = null;
  }
}

export function drawHandSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: ReadonlyArray<Landmark>,
  width: number,
  height: number,
  options?: { mirror?: boolean; accentColor?: string; holdProgress?: number }
): void {
  const mirror = options?.mirror ?? false;
  const accent = options?.accentColor ?? "#6366f1";
  const progress = options?.holdProgress ?? 0;

  ctx.clearRect(0, 0, width, height);

  const px = (lm: Landmark) => (mirror ? 1 - lm.x : lm.x) * width;
  const py = (lm: Landmark) => lm.y * height;

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = progress > 0.05 ? "#22d3ee" : accent;
  ctx.shadowColor = progress > 0.05 ? "rgba(34,211,238,0.6)" : "rgba(99,102,241,0.55)";
  ctx.shadowBlur = 10;
  ctx.lineWidth = Math.max(2.5, width / 260);

  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(px(landmarks[a]), py(landmarks[a]));
    ctx.lineTo(px(landmarks[b]), py(landmarks[b]));
    ctx.stroke();
  }

  ctx.shadowBlur = 0;
  for (let i = 0; i < landmarks.length; i++) {
    const x = px(landmarks[i]);
    const y = py(landmarks[i]);
    const isTip = FINGERTIPS.has(i);
    const radius = isTip ? Math.max(5.5, width / 120) : Math.max(3.5, width / 180);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = isTip ? "#ecfeff" : "#e0e7ff";
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = progress > 0.05 ? "#06b6d4" : "#4f46e5";
    ctx.stroke();
  }
  ctx.restore();
}

/** Draw upper-body pose + dual-hand skeleton for Conversational ASL mode. */
export function drawConversationSkeleton(
  ctx: CanvasRenderingContext2D,
  frame: Pick<ConversationFrameData, "pose" | "lh" | "rh" | "lp" | "rp">,
  width: number,
  height: number,
  options?: { mirror?: boolean; aspect?: number; progress?: number; demoCenter?: boolean }
): void {
  const mirror = options?.mirror ?? false;
  const progress = options?.progress ?? 0;
  const demoCenter = options?.demoCenter ?? false;
  const aspect = options?.aspect ?? (height > 0 ? width / height : 4 / 3);

  ctx.clearRect(0, 0, width, height);

  let sx = (xAspect: number) => (mirror ? 1 - xAspect / aspect : xAspect / aspect) * width;
  let sy = (y: number) => y * height;

  if (demoCenter) {
    // Center pose smoothly inside demo stage canvas regardless of source aspect
    const cx = 0.5 * (frame.pose[5][0] + frame.pose[6][0]);
    const cy = 0.5 * (frame.pose[5][1] + frame.pose[6][1]);
    const shW = Math.max(Math.hypot(frame.pose[5][0] - frame.pose[6][0], frame.pose[5][1] - frame.pose[6][1]), 0.12);
    const scale = Math.min(width, height) * 0.28 / shW;
    sx = (x: number) => width * 0.5 + (mirror ? -(x - cx) : x - cx) * scale;
    sy = (y: number) => height * 0.58 + (y - cy) * scale;
  }

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Subtle upper-body pose lines
  ctx.strokeStyle = "rgba(148, 163, 184, 0.42)";
  ctx.lineWidth = Math.max(2, width / 320);
  for (const [a, b] of POSE_SLICE_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(sx(frame.pose[a][0]), sy(frame.pose[a][1]));
    ctx.lineTo(sx(frame.pose[b][0]), sy(frame.pose[b][1]));
    ctx.stroke();
  }
  for (let i = 0; i < frame.pose.length; i++) {
    ctx.beginPath();
    ctx.arc(sx(frame.pose[i][0]), sy(frame.pose[i][1]), i === 0 ? 5 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(226, 232, 240, 0.55)";
    ctx.fill();
  }

  const drawOneHand = (pts: Point2D[], stroke: string, glow: string, tipFill: string) => {
    ctx.save();
    ctx.strokeStyle = progress > 0.2 ? "#22d3ee" : stroke;
    ctx.shadowColor = glow;
    ctx.shadowBlur = 10;
    ctx.lineWidth = Math.max(2.5, width / 290);
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(sx(pts[a][0]), sy(pts[a][1]));
      ctx.lineTo(sx(pts[b][0]), sy(pts[b][1]));
      ctx.stroke();
    }
    ctx.shadowBlur = 0;
    for (let i = 0; i < pts.length; i++) {
      const isTip = FINGERTIPS.has(i);
      ctx.beginPath();
      ctx.arc(sx(pts[i][0]), sy(pts[i][1]), isTip ? 4.8 : 3, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? tipFill : "#e2e8f0";
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
    ctx.restore();
  };

  if (frame.lp >= 0.5) drawOneHand(frame.lh, "#818cf8", "rgba(129,140,248,0.6)", "#e0e7ff");
  if (frame.rp >= 0.5) drawOneHand(frame.rh, "#22d3ee", "rgba(34,211,238,0.6)", "#ecfeff");

  ctx.restore();
}
