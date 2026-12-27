import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import type { Landmark } from "./features";

export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const FINGERTIPS = new Set([4, 8, 12, 16, 20]);

interface TrailPoint {
  x: number;
  y: number;
  t: number;
}

export class HandTracker {
  private videoLandmarker: HandLandmarker | null = null;
  private imageLandmarker: HandLandmarker | null = null;
  private indexTrail: TrailPoint[] = [];
  private pinkyTrail: TrailPoint[] = [];

  async load(): Promise<void> {
    const vision = await FilesetResolver.forVisionTasks("/mediapipe/wasm");

    const createWithFallback = async (mode: "VIDEO" | "IMAGE") => {
      try {
        return await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "/models/hand_landmarker.task",
            delegate: "GPU",
          },
          runningMode: mode,
          numHands: 1,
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
          numHands: 1,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      }
    };

    this.videoLandmarker = await createWithFallback("VIDEO");
    this.imageLandmarker = await createWithFallback("IMAGE");
  }

  get isLoaded(): boolean {
    return this.videoLandmarker !== null;
  }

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
    // Check Z: index extended, rapid horizontal reversal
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

    // Check J: pinky extended, downward curve/hook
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
    this.videoLandmarker = null;
    this.imageLandmarker = null;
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

  // Soft outer glow connections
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

  // Draw landmarks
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
