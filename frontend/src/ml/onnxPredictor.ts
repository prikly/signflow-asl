import * as ort from "onnxruntime-web";
import { CLASSES, extractFeatures, type Landmark } from "./features";

export interface PredictionItem {
  letter: string;
  confidence: number;
}

export interface PredictionResult {
  letter: string;
  confidence: number;
  top3: PredictionItem[];
  probs: Float32Array;
  latencyMs: number;
}

function softmax(logits: Float32Array): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(logits[i] - maxVal);
    exps[i] = v;
    sum += v;
  }
  for (let i = 0; i < logits.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

export class ASLOnnxPredictor {
  private session: ort.InferenceSession | null = null;
  private inputName = "features";
  private smoothedProbs: Float32Array | null = null;
  private emaAlpha = 0.42;

  async load(modelUrl = "/models/asl_landmark_net.onnx"): Promise<void> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    this.inputName = this.session.inputNames[0] || "features";
  }

  get isLoaded(): boolean {
    return this.session !== null;
  }

  resetSmoothing(): void {
    this.smoothedProbs = null;
  }

  async predict(
    landmarks: ReadonlyArray<Landmark>,
    options?: { useSmoothing?: boolean; motionBoost?: { letter: "J" | "Z"; strength: number } | null }
  ): Promise<PredictionResult> {
    if (!this.session) {
      throw new Error("ONNX model not loaded yet.");
    }
    const t0 = performance.now();
    const features = extractFeatures(landmarks);
    const inputTensor = new ort.Tensor("float32", features, [1, 88]);
    const outputs = await this.session.run({ [this.inputName]: inputTensor });
    const outName = this.session.outputNames[0] || "logits";
    const logits = outputs[outName].data as Float32Array;
    const rawProbs = softmax(logits);

    // Optional lightweight motion boost for dynamic letters J & Z
    if (options?.motionBoost) {
      const idx = CLASSES.indexOf(options.motionBoost.letter);
      if (idx >= 0) {
        const boost = options.motionBoost.strength;
        rawProbs[idx] = Math.min(0.99, rawProbs[idx] + boost);
        let s = 0;
        for (let i = 0; i < rawProbs.length; i++) s += rawProbs[i];
        for (let i = 0; i < rawProbs.length; i++) rawProbs[i] /= s;
      }
    }

    let probs = rawProbs;
    if (options?.useSmoothing !== false) {
      if (!this.smoothedProbs) {
        this.smoothedProbs = new Float32Array(rawProbs);
      } else {
        for (let i = 0; i < rawProbs.length; i++) {
          this.smoothedProbs[i] =
            this.emaAlpha * rawProbs[i] + (1 - this.emaAlpha) * this.smoothedProbs[i];
        }
      }
      probs = this.smoothedProbs;
    }

    const indices = Array.from({ length: probs.length }, (_, i) => i);
    indices.sort((a, b) => probs[b] - probs[a]);

    const top3: PredictionItem[] = indices.slice(0, 3).map((i) => ({
      letter: CLASSES[i],
      confidence: probs[i],
    }));

    return {
      letter: top3[0].letter,
      confidence: top3[0].confidence,
      top3,
      probs,
      latencyMs: performance.now() - t0,
    };
  }
}
