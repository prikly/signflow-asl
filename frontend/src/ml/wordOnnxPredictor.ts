import * as ort from "onnxruntime-web";
import {
  extractWordSequenceFeatures,
  SEQ_LEN,
  WORD_FEATURE_DIM,
  type ConversationFrameData,
} from "./wordFeatures";

export interface WordPredictionResult {
  sign: string;
  confidence: number;
  top3: Array<{ sign: string; confidence: number }>;
  latencyMs: number;
}

export interface WordModelMetadata {
  model_name: string;
  dataset: string;
  num_classes: number;
  signs: string[];
  categories: Record<string, string[]>;
  seq_len: number;
  feature_dim: number;
  params: number;
  onnx_size_mb: number;
  onnx_cpu_latency_ms?: number;
  train_samples: number;
  val_samples: number;
  test_samples: number;
  best_epoch: number;
  accuracy: number;
  top3_accuracy: number;
  top5_accuracy: number;
  macro_f1: number;
  mirrored_accuracy: number;
  tta_accuracy?: number;
  tta_top3_accuracy?: number;
}

export interface DemoWordSequence {
  category: string;
  pose: Array<Array<[number, number]>>;
  lh: Array<Array<[number, number]>>;
  rh: Array<Array<[number, number]>>;
  lp: number[];
  rp: number[];
}

function softmax(logits: Float32Array): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  const inv = 1 / (sum || 1);
  for (let i = 0; i < exps.length; i++) exps[i] *= inv;
  return exps;
}

export class ASLWordOnnxPredictor {
  private session: ort.InferenceSession | null = null;
  private inputName = "sequence";
  private outputName = "logits";
  private signs: string[] = [];

  async load(modelUrl = "/models/asl_word_net.onnx", signs: string[] = []): Promise<void> {
    ort.env.wasm.wasmPaths = "/ort/";
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;

    this.session = await ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    this.inputName = this.session.inputNames[0] ?? "sequence";
    this.outputName = this.session.outputNames[0] ?? "logits";
    this.signs = signs;
  }

  setSigns(signs: string[]): void {
    this.signs = signs;
  }

  get isLoaded(): boolean {
    return this.session !== null;
  }

  async predictSequence(
    frames: ReadonlyArray<Pick<ConversationFrameData, "pose" | "lh" | "rh" | "lp" | "rp">>
  ): Promise<WordPredictionResult> {
    if (!this.session) throw new Error("Word ONNX session not loaded.");
    const t0 = performance.now();
    const featData = extractWordSequenceFeatures(frames, SEQ_LEN);
    const tensor = new ort.Tensor("float32", featData, [1, SEQ_LEN, WORD_FEATURE_DIM]);
    const outputs = await this.session.run({ [this.inputName]: tensor });
    const rawLogits = outputs[this.outputName].data as Float32Array;
    const probs = softmax(rawLogits);

    const indexed: Array<{ sign: string; confidence: number }> = [];
    for (let i = 0; i < probs.length; i++) {
      indexed.push({ sign: this.signs[i] ?? `#${i}`, confidence: probs[i] });
    }
    indexed.sort((a, b) => b.confidence - a.confidence);
    const latencyMs = performance.now() - t0;

    return {
      sign: indexed[0].sign,
      confidence: indexed[0].confidence,
      top3: indexed.slice(0, 3),
      latencyMs,
    };
  }
}
