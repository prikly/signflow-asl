import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(__dirname, "..");
const rootDir = path.resolve(frontendDir, "..");

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyFiltered(srcDir, dstDir, filterFn) {
  if (!fs.existsSync(srcDir)) {
    console.warn(`[copy-assets] Skip missing dir: ${srcDir}`);
    return 0;
  }
  ensureDir(dstDir);
  let count = 0;
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    if (!filterFn(entry.name)) continue;
    fs.copyFileSync(path.join(srcDir, entry.name), path.join(dstDir, entry.name));
    count += 1;
  }
  return count;
}

// 1. Copy onnxruntime-web WASM & MJS runtime files
const ortSrc = path.join(frontendDir, "node_modules", "onnxruntime-web", "dist");
const ortDst = path.join(frontendDir, "public", "ort");
const ortCount = copyFiltered(
  ortSrc,
  ortDst,
  (name) => name.endsWith(".wasm") || name.endsWith(".mjs")
);
console.log(`[copy-assets] Copied ${ortCount} onnxruntime-web assets -> public/ort/`);

// 2. Copy @mediapipe/tasks-vision WASM files
const mpSrc = path.join(frontendDir, "node_modules", "@mediapipe", "tasks-vision", "wasm");
const mpDst = path.join(frontendDir, "public", "mediapipe", "wasm");
const mpCount = copyFiltered(mpSrc, mpDst, () => true);
console.log(`[copy-assets] Copied ${mpCount} mediapipe wasm assets -> public/mediapipe/wasm/`);

// 3. Copy trained model artifacts & MediaPipe .task models
const modelsSrc = path.join(rootDir, "models");
const modelsDst = path.join(frontendDir, "public", "models");
ensureDir(modelsDst);
const modelFiles = [
  "asl_landmark_net.onnx",
  "model_metadata.json",
  "hand_landmarker.task",
  "asl_word_net.onnx",
  "word_model_metadata.json",
  "demo_word_sequences.json",
  "pose_landmarker_lite.task",
];
let modelCount = 0;
for (const file of modelFiles) {
  const src = path.join(modelsSrc, file);
  if (fs.existsSync(src)) {
    fs.copyFileSync(src, path.join(modelsDst, file));
    modelCount += 1;
  } else {
    console.warn(`[copy-assets] Model file not yet present: ${file}`);
  }
}
console.log(`[copy-assets] Copied ${modelCount}/${modelFiles.length} model files -> public/models/`);
