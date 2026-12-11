"""
SIGNOVA — Phase 2 Local FastAPI Inference & Neural Ilocano TTS Server
---------------------------------------------------------------------
Connects the trained SIGNOVA Conformer-BiGRU model (`models/signova_unified.keras`)
and 250-class vocabulary (`models/signova_unified_labels.json`) directly to the
SIGNOVA Vue 3 touchscreen GUI (`http://localhost:5173`).

Endpoints:
  GET  /api/health           -> Model status, metadata, validation metrics, TTS engine
  GET  /api/labels           -> All 250 trained ASL signs + clean English + val F1 score
  POST /api/predict          -> Live 30x126 landmark sequence -> 411-dim enrichment -> Top-K signs
  POST /api/tts              -> Natural neural Ilocano/Filipino (or English) MP3 speech via edge-tts
  GET  /api/training-curves  -> Training curves PNG from Colab Cell 22
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Ensure Keras has a writable home inside the repo if default ~/.keras is restricted
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
if "KERAS_HOME" not in os.environ:
    default_keras_cfg = Path.home() / ".keras" / "keras.json"
    try:
        if default_keras_cfg.exists():
            default_keras_cfg.read_text(encoding="utf-8")
    except OSError:
        fallback_keras = ROOT_DIR / ".keras_cache"
        fallback_keras.mkdir(exist_ok=True)
        os.environ["KERAS_HOME"] = str(fallback_keras)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from tensorflow import keras

from backend.sentence_translator import SentenceTranslator

try:
    import edge_tts
except ImportError:
    edge_tts = None

MODEL_PATH = MODELS_DIR / "signova_unified.keras"
LABELS_PATH = MODELS_DIR / "signova_unified_labels.json"
REPORT_PATH = MODELS_DIR / "evaluation_report.txt"
CURVES_PATH = MODELS_DIR / "training_curves.png"

NUM_FRAMES = 30
RAW_DIM = 126
FEAT_DIM = 411

# Human-readable English display names for compact GISLR gloss labels
GLOSS_DISPLAY_MAP: dict[str, str] = {
    "callonphone": "call on phone",
    "excuse": "excuse me",
    "frenchfries": "french fries",
    "glasswindow": "glass window",
    "haveto": "have to",
    "hesheit": "he / she / it",
    "icecream": "ice cream",
    "iloveyou": "I love you",
    "minemy": "mine / my",
    "thankyou": "thank you",
    "weus": "we / us",
    "tv": "TV",
    "shhh": "shhh",
    "owie": "hurt",
    "yucky": "yucky",
}

TTS_VOICES: dict[str, str] = {
    "ilo_female": "fil-PH-BlessicaNeural",
    "ilo_male": "fil-PH-AngeloNeural",
    "en_female": "en-US-AriaNeural",
    "en_male": "en-US-GuyNeural",
}


def label_to_english(label: str) -> str:
    clean = (label or "").strip().lower()
    if clean in GLOSS_DISPLAY_MAP:
        disp = GLOSS_DISPLAY_MAP[clean]
        if disp == "TV":
            return "TV"
        if " / " in disp:
            return " / ".join(part.capitalize() for part in disp.split(" / "))
        return disp[0].upper() + disp[1:]
    words = clean.replace("_", " ").strip()
    return words.capitalize() if words else ""


def label_to_lookup_key(label: str) -> str:
    clean = (label or "").strip().lower()
    return GLOSS_DISPLAY_MAP.get(clean, clean)


# ==============================================================================
# EXACT 411-DIM FEATURE ENRICHMENT (BIT-FOR-BIT MATCH WITH COLAB CELL 22)
# ==============================================================================
def resample_sequence(seq: np.ndarray, target_len: int = NUM_FRAMES) -> np.ndarray:
    if len(seq) == target_len:
        return seq
    indices = np.linspace(0, len(seq) - 1, target_len, dtype=int)
    return seq[indices]


def interpolate_hand(h: np.ndarray) -> np.ndarray:
    h = h.copy()
    valid = np.any(h != 0, axis=1)
    idx = np.where(valid)[0]
    if len(idx) >= 2 and len(idx) < (idx[-1] - idx[0] + 1):
        t_range = np.arange(idx[0], idx[-1] + 1)
        for c in range(h.shape[1]):
            h[idx[0]:idx[-1] + 1, c] = np.interp(t_range, idx, h[idx, c])
    return h


def hand_to_relative(h: np.ndarray) -> np.ndarray:
    pts = h.reshape(-1, 21, 3)
    present = np.any(pts != 0, axis=(1, 2), keepdims=True).astype(np.float32)
    wrist = pts[:, 0:1, :]
    rel = pts - wrist
    scale = np.linalg.norm(pts[:, 9:10, :] - wrist, axis=-1, keepdims=True) + 1e-6
    return ((rel / scale) * present).reshape(-1, 63)


def compute_velocity(h: np.ndarray) -> np.ndarray:
    vel = np.zeros_like(h)
    present = np.any(h != 0, axis=1)
    both_valid = present[1:] & present[:-1]
    vel[1:][both_valid] = h[1:][both_valid] - h[:-1][both_valid]
    return vel


def hand_shape_distances(h: np.ndarray) -> np.ndarray:
    pts = h.reshape(-1, 21, 3)
    present = np.any(pts != 0, axis=(1, 2)).astype(np.float32)[:, None]
    wrist = pts[:, 0, :]
    scale = np.linalg.norm(pts[:, 9, :] - wrist, axis=-1, keepdims=True) + 1e-6
    tips = [4, 8, 12, 16, 20]
    d_wrist = [np.linalg.norm(pts[:, t, :] - wrist, axis=-1, keepdims=True) for t in tips]
    d_thumb = [np.linalg.norm(pts[:, t, :] - pts[:, 4, :], axis=-1, keepdims=True) for t in tips[1:]]
    d_adj = [
        np.linalg.norm(pts[:, a, :] - pts[:, b, :], axis=-1, keepdims=True)
        for a, b in [(4, 8), (8, 12), (12, 16), (16, 20)]
    ]
    feats = np.concatenate(d_wrist + d_thumb + d_adj, axis=1) / scale
    return (feats * present).astype(np.float32)


def inter_hand_features(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lp = np.any(left != 0, axis=1, keepdims=True).astype(np.float32)
    rp = np.any(right != 0, axis=1, keepdims=True).astype(np.float32)
    both = lp * rp
    lw, rw = left[:, :3], right[:, :3]
    diff = (rw - lw) * both
    dist = np.linalg.norm(rw - lw, axis=-1, keepdims=True) * both
    return np.concatenate([lp, rp, both, diff, dist], axis=1).astype(np.float32)


def enrich_features(seq: np.ndarray) -> np.ndarray:
    seq = resample_sequence(seq, NUM_FRAMES)
    left = interpolate_hand(seq[:, :63])
    right = interpolate_hand(seq[:, 63:])
    raw = np.concatenate([left, right], axis=1)
    rel = np.concatenate([hand_to_relative(left), hand_to_relative(right)], axis=1)
    vel = np.concatenate([compute_velocity(left), compute_velocity(right)], axis=1)
    dist_l = hand_shape_distances(left)
    dist_r = hand_shape_distances(right)
    inter = inter_hand_features(left, right)
    return np.concatenate([raw, rel, vel, dist_l, dist_r, inter], axis=1).astype(np.float32)


# ==============================================================================
# REPORT PARSER & ENGINE STATE
# ==============================================================================
def parse_evaluation_report(path: Path) -> tuple[dict[str, Any], dict[str, float]]:
    meta: dict[str, Any] = {"top1_acc": None, "top5_acc": None, "val_samples": None}
    f1_by_label: dict[str, float] = {}
    if not path.exists():
        return meta, f1_by_label

    text = path.read_text(encoding="utf-8", errors="ignore")
    m1 = re.search(r"Top-1 Acc:\s*([\d.]+)%", text)
    m5 = re.search(r"Top-5 Acc:\s*([\d.]+)%", text)
    ms = re.search(r"Val samples:\s*(\d+)", text)
    if m1:
        meta["top1_acc"] = round(float(m1.group(1)) / 100.0, 4)
    if m5:
        meta["top5_acc"] = round(float(m5.group(1)) / 100.0, 4)
    if ms:
        meta["val_samples"] = int(ms.group(1))

    row_re = re.compile(r"^\s*([a-z0-9_]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$")
    for line in text.splitlines():
        m = row_re.match(line)
        if m and m.group(1) not in ("accuracy",):
            f1_by_label[m.group(1)] = float(m.group(4))
    return meta, f1_by_label


class SignovaEngine:
    def __init__(self) -> None:
        self.model: keras.Model | None = None
        self.predict_fn = None
        self.id_to_label: dict[int, str] = {}
        self.report_meta: dict[str, Any] = {}
        self.f1_by_label: dict[str, float] = {}
        self.load_error: str | None = None
        self.load_time_ms: int = 0
        self.device: str = "CPU"
        self.tts_cache: OrderedDict[str, bytes] = OrderedDict()

    def load(self) -> None:
        t0 = time.perf_counter()
        try:
            gpus = tf.config.list_physical_devices("GPU")
            self.device = f"GPU ({len(gpus)})" if gpus else "CPU"
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except Exception:
                    pass

            if not LABELS_PATH.exists():
                raise FileNotFoundError(f"Missing labels file: {LABELS_PATH}")
            raw_labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
            self.id_to_label = {int(k): str(v) for k, v in raw_labels.items()}

            self.report_meta, self.f1_by_label = parse_evaluation_report(REPORT_PATH)

            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")

            self.model = keras.models.load_model(str(MODEL_PATH), compile=False)

            @tf.function(input_signature=[tf.TensorSpec(shape=[None, NUM_FRAMES, FEAT_DIM], dtype=tf.float32)])
            def _infer(x):
                return self.model(x, training=False)

            # Warmup compiled graph so live webcam requests respond fast
            _infer(tf.zeros((1, NUM_FRAMES, FEAT_DIM), dtype=tf.float32))
            self.predict_fn = _infer
            self.load_error = None
            self.load_time_ms = int((time.perf_counter() - t0) * 1000)
            print(
                f"[SIGNOVA] Loaded {self.model.name} ({len(self.id_to_label)} classes) "
                f"on {self.device} in {self.load_time_ms} ms"
            )
        except Exception as exc:
            self.load_error = str(exc)
            print(f"[SIGNOVA] Model load error: {exc}")

    def predict(self, frames: list[list[float]], top_k: int = 5, dual_crop: bool = True) -> dict[str, Any]:
        if self.predict_fn is None or not self.id_to_label:
            raise RuntimeError(self.load_error or "Model is not loaded yet.")

        t0 = time.perf_counter()
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != RAW_DIM or arr.shape[0] < 4:
            raise ValueError(f"Expected frames shape (T>=4, {RAW_DIM}), got {arr.shape}")

        # Replace any non-finite values safely
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.any(arr != 0):
            raise ValueError("All landmark frames are empty (zeros).")

        crops = [enrich_features(arr)]
        if dual_crop and len(arr) >= 18:
            trim = max(1, int(len(arr) * 0.10))
            if len(arr) - 2 * trim >= 8:
                crops.append(enrich_features(arr[trim:-trim]))

        batch = tf.convert_to_tensor(np.stack(crops, axis=0), dtype=tf.float32)
        probs_batch = self.predict_fn(batch).numpy()
        probs = probs_batch.mean(axis=0)

        k = max(1, min(top_k, len(self.id_to_label)))
        top_indices = np.argsort(probs)[::-1][:k]

        top_items = []
        for idx in top_indices:
            lbl = self.id_to_label[int(idx)]
            top_items.append(
                {
                    "id": int(idx),
                    "label": lbl,
                    "gloss": label_to_lookup_key(lbl).upper(),
                    "english": label_to_english(lbl),
                    "lookupKey": label_to_lookup_key(lbl),
                    "confidence": round(float(probs[int(idx)]), 4),
                    "valF1": self.f1_by_label.get(lbl),
                }
            )

        best = top_items[0]
        latency_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return {
            "label": best["label"],
            "gloss": best["gloss"],
            "english": best["english"],
            "lookupKey": best["lookupKey"],
            "confidence": best["confidence"],
            "latencyMs": latency_ms,
            "topK": top_items,
            "framesUsed": int(arr.shape[0]),
            "cropsUsed": len(crops),
        }


engine = SignovaEngine()
sentence_translator = SentenceTranslator()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    yield


app = FastAPI(title="SIGNOVA Inference & Ilocano TTS API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    frames: list[list[float]] = Field(..., description="Sequence of T x 126 hand landmarks [left 63, right 63]")
    top_k: int = Field(default=5, ge=1, le=10)
    dual_crop: bool = Field(default=True)


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    voice: str = Field(default="ilo_female", description="ilo_female | ilo_male | en_female | en_male")
    rate: float = Field(default=1.0, ge=0.5, le=1.6)


class SentenceTranslateRequest(BaseModel):
    glosses: list[str] = Field(..., min_length=1, max_length=40, description="Sequence of recognized ASL glosses")


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    ready = engine.predict_fn is not None and engine.load_error is None
    return {
        "status": "ready" if ready else "error",
        "error": engine.load_error,
        "modelName": engine.model.name if engine.model is not None else None,
        "modelFile": MODEL_PATH.name,
        "numClasses": len(engine.id_to_label),
        "numFrames": NUM_FRAMES,
        "featDim": FEAT_DIM,
        "device": engine.device,
        "loadTimeMs": engine.load_time_ms,
        "valTop1Acc": engine.report_meta.get("top1_acc"),
        "valTop5Acc": engine.report_meta.get("top5_acc"),
        "valSamples": engine.report_meta.get("val_samples"),
        "ttsAvailable": edge_tts is not None,
        "ttsVoices": TTS_VOICES,
    }


@app.get("/api/labels")
def get_labels() -> dict[str, Any]:
    if not engine.id_to_label:
        raise HTTPException(status_code=503, detail=engine.load_error or "Labels not loaded.")
    items = []
    for idx, lbl in sorted(engine.id_to_label.items()):
        items.append(
            {
                "id": idx,
                "label": lbl,
                "gloss": label_to_lookup_key(lbl).upper(),
                "english": label_to_english(lbl),
                "lookupKey": label_to_lookup_key(lbl),
                "valF1": engine.f1_by_label.get(lbl),
            }
        )
    return {
        "count": len(items),
        "modelName": engine.model.name if engine.model is not None else "SIGNOVA_Conformer_BiGRU",
        "valTop1Acc": engine.report_meta.get("top1_acc"),
        "valTop5Acc": engine.report_meta.get("top5_acc"),
        "labels": items,
    }


@app.post("/api/predict")
def post_predict(req: PredictRequest) -> dict[str, Any]:
    try:
        return engine.predict(req.frames, top_k=req.top_k, dual_crop=req.dual_crop)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/translate-sentence")
def post_translate_sentence(req: SentenceTranslateRequest) -> dict[str, Any]:
    return sentence_translator.translate_glosses(req.glosses)


@app.post("/api/tts")
async def post_tts(req: TtsRequest):
    if edge_tts is None:
        raise HTTPException(status_code=503, detail="edge-tts is not installed on the server.")

    cleaned = req.text.strip()
    voice_name = TTS_VOICES.get(req.voice, TTS_VOICES["ilo_female"])
    rate_pct = int(round((req.rate - 1.0) * 100))
    rate_str = f"{rate_pct:+d}%"

    cache_key = hashlib.sha256(f"{voice_name}|{rate_str}|{cleaned}".encode("utf-8")).hexdigest()
    cached = engine.tts_cache.get(cache_key)
    if cached is not None:
        engine.tts_cache.move_to_end(cache_key)
        return Response(content=cached, media_type="audio/mpeg", headers={"X-TTS-Cache": "HIT"})

    try:
        comm = edge_tts.Communicate(cleaned, voice=voice_name, rate=rate_str)
        chunks: list[bytes] = []
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        audio_bytes = b"".join(chunks)
        if not audio_bytes:
            raise RuntimeError("Empty audio returned by edge-tts.")

        engine.tts_cache[cache_key] = audio_bytes
        if len(engine.tts_cache) > 256:
            engine.tts_cache.popitem(last=False)

        return Response(content=audio_bytes, media_type="audio/mpeg", headers={"X-TTS-Cache": "MISS"})
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neural TTS unavailable: {exc}") from exc


@app.get("/api/training-curves")
def get_training_curves():
    if not CURVES_PATH.exists():
        raise HTTPException(status_code=404, detail="training_curves.png not found")
    return FileResponse(str(CURVES_PATH), media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.signova_server:app", host="127.0.0.1", port=8010, reload=False)
