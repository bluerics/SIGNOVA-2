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

from backend.ilocano_tts import NativeIlocanoTTS, preprocess_ilocano_for_fil_tts
from backend.sentence_translator import SentenceTranslator

try:
    import edge_tts
except ImportError:
    edge_tts = None

MODEL_PATH = MODELS_DIR / "signova_unified.keras"
CONFORMER_MODEL_PATH = MODELS_DIR / "signova_conformer.keras"
MMS_ILO_DIR = MODELS_DIR / "mms_tts_ilo"
LABELS_PATH = MODELS_DIR / "signova_unified_labels.json"
REPORT_PATH = MODELS_DIR / "evaluation_report.txt"
CURVES_PATH = MODELS_DIR / "training_curves.png"
CUSTOM_CLIPS_PATH = MODELS_DIR / "custom_webcam_clips.npz"

NUM_FRAMES = 30
RAW_DIM = 126
RAW_POSE_DIM = 147
FEAT_DIM = 411
FEAT_DIM_POSE = 471
FEAT_DIM_V11 = 531
STATIC_ALPHANUM = set("0123456789abcdefghiklmnopqrstuvwxy")  # excludes dynamic j & z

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
    "ilo_native": "facebook/mms-tts-ilo",
    "ilo_female": "facebook/mms-tts-ilo",
    "ilo_blessica": "fil-PH-BlessicaNeural",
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


def pose_body_features(left: np.ndarray, right: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """
    Computes 60 upper-body pose & hand-to-face/chest anchor features from the 7 MediaPipe Pose
    landmarks [0=nose, 2=L_eye, 5=R_eye, 11=L_shoulder, 12=R_shoulder, 13=L_elbow, 14=R_elbow].
    Returns zeros cleanly if pose is absent (e.g. static A-Z/0-9 close-up photos).
    """
    T = len(left)
    pose_pts = pose.reshape(T, 7, 3)
    pose_present = np.any(pose_pts != 0, axis=(1, 2)).astype(np.float32)[:, None]  # (T, 1)

    l_sh = pose_pts[:, 3:4, :]
    r_sh = pose_pts[:, 4:5, :]
    has_sh = (np.any(l_sh != 0, axis=-1, keepdims=True) & np.any(r_sh != 0, axis=-1, keepdims=True)).astype(np.float32)
    mid_sh = np.where(has_sh > 0.5, 0.5 * (l_sh + r_sh), pose_pts[:, 0:1, :])
    raw_sw = np.linalg.norm(l_sh - r_sh, axis=-1, keepdims=True)
    sh_width = np.maximum(np.where(has_sh > 0.5, raw_sw, 0.28), 0.08).astype(np.float32)

    pose_rel = (((pose_pts - mid_sh) / sh_width) * pose_present[:, :, None]).reshape(T, 21)

    nose = pose_pts[:, 0, :]
    l_eye = pose_pts[:, 1, :]
    r_eye = pose_pts[:, 2, :]
    chest = mid_sh[:, 0, :]
    sw = sh_width[:, 0, :]  # (T, 1)

    hand_blocks = []
    for is_left, h in ((True, left), (False, right)):
        h_pts = h.reshape(T, 21, 3)
        h_pres = np.any(h_pts != 0, axis=(1, 2)).astype(np.float32)[:, None]
        both = h_pres * pose_present
        wrist = h_pts[:, 0, :]
        tip8 = h_pts[:, 8, :]
        elbow = pose_pts[:, 5 if is_left else 6, :]

        w_nose = (wrist - nose) / sw
        w_nose_d = np.linalg.norm(w_nose, axis=-1, keepdims=True)
        t_nose = (tip8 - nose) / sw
        t_nose_d = np.linalg.norm(t_nose, axis=-1, keepdims=True)
        w_chest = (wrist - chest) / sw
        w_chest_d = np.linalg.norm(w_chest, axis=-1, keepdims=True)
        w_leye = (wrist - l_eye) / sw
        w_reye = (wrist - r_eye) / sw
        w_elb_d = np.linalg.norm((wrist - elbow) / sw, axis=-1, keepdims=True)

        blk = np.concatenate(
            [w_nose, w_nose_d, t_nose, t_nose_d, w_chest, w_chest_d, w_leye, w_reye, w_elb_d],
            axis=1,
        )
        hand_blocks.append((blk * both).astype(np.float32))  # (T, 19)

    return np.concatenate([pose_present, pose_rel] + hand_blocks, axis=1).astype(np.float32)  # (T, 60)


def _unit_vec(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def v11_motion_orient_features(left: np.ndarray, right: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """
    Computes 60 v11 fine-grained motion, 3D palm orientation, finger curl, and facial/chest zone features
    (30 per hand) to separate visually close pairs like please/minemy, bad/thankyou, man/hello, can/yes.
    BIT-FOR-BIT IDENTICAL to Colab Cell 22 (#version 11)!
    """
    T = len(left)
    pose_pts = pose.reshape(T, 7, 3)
    pose_present = np.any(pose_pts != 0, axis=(1, 2)).astype(np.float32)[:, None]

    l_sh = pose_pts[:, 3:4, :]
    r_sh = pose_pts[:, 4:5, :]
    has_sh = (np.any(l_sh != 0, axis=-1, keepdims=True) & np.any(r_sh != 0, axis=-1, keepdims=True)).astype(np.float32)
    mid_sh = np.where(has_sh > 0.5, 0.5 * (l_sh + r_sh), pose_pts[:, 0:1, :])
    raw_sw = np.linalg.norm(l_sh - r_sh, axis=-1, keepdims=True)
    sh_width = np.maximum(np.where(has_sh > 0.5, raw_sw, 0.28), 0.08).astype(np.float32)

    nose = pose_pts[:, 0, :]
    eye_mid = 0.5 * (pose_pts[:, 1, :] + pose_pts[:, 2, :])
    chest = mid_sh[:, 0, :]
    sw = sh_width[:, 0, :]  # (T, 1)

    finger_triplets = [(2, 3, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
    hand_blocks = []

    for h in (left, right):
        pts = h.reshape(T, 21, 3)
        pres_1d = np.any(pts != 0, axis=(1, 2))
        pres = pres_1d.astype(np.float32)[:, None]
        both_pose = pres * pose_present

        wrist = pts[:, 0, :]
        tip8 = pts[:, 8, :]
        tip12 = pts[:, 12, :]
        palm_scale = np.linalg.norm(pts[:, 9, :] - wrist, axis=-1, keepdims=True) + 1e-6

        # 1. 3D Palm Orientation Basis (9 dims): wrist->indexMCP, wrist->pinkyMCP, palm normal
        v_idx = _unit_vec(pts[:, 5, :] - wrist) * pres
        v_pnk = _unit_vec(pts[:, 17, :] - wrist) * pres
        palm_norm = _unit_vec(np.cross(v_idx, v_pnk)) * pres

        # 2. Palm Orientation Velocity (3 dims): catches palm flips (bad vs thankyou, finish, where)
        palm_vel = np.zeros_like(palm_norm)
        both_t = pres_1d[1:] & pres_1d[:-1]
        palm_vel[1:][both_t] = palm_norm[1:][both_t] - palm_norm[:-1][both_t]

        # 3. 5 Finger Curl / Extension Cosines (5 dims): separates fists (can/yes) vs flat palms (please/minemy)
        curls = []
        for a, b, c in finger_triplets:
            u1 = _unit_vec(pts[:, a, :] - pts[:, b, :])
            u2 = _unit_vec(pts[:, c, :] - pts[:, b, :])
            cos_ang = np.sum(u1 * u2, axis=-1, keepdims=True)
            curls.append(cos_ang * pres)
        curl_5 = np.concatenate(curls, axis=1)

        # 4. Wrist & Index-Tip 2nd-Order Acceleration (6 dims): separates circular rub vs tap vs nod
        v_w = np.zeros_like(wrist)
        v_t8 = np.zeros_like(tip8)
        v_w[1:][both_t] = wrist[1:][both_t] - wrist[:-1][both_t]
        v_t8[1:][both_t] = tip8[1:][both_t] - tip8[:-1][both_t]
        a_w = np.zeros_like(wrist)
        a_t8 = np.zeros_like(tip8)
        tri_t = pres_1d[2:] & pres_1d[1:-1] & pres_1d[:-2]
        a_w[2:][tri_t] = v_w[2:][tri_t] - v_w[1:-1][tri_t]
        a_t8[2:][tri_t] = v_t8[2:][tri_t] - v_t8[1:-1][tri_t]

        # 5. Wrist Speed, Acceleration Magnitude, & Turn-Direction Cosine (3 dims)
        spd_w = np.linalg.norm(v_w, axis=-1, keepdims=True) * pres
        acc_w_mag = np.linalg.norm(a_w, axis=-1, keepdims=True) * pres
        turn_cos = np.zeros((T, 1), dtype=np.float32)
        if np.any(tri_t):
            v_cur = v_w[2:][tri_t]
            v_prv = v_w[1:-1][tri_t]
            denom = (np.linalg.norm(v_cur, axis=-1, keepdims=True) * np.linalg.norm(v_prv, axis=-1, keepdims=True)) + 1e-6
            turn_cos[2:][tri_t] = np.sum(v_cur * v_prv, axis=-1, keepdims=True) / denom

        # 6. Forehead / Chin / Chest-Approach Velocity / Vertical Hand Tilt (4 dims)
        forehead_y = ((wrist[:, 1:2] - eye_mid[:, 1:2]) / sw) * both_pose
        chin_y = ((wrist[:, 1:2] - (nose[:, 1:2] + 0.30 * sw)) / sw) * both_pose
        chest_dist = np.linalg.norm((wrist - chest) / sw, axis=-1, keepdims=True) * both_pose
        chest_dvel = np.zeros((T, 1), dtype=np.float32)
        both_pose_1d = both_pose[:, 0] > 0.5
        bp_t = both_pose_1d[1:] & both_pose_1d[:-1]
        chest_dvel[1:][bp_t] = chest_dist[1:][bp_t] - chest_dist[:-1][bp_t]
        hand_tilt_y = ((tip12[:, 1:2] - wrist[:, 1:2]) / palm_scale) * pres

        blk = np.concatenate(
            [
                v_idx, v_pnk, palm_norm, palm_vel, curl_5,
                a_w, a_t8, spd_w, acc_w_mag, turn_cos,
                forehead_y, chin_y, chest_dvel, hand_tilt_y,
            ],
            axis=1,
        ).astype(np.float32)  # (T, 30)
        hand_blocks.append(blk)

    return np.concatenate(hand_blocks, axis=1).astype(np.float32)  # (T, 60)


def enrich_features(seq: np.ndarray, include_pose: bool = False, include_v11: bool = False) -> np.ndarray:
    seq = resample_sequence(seq, NUM_FRAMES)
    left = interpolate_hand(seq[:, :63])
    right = interpolate_hand(seq[:, 63:126])
    raw = np.concatenate([left, right], axis=1)
    rel = np.concatenate([hand_to_relative(left), hand_to_relative(right)], axis=1)
    vel = np.concatenate([compute_velocity(left), compute_velocity(right)], axis=1)
    dist_l = hand_shape_distances(left)
    dist_r = hand_shape_distances(right)
    inter = inter_hand_features(left, right)
    base_411 = np.concatenate([raw, rel, vel, dist_l, dist_r, inter], axis=1).astype(np.float32)
    if not include_pose and not include_v11:
        return base_411
    if seq.shape[1] >= RAW_POSE_DIM:
        pose = interpolate_hand(seq[:, 126:RAW_POSE_DIM])
    else:
        pose = np.zeros((NUM_FRAMES, 21), dtype=np.float32)
    pose_60 = pose_body_features(left, right, pose)
    if not include_v11:
        return np.concatenate([base_411, pose_60], axis=1).astype(np.float32)
    v11_60 = v11_motion_orient_features(left, right, pose)
    return np.concatenate([base_411, pose_60, v11_60], axis=1).astype(np.float32)


def compute_mean_wrist_speed(arr: np.ndarray) -> float:
    """Measures mean frame-to-frame wrist movement to separate active dynamic signs from static holds."""
    speeds = []
    for start in (0, 63):
        w = arr[:, start:start + 3]
        valid = np.any(arr[:, start:start + 63] != 0, axis=1)
        both = valid[1:] & valid[:-1]
        if np.any(both):
            step_d = np.linalg.norm(w[1:][both] - w[:-1][both], axis=-1)
            speeds.extend(step_d.tolist())
    return float(np.mean(speeds)) if speeds else 0.0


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
        self.conformer_model: keras.Model | None = None
        self.conformer_predict_fn = None
        self.id_to_label: dict[int, str] = {}
        self.report_meta: dict[str, Any] = {}
        self.f1_by_label: dict[str, float] = {}
        self.load_error: str | None = None
        self.load_time_ms: int = 0
        self.device: str = "CPU"
        self.expected_feat_dim: int = FEAT_DIM
        self.use_pose_features: bool = False
        self.use_v11_features: bool = False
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
            in_dim = int(self.model.input_shape[-1])
            self.expected_feat_dim = in_dim
            self.use_pose_features = in_dim in (FEAT_DIM_POSE, FEAT_DIM_V11)
            self.use_v11_features = in_dim == FEAT_DIM_V11

            @tf.function(input_signature=[tf.TensorSpec(shape=[None, NUM_FRAMES, in_dim], dtype=tf.float32)])
            def _infer(x):
                return self.model(x, training=False)

            # Warmup compiled graph so live webcam requests respond fast
            _infer(tf.zeros((1, NUM_FRAMES, in_dim), dtype=tf.float32))
            self.predict_fn = _infer

            # Optional Model B (v11 Conformer) for 2-Model Ensemble inference
            self.conformer_model = None
            self.conformer_predict_fn = None
            if CONFORMER_MODEL_PATH.exists():
                try:
                    m_conf = keras.models.load_model(str(CONFORMER_MODEL_PATH), compile=False)
                    if int(m_conf.input_shape[-1]) == in_dim and int(m_conf.output_shape[-1]) == len(self.id_to_label):
                        self.conformer_model = m_conf

                        @tf.function(input_signature=[tf.TensorSpec(shape=[None, NUM_FRAMES, in_dim], dtype=tf.float32)])
                        def _infer_conf(x):
                            return self.conformer_model(x, training=False)

                        _infer_conf(tf.zeros((1, NUM_FRAMES, in_dim), dtype=tf.float32))
                        self.conformer_predict_fn = _infer_conf
                    else:
                        print(
                            f"[SIGNOVA] Skipping ensemble {CONFORMER_MODEL_PATH.name}: "
                            f"shape mismatch {m_conf.input_shape} / {m_conf.output_shape}"
                        )
                except Exception as exc_c:
                    print(f"[SIGNOVA] Optional Conformer ensemble not loaded: {exc_c}")

            self.load_error = None
            self.load_time_ms = int((time.perf_counter() - t0) * 1000)
            ens_tag = f" + Ensemble({self.conformer_model.name})" if self.conformer_model is not None else ""
            print(
                f"[SIGNOVA] Loaded {self.model.name}{ens_tag} ({len(self.id_to_label)} classes, "
                f"feat_dim={in_dim}, pose={self.use_pose_features}, v11={self.use_v11_features}) "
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
        if arr.ndim != 2 or arr.shape[1] not in (RAW_DIM, RAW_POSE_DIM) or arr.shape[0] < 4:
            raise ValueError(
                f"Expected frames shape (T>=4, {RAW_DIM} or {RAW_POSE_DIM}), got {arr.shape}"
            )

        # Replace any non-finite values safely
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.any(arr[:, :RAW_DIM] != 0):
            raise ValueError("All hand landmark frames are empty (zeros).")

        crops = [enrich_features(arr, include_pose=self.use_pose_features, include_v11=self.use_v11_features)]
        if dual_crop and len(arr) >= 18:
            trim = max(1, int(len(arr) * 0.10))
            if len(arr) - 2 * trim >= 8:
                crops.append(
                    enrich_features(
                        arr[trim:-trim], include_pose=self.use_pose_features, include_v11=self.use_v11_features
                    )
                )

        batch = tf.convert_to_tensor(np.stack(crops, axis=0), dtype=tf.float32)
        probs_batch = self.predict_fn(batch).numpy()
        if self.conformer_predict_fn is not None:
            probs_conf = self.conformer_predict_fn(batch).numpy()
            probs_batch = 0.50 * probs_batch + 0.50 * probs_conf
        probs = probs_batch.mean(axis=0).astype(np.float64)

        # Live motion-energy gate: when hand is actively moving fast (signing a dynamic word),
        # gently suppress static photo characters (0-9, a-i, k-y) so B/C/L/8 don't hijack words!
        wrist_speed = compute_mean_wrist_speed(arr)
        if wrist_speed > 0.022:
            for idx, lbl in self.id_to_label.items():
                if lbl in STATIC_ALPHANUM:
                    probs[idx] *= 0.45
            total_p = float(np.sum(probs))
            if total_p > 1e-8:
                probs /= total_p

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
native_ilocano_tts = NativeIlocanoTTS(MMS_ILO_DIR)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.load()
    native_ilocano_tts.load()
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
    frames: list[list[float]] = Field(..., description="Sequence of T x 126 (hands) or T x 147 (hands+pose) landmarks")
    top_k: int = Field(default=5, ge=1, le=10)
    dual_crop: bool = Field(default=True)


class RecordClipRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=40, description="Target ASL gloss label (e.g. eat, school, iloveyou)")
    frames: list[list[float]] = Field(..., description="Sequence of T x 147 (or 126) landmarks")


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
        "featDim": engine.expected_feat_dim,
        "poseEnabled": engine.use_pose_features,
        "v11FeaturesEnabled": engine.use_v11_features,
        "ensembleEnabled": engine.conformer_predict_fn is not None,
        "ensembleModelName": engine.conformer_model.name if engine.conformer_model is not None else None,
        "device": engine.device,
        "loadTimeMs": engine.load_time_ms,
        "valTop1Acc": engine.report_meta.get("top1_acc"),
        "valTop5Acc": engine.report_meta.get("top5_acc"),
        "valSamples": engine.report_meta.get("val_samples"),
        "ttsAvailable": native_ilocano_tts.available or (edge_tts is not None),
        "ttsEngine": "facebook/mms-tts-ilo (offline native Ilocano)" if native_ilocano_tts.available else "edge-tts (fil-PH)",
        "nativeIlocanoTts": native_ilocano_tts.available,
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
    cleaned = req.text.strip()
    requested_voice = (req.voice or "ilo_native").strip().lower()
    use_native_ilo = (
        requested_voice in ("ilo_native", "ilo_female", "ilo")
        and native_ilocano_tts.available
    )

    if use_native_ilo:
        cache_key = hashlib.sha256(f"mms-ilo|{req.rate:.2f}|{cleaned}".encode("utf-8")).hexdigest()
        cached = engine.tts_cache.get(cache_key)
        if cached is not None:
            engine.tts_cache.move_to_end(cache_key)
            return Response(
                content=cached,
                media_type="audio/wav",
                headers={"X-TTS-Cache": "HIT", "X-TTS-Engine": "mms-tts-ilo"},
            )
        try:
            wav_bytes = native_ilocano_tts.synthesize_wav(cleaned, rate=req.rate)
            engine.tts_cache[cache_key] = wav_bytes
            if len(engine.tts_cache) > 256:
                engine.tts_cache.popitem(last=False)
            return Response(
                content=wav_bytes,
                media_type="audio/wav",
                headers={"X-TTS-Cache": "MISS", "X-TTS-Engine": "mms-tts-ilo"},
            )
        except Exception as exc_mms:
            print(f"[SIGNOVA] MMS-TTS fallback to edge-tts: {exc_mms}")

    if edge_tts is None:
        raise HTTPException(status_code=503, detail="No TTS engine available on server.")

    fallback_map = {
        "ilo_native": "fil-PH-BlessicaNeural",
        "ilo_female": "fil-PH-BlessicaNeural",
        "ilo_blessica": "fil-PH-BlessicaNeural",
        "ilo_male": "fil-PH-AngeloNeural",
        "en_female": "en-US-AriaNeural",
        "en_male": "en-US-GuyNeural",
    }
    voice_name = fallback_map.get(requested_voice, "fil-PH-BlessicaNeural")
    is_ilo_voice = voice_name.startswith("fil-PH")
    spoken_text = preprocess_ilocano_for_fil_tts(cleaned) if is_ilo_voice else cleaned
    eff_rate = (req.rate * 0.92) if is_ilo_voice else req.rate
    rate_pct = int(round((eff_rate - 1.0) * 100))
    rate_str = f"{rate_pct:+d}%"

    cache_key = hashlib.sha256(f"{voice_name}|{rate_str}|{spoken_text}".encode("utf-8")).hexdigest()
    cached = engine.tts_cache.get(cache_key)
    if cached is not None:
        engine.tts_cache.move_to_end(cache_key)
        return Response(
            content=cached,
            media_type="audio/mpeg",
            headers={"X-TTS-Cache": "HIT", "X-TTS-Engine": voice_name},
        )

    try:
        comm = edge_tts.Communicate(spoken_text, voice=voice_name, rate=rate_str)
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

        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"X-TTS-Cache": "MISS", "X-TTS-Engine": voice_name},
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Neural TTS unavailable: {exc}") from exc


@app.get("/api/training-curves")
def get_training_curves():
    if not CURVES_PATH.exists():
        raise HTTPException(status_code=404, detail="training_curves.png not found")
    return FileResponse(str(CURVES_PATH), media_type="image/png")


# ==============================================================================
# OPTION 2: CUSTOM WEBCAM CLIP RECORDER (FOR LOW-DATA EVERYDAY SIGNS)
# ==============================================================================
def _load_custom_clips() -> tuple[np.ndarray, list[str]]:
    if not CUSTOM_CLIPS_PATH.exists():
        return np.zeros((0, NUM_FRAMES, RAW_POSE_DIM), dtype=np.float16), []
    with np.load(str(CUSTOM_CLIPS_PATH), allow_pickle=True) as z:
        X = np.array(z["X"], dtype=np.float16, copy=True)
        y = [str(v).strip().lower() for v in z["y"]]
    if X.ndim == 3 and X.shape[2] == RAW_DIM:
        pad = np.zeros((X.shape[0], X.shape[1], RAW_POSE_DIM - RAW_DIM), dtype=np.float16)
        X = np.concatenate([X, pad], axis=2)
    return X, y


def _save_custom_clips(X: np.ndarray, y: list[str]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(CUSTOM_CLIPS_PATH), X=X.astype(np.float16), y=np.array(y))


@app.get("/api/custom-clips")
def get_custom_clips() -> dict[str, Any]:
    _, y = _load_custom_clips()
    counts: dict[str, int] = {}
    for lbl in y:
        counts[lbl] = counts.get(lbl, 0) + 1
    return {
        "totalClips": len(y),
        "file": str(CUSTOM_CLIPS_PATH.name),
        "exists": CUSTOM_CLIPS_PATH.exists(),
        "countsByLabel": dict(sorted(counts.items())),
    }


@app.post("/api/record-clip")
def post_record_clip(req: RecordClipRequest) -> dict[str, Any]:
    clean_lbl = req.label.strip().lower().replace(" ", "")
    arr = np.asarray(req.frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] not in (RAW_DIM, RAW_POSE_DIM) or arr.shape[0] < 6:
        raise HTTPException(
            status_code=400,
            detail=f"Expected >= 6 frames of width {RAW_DIM} or {RAW_POSE_DIM}, got {arr.shape}",
        )
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.any(arr[:, :RAW_DIM] != 0):
        raise HTTPException(status_code=400, detail="No hand landmarks detected in recorded clip.")
    if arr.shape[1] == RAW_DIM:
        arr = np.concatenate([arr, np.zeros((arr.shape[0], RAW_POSE_DIM - RAW_DIM), dtype=np.float32)], axis=1)
    seq30 = resample_sequence(arr, NUM_FRAMES).astype(np.float16)

    X_prev, y_prev = _load_custom_clips()
    X_new = np.concatenate([X_prev, seq30[None, :, :]], axis=0) if len(X_prev) > 0 else seq30[None, :, :]
    y_new = y_prev + [clean_lbl]
    _save_custom_clips(X_new, y_new)
    lbl_count = sum(1 for v in y_new if v == clean_lbl)
    return {
        "saved": True,
        "label": clean_lbl,
        "labelClips": lbl_count,
        "totalClips": len(y_new),
        "file": str(CUSTOM_CLIPS_PATH.name),
    }


@app.delete("/api/custom-clips/{label}")
def delete_custom_clips_for_label(label: str) -> dict[str, Any]:
    clean_lbl = label.strip().lower().replace(" ", "")
    X_prev, y_prev = _load_custom_clips()
    keep = [i for i, v in enumerate(y_prev) if v != clean_lbl]
    removed = len(y_prev) - len(keep)
    X_new = X_prev[keep] if keep else np.zeros((0, NUM_FRAMES, RAW_POSE_DIM), dtype=np.float16)
    y_new = [y_prev[i] for i in keep]
    _save_custom_clips(X_new, y_new)
    return {"removed": removed, "label": clean_lbl, "totalClips": len(y_new)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.signova_server:app", host="127.0.0.1", port=8010, reload=False)
