"""
SIGNOVA — Native Ilocano Neural TTS Engine (Offline Meta MMS-TTS + Phonetic Fallback)
-------------------------------------------------------------------------------------
Tier 1 (Primary, 100% Offline):
  Meta AI `facebook/mms-tts-ilo` (VITS neural TTS trained directly on native Ilocano speech),
  loaded from `models/mms_tts_ilo/` with clause-pause stitching, native Ilocano number words,
  and peak loudness normalization.

Tier 2 (Fallback / Optional Studio Voice):
  Microsoft Edge Neural `fil-PH-BlessicaNeural` / `fil-PH-AngeloNeural` enhanced with an
  Ilocano phonetic glottal-stop & prosody preprocessor (keeping display spelling unchanged).
"""

from __future__ import annotations

import io
import re
import threading
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np

try:
    import torch
    from transformers import AutoTokenizer, VitsModel
except ImportError:
    torch = None
    AutoTokenizer = None
    VitsModel = None


ILOCANO_DIGITS: dict[str, str] = {
    "0": "sero",
    "1": "maysa",
    "2": "dua",
    "3": "tallo",
    "4": "uppat",
    "5": "lima",
    "6": "innem",
    "7": "pito",
    "8": "walo",
    "9": "siam",
}

# Phonetic glottal-stop & syllable hints for Tagalog/Filipino cloud voice (`fil-PH-BlessicaNeural`)
# so it pauses naturally on Ilocano double vowels & prefixes (display text is never modified).
ILOCANO_FIL_PHONETIC_MAP: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsaan\b", re.I), "sa-an"),
    (re.compile(r"\bnaimbag\b", re.I), "na-imbag"),
    (re.compile(r"\bpangaasiyo\b", re.I), "panga-asiyo"),
    (re.compile(r"\bpangaasi\b", re.I), "panga-asi"),
    (re.compile(r"\bmaawatan\b", re.I), "ma-awatan"),
    (re.compile(r"\bmaawatak\b", re.I), "ma-awatak"),
    (re.compile(r"\bkaano\b", re.I), "ka-ano"),
    (re.compile(r"\bay-ayatenka\b", re.I), "ay, ayaten ka"),
    (re.compile(r"\bagyamanak\b", re.I), "ag-yamanak"),
    (re.compile(r"\bagyaman\b", re.I), "ag-yaman"),
    (re.compile(r"\bnasayaat\b", re.I), "nasaya-at"),
    (re.compile(r"\btulungannak\b", re.I), "tulungan-nak"),
    (re.compile(r"\bpagyamanan\b", re.I), "pag-yamanan"),
    (re.compile(r"\bdiak\b", re.I), "di-ak"),
    (re.compile(r"\bko\b", re.I), "ko"),
]


def preprocess_ilocano_for_fil_tts(text: str) -> str:
    """Applies subtle Ilocano phonetic hints & breathing pauses for Filipino neural TTS fallback."""
    out = text.strip()
    for pat, repl in ILOCANO_FIL_PHONETIC_MAP:
        out = pat.sub(repl, out)
    # Expand standalone digits to native Ilocano words
    out = re.sub(r"\b([0-9])\b", lambda m: ILOCANO_DIGITS[m.group(1)], out)
    # Ensure gentle clause breathing after common Ilocano sentence openers
    out = re.sub(
        r"^(na-imbag a bigat|na-imbag a malem|na-imbag a rabii|ag-yamanak|panga-asi|panga-asiyo)\s+(?=[a-z])",
        r"\1, ",
        out,
        flags=re.I,
    )
    return out


def _strip_accents(s: str) -> str:
    s = s.replace("ñ", "ny").replace("Ñ", "ny")
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _split_ilocano_clauses(text: str) -> list[tuple[str, float]]:
    """
    Splits Ilocano text into clean lowercase clauses allowed by `facebook/mms-tts-ilo`
    vocab (`[a-z0-9 ' -]`) along with natural post-clause pause durations in seconds.
    Avoids `<unk>` tokens from periods/commas/question marks!
    """
    norm = _strip_accents(text.strip()).lower()
    norm = re.sub(r"\b([0-9])\b", lambda m: ILOCANO_DIGITS[m.group(1)], norm)
    norm = norm.replace("—", ", ").replace("–", ", ").replace("/", " ")

    # Split while keeping punctuation delimiters to determine pause length
    parts = re.split(r"([.!?,;:])", norm)
    clauses: list[tuple[str, float]] = []
    i = 0
    while i < len(parts):
        raw_chunk = parts[i]
        punct = parts[i + 1] if (i + 1) < len(parts) else ""
        i += 2

        # Keep only characters present in MMS-TTS Ilocano vocabulary
        cleaned = re.sub(r"[^a-z0-9 '\-]", " ", raw_chunk)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" -'")
        if not cleaned:
            continue

        if punct in (".", "!", "?"):
            pause_s = 0.28
        elif punct in (",", ";", ":"):
            pause_s = 0.16
        else:
            pause_s = 0.0
        clauses.append((cleaned, pause_s))

    if clauses:
        # Trim trailing silence on the final clause
        last_txt, _ = clauses[-1]
        clauses[-1] = (last_txt, 0.0)
    return clauses


def _float_audio_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Peak-normalizes float waveform to -1 dB with smooth 10ms edge fades and encodes 16-bit WAV."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise ValueError("Empty waveform generated.")

    # Remove DC offset & normalize volume so speech is loud and crisp
    wav = wav - float(np.mean(wav))
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = wav * (0.90 / peak)

    # 10ms linear fade-in / fade-out prevents clicks at start/end
    fade_n = min(int(sample_rate * 0.010), wav.size // 4)
    if fade_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        wav[:fade_n] *= ramp
        wav[-fade_n:] *= ramp[::-1]

    pcm16 = np.clip(wav * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class NativeIlocanoTTS:
    """Offline native Ilocano VITS synthesizer backed by `models/mms_tts_ilo`."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.tokenizer = None
        self.model = None
        self.sample_rate: int = 16000
        self.load_error: str | None = None
        self.load_time_ms: int = 0
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> bool:
        if torch is None or VitsModel is None or AutoTokenizer is None:
            self.load_error = "PyTorch / transformers not installed."
            return False

        t0 = time.perf_counter()
        try:
            if (self.model_dir / "config.json").exists():
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
                self.model = VitsModel.from_pretrained(str(self.model_dir), local_files_only=True)
            else:
                print(f"[SIGNOVA] Downloading offline Native Ilocano TTS (facebook/mms-tts-ilo) into {self.model_dir}...")
                self.model_dir.mkdir(parents=True, exist_ok=True)
                self.tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-ilo")
                self.model = VitsModel.from_pretrained("facebook/mms-tts-ilo")
                self.tokenizer.save_pretrained(str(self.model_dir))
                self.model.save_pretrained(str(self.model_dir))
            self.model.eval()
            # Tune VITS variance scales for cleaner, calmer, more natural pronunciation
            self.model.noise_scale = 0.45
            self.model.noise_scale_duration = 0.55
            self.sample_rate = int(getattr(self.model.config, "sampling_rate", 16000))

            # Quick warmup pass so the first live user translation speaks promptly
            with torch.no_grad():
                warm_in = self.tokenizer("agyamanak", return_tensors="pt")
                _ = self.model(**warm_in).waveform

            self.load_error = None
            self.load_time_ms = int((time.perf_counter() - t0) * 1000)
            print(
                f"[SIGNOVA] Loaded Native Ilocano TTS (facebook/mms-tts-ilo, "
                f"{self.sample_rate}Hz, offline) in {self.load_time_ms} ms"
            )
            return True
        except Exception as exc:
            self.model = None
            self.tokenizer = None
            self.load_error = str(exc)
            print(f"[SIGNOVA] Native Ilocano MMS-TTS load warning: {exc}")
            return False

    def synthesize_wav(self, text: str, rate: float = 1.0) -> bytes:
        if not self.available:
            raise RuntimeError(self.load_error or "Native Ilocano TTS not loaded.")

        clauses = _split_ilocano_clauses(text)
        if not clauses:
            raise ValueError("No speakable Ilocano characters found in text.")

        # Slightly calmer default cadence (0.94x) sounds noticeably more natural in Ilocano
        eff_rate = float(np.clip(rate * 0.94, 0.70, 1.35))
        segments: list[np.ndarray] = []

        with self._lock:
            self.model.speaking_rate = eff_rate
            with torch.no_grad():
                for clause_text, pause_s in clauses:
                    inputs = self.tokenizer(clause_text, return_tensors="pt")
                    if inputs["input_ids"].shape[-1] == 0:
                        continue
                    wav = self.model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
                    # Trim excessive leading/trailing near-silence per clause
                    active = np.where(np.abs(wav) > 0.008)[0]
                    if active.size > 0:
                        pad = int(self.sample_rate * 0.04)
                        a0 = max(0, int(active[0]) - pad)
                        a1 = min(wav.size, int(active[-1]) + pad)
                        wav = wav[a0:a1]
                    segments.append(wav)
                    if pause_s > 0:
                        segments.append(np.zeros(int(self.sample_rate * pause_s), dtype=np.float32))

        if not segments:
            raise ValueError("Empty audio generated from clauses.")

        combined = np.concatenate(segments, axis=0)
        return _float_audio_to_wav_bytes(combined, self.sample_rate)
