# SIGNOVA — ASL to English & Ilocano Speech Translator

Real-time **American Sign Language (ASL) → Grammatical English & Ilocano Text + Automatic Ilocano Speech** application powered by a trained **311-class `SIGNOVA_Unified_311`** Keras neural model (`WLASL 100 + GISLR 250`), MediaPipe 21-point hand tracking, FastAPI, and Vue 3.

---

## Quick Start

Double-click **`start_signova.bat`**, or run in two terminals:

```powershell
npm run server   # Starts Keras 311-class AI + Grammatical Ilocano + Neural TTS backend (port 8010)
npm run dev      # Starts Vue 3 GUI at http://localhost:5173/
```

Open **http://localhost:5173/** in Chrome or Edge and allow camera access.

---

## Project Structure

```text
Signova/
├── backend/
│   ├── signova_server.py          # FastAPI Keras inference (311 signs) + Edge Neural Ilocano TTS
│   └── sentence_translator.py     # ASL gloss array -> Grammatical English -> Grammatical Ilocano
├── models/
│   ├── signova_unified.keras      # Trained 311-class SIGNOVA_Unified_311 model (55.8% Top-1 / 84.0% Top-5)
│   ├── signova_unified_labels.json
│   ├── evaluation_report.txt
│   └── training_curves.png
├── public/
│   ├── datasets/
│   │   ├── ilocano_verified_corpus.json   # 553 verified Ilocano entries (311/311 signs covered)
│   │   └── kaikki_ilocano_lexicon.json    # 2,088 offline En->Ilo fallback entries
│   └── mediapipe/                         # Local MediaPipe HandLandmarker model + WASM runtime
├── src/
│   ├── App.vue                            # Clean 2-column layout (Webcam + Translation + History)
│   ├── components/
│   │   ├── CameraSensor.vue               # Live webcam + Hand Tracker HUD + continuous sign capture
│   │   ├── TranslationPanel.vue           # Ongoing sign array + English & Ilocano text + Auto TTS
│   │   ├── HistoryView.vue                # Full-sentence history with 1-click Ilocano speech replay
│   │   └── TopBar.vue                     # Minimal header (AI status, Auto-TTS, Mute, Theme)
│   ├── services/
│   │   ├── handTrackerService.js          # Browser MediaPipe HandLandmarker
│   │   ├── neuralModelService.js          # FastAPI client (/api/predict, /api/translate-sentence, /api/tts)
│   │   ├── speechService.js               # Neural Filipino/Ilocano TTS + offline Web Speech fallback
│   │   ├── ilocanoTranslator.js           # Offline Ilocano lexicon fallback
│   │   └── aslClassifier.js               # Offline handshape fallback when backend is stopped
│   └── stores/signovaStore.js             # Continuous signing array & sentence pipeline state
└── start_signova.bat                      # One-click Windows launcher
```
