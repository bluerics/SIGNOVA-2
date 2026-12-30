/**
 * SIGNOVA — Live Keras Conformer-BiGRU Backend Adapter
 *
 * Talks to the local FastAPI inference server (`backend/signova_server.py`, proxied at `/api`)
 * running the user's trained 250-class `signova_unified.keras` model + neural Ilocano TTS.
 * Gracefully degrades to offline browser MediaPipe fallback when the backend is stopped.
 */

const API_BASE = import.meta.env.VITE_SIGNOVA_API || '/api'

class NeuralModelService {
  constructor() {
    this.status = 'checking' // 'checking' | 'connected' | 'offline' | 'error'
    this.health = null
    this.labels = []
    this.error = null
    this.inFlight = false
  }

  async checkHealth() {
    this.status = 'checking'
    try {
      const controller = new AbortController()
      const timer = setTimeout(() => controller.abort(), 3500)
      const res = await fetch(`${API_BASE}/health`, { signal: controller.signal })
      clearTimeout(timer)

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`)
      }
      const data = await res.json()
      this.health = data
      if (data.status === 'ready') {
        this.status = 'connected'
        this.error = null
        await this.loadLabels()
      } else {
        this.status = 'error'
        this.error = data.error || 'Model not ready on backend'
      }
      return data
    } catch (err) {
      this.status = 'offline'
      this.health = null
      this.error = err?.message || 'Backend not running'
      return null
    }
  }

  async loadLabels() {
    try {
      const res = await fetch(`${API_BASE}/labels`)
      if (!res.ok) return []
      const data = await res.json()
      this.labels = Array.isArray(data.labels) ? data.labels : []
      return this.labels
    } catch {
      return []
    }
  }

  /**
   * Sends a T x 126 raw hand landmark sequence [left 63, right 63] to the trained
   * Conformer-BiGRU model and returns top-K predictions + latencyMs.
   */
  async predictSequence(frames126, { topK = 5, dualCrop = true, waitForInFlight = false } = {}) {
    if (this.status !== 'connected') return null
    if (!Array.isArray(frames126) || frames126.length < 4) return null

    if (this.inFlight) {
      if (!waitForInFlight) return null
      const waitStart = performance.now()
      while (this.inFlight && performance.now() - waitStart < 2500) {
        await new Promise((r) => setTimeout(r, 40))
      }
      if (this.inFlight) return null
    }

    this.inFlight = true
    try {
      const controller = new AbortController()
      const timer = setTimeout(() => controller.abort(), 4000)
      const res = await fetch(`${API_BASE}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          frames: frames126,
          top_k: topK,
          dual_crop: dualCrop,
        }),
        signal: controller.signal,
      })
      clearTimeout(timer)
      if (!res.ok) return null
      return await res.json()
    } catch {
      return null
    } finally {
      this.inFlight = false
    }
  }

  /**
   * Translates a complete ASL gloss sequence into a grammatical English sentence
   * AND a grammatical Ilocano sentence (not word-by-word!).
   */
  async translateSentence(glosses) {
    if (!Array.isArray(glosses) || glosses.length === 0) return null
    try {
      const controller = new AbortController()
      const timer = setTimeout(() => controller.abort(), 5000)
      const res = await fetch(`${API_BASE}/translate-sentence`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ glosses }),
        signal: controller.signal,
      })
      clearTimeout(timer)
      if (!res.ok) return null
      return await res.json()
    } catch {
      return null
    }
  }

  /**
   * Synthesizes natural Filipino/Ilocano (or English) neural MP3 audio from the backend.
   * Returns an object URL (caller must revoke or let speechService manage it), or null on fallback.
   */
  async synthesizeSpeech(text, { voice = 'ilo_female', rate = 1.0 } = {}) {
    if (this.status !== 'connected' || !this.health?.ttsAvailable) return null
    try {
      const controller = new AbortController()
      const timer = setTimeout(() => controller.abort(), 12000)
      const res = await fetch(`${API_BASE}/tts`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, voice, rate }),
        signal: controller.signal,
      })
      clearTimeout(timer)
      if (!res.ok) return null
      const blob = await res.blob()
      if (!blob || blob.size === 0) return null
      return URL.createObjectURL(blob)
    } catch {
      return null
    }
  }
}

export const neuralModelService = new NeuralModelService()
