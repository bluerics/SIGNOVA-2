/**
 * SIGNOVA — Hybrid Neural + Offline Speech Output Service
 *
 * Priority:
 *   1. Local FastAPI Neural TTS (`/api/tts` via Microsoft Edge Neural Filipino voices
 *      `fil-PH-BlessicaNeural` / `fil-PH-AngeloNeural` for natural Ilocano syllable pronunciation,
 *      or `en-US-AriaNeural` when speaking English).
 *   2. Automatic instant fallback to browser Web Speech API (`SpeechSynthesis`) when
 *      offline or when the Python backend is stopped.
 */

import { neuralModelService } from './neuralModelService'

class SpeechService {
  constructor() {
    this.isSupported = typeof window !== 'undefined' && 'speechSynthesis' in window
    this.voices = []
    this.fallbackTimer = null
    this.activeAudio = null
    this.activeAudioUrl = null
    this.activeRequestId = 0

    if (this.isSupported) {
      this.loadVoices()
      window.speechSynthesis.onvoiceschanged = () => {
        this.loadVoices()
      }
    }
  }

  loadVoices() {
    if (!this.isSupported) return []
    const raw = window.speechSynthesis.getVoices() || []
    // Prioritize Ilocano/Filipino/Tagalog/Indonesian/Spanish/English voices
    this.voices = [...raw].sort((a, b) => {
      const score = (v) => {
        const lang = (v.lang || '').toLowerCase()
        if (lang.includes('ilo')) return 0
        if (lang.includes('fil') || lang.includes('tl')) return 1
        if (lang.includes('id') || lang.includes('ms')) return 2
        if (lang.includes('es')) return 3
        if (lang.includes('en-ph')) return 4
        if (lang.includes('en')) return 5
        return 6
      }
      return score(a) - score(b)
    })
    return this.voices
  }

  getVoices() {
    if (this.voices.length === 0) {
      this.loadVoices()
    }
    return this.voices
  }

  stop() {
    this.activeRequestId += 1
    if (this.fallbackTimer) {
      clearTimeout(this.fallbackTimer)
      this.fallbackTimer = null
    }
    if (this.activeAudio) {
      try {
        this.activeAudio.pause()
        this.activeAudio.currentTime = 0
      } catch {
        // ignore
      }
      this.activeAudio = null
    }
    if (this.activeAudioUrl) {
      try {
        URL.revokeObjectURL(this.activeAudioUrl)
      } catch {
        // ignore
      }
      this.activeAudioUrl = null
    }
    if (this.isSupported) {
      window.speechSynthesis.cancel()
    }
  }

  /**
   * Speaks Ilocano (or English) text. Uses backend neural TTS when enabled and reachable,
   * seamlessly falling back to browser SpeechSynthesis offline.
   */
  async speak(text, options = {}) {
    const {
      rate = 0.96,
      pitch = 1.0,
      volume = 1.0,
      voiceURI = '',
      muted = false,
      lang = 'ilo', // 'ilo' | 'en'
      useNeuralTts = true,
      neuralVoice = 'ilo_female',
      onStart = () => {},
      onEnd = () => {},
      onError = () => {},
    } = options

    const cleaned = (text || '').trim()
    if (!cleaned) {
      onEnd()
      return
    }

    this.stop()
    const reqId = this.activeRequestId

    if (muted) {
      onStart()
      const durationMs = Math.max(900, Math.min(3500, cleaned.length * 75))
      this.fallbackTimer = setTimeout(() => {
        this.fallbackTimer = null
        onEnd()
      }, durationMs)
      return
    }

    // Tier 1: Backend Neural TTS (fil-PH-BlessicaNeural / AngeloNeural or en-US-AriaNeural)
    if (useNeuralTts && neuralModelService.status === 'connected' && neuralModelService.health?.ttsAvailable) {
      const voiceKey = lang === 'en' ? 'en_female' : neuralVoice || 'ilo_female'
      const audioUrl = await neuralModelService.synthesizeSpeech(cleaned, {
        voice: voiceKey,
        rate,
      })

      if (reqId !== this.activeRequestId) {
        if (audioUrl) URL.revokeObjectURL(audioUrl)
        return
      }

      if (audioUrl) {
        try {
          const audio = new Audio(audioUrl)
          audio.volume = Math.max(0, Math.min(1, volume))
          this.activeAudio = audio
          this.activeAudioUrl = audioUrl

          audio.onplay = () => {
            if (reqId === this.activeRequestId) onStart()
          }
          audio.onended = () => {
            if (reqId === this.activeRequestId) {
              this.stop()
              onEnd()
            }
          }
          audio.onerror = () => {
            if (reqId === this.activeRequestId) {
              this.stop()
              this._speakBrowser(cleaned, { rate, pitch, volume, voiceURI, lang, onStart, onEnd, onError })
            }
          }

          await audio.play()
          return
        } catch {
          if (reqId !== this.activeRequestId) return
          this.stop()
          // Fall through to browser Web Speech API
        }
      }
    }

    if (reqId !== this.activeRequestId) return
    this._speakBrowser(cleaned, { rate, pitch, volume, voiceURI, lang, onStart, onEnd, onError })
  }

  _speakBrowser(cleaned, { rate, pitch, volume, voiceURI, lang, onStart, onEnd, onError }) {
    if (!this.isSupported || this.getVoices().length === 0) {
      onStart()
      const durationMs = Math.max(900, Math.min(3500, cleaned.length * 75))
      this.fallbackTimer = setTimeout(() => {
        this.fallbackTimer = null
        onEnd()
      }, durationMs)
      return
    }

    try {
      const utterance = new SpeechSynthesisUtterance(cleaned)
      utterance.rate = rate
      utterance.pitch = pitch
      utterance.volume = volume

      const voices = this.getVoices()
      let chosen = null
      if (lang === 'en') {
        chosen = voices.find((v) => /^en/i.test(v.lang)) || voices[0]
      } else {
        chosen =
          voices.find((v) => v.voiceURI === voiceURI) ||
          voices.find((v) => /^(fil|tl|id|es)/i.test(v.lang)) ||
          voices[0]
      }

      if (chosen) {
        utterance.voice = chosen
        utterance.lang = chosen.lang
      } else {
        utterance.lang = lang === 'en' ? 'en-US' : 'fil-PH'
      }

      utterance.onstart = () => onStart()
      utterance.onend = () => onEnd()
      utterance.onerror = (err) => {
        onError(err)
        onEnd()
      }

      window.speechSynthesis.speak(utterance)
    } catch (err) {
      onError(err)
      onEnd()
    }
  }
}

export const speechService = new SpeechService()
