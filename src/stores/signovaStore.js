import { defineStore } from 'pinia'
import { computed, ref, watch } from 'vue'
import { ilocanoTranslator } from '../services/ilocanoTranslator'
import { neuralModelService } from '../services/neuralModelService'
import { speechService } from '../services/speechService'

const SETTINGS_KEY = 'signova_settings_v5'
const HISTORY_KEY = 'signova_history_v2'

const DEFAULT_SETTINGS = {
  theme: 'dark', // 'dark' | 'light' | 'high-contrast'
  autoSpeak: true,
  onlineTranslation: true,
  confidenceThreshold: 0.78,
  neuralConfidenceThreshold: 0.32, // Tuned for continuous live signing across 311 classes
  useNeuralBackend: true,
  useNeuralTts: true,
  neuralVoice: 'ilo_female', // 'ilo_female' | 'ilo_male'
  holdDurationMs: 350,
  speechRate: 0.96,
  speechPitch: 1.0,
  speechVolume: 1.0,
  muted: false,
  selectedVoiceURI: '',
}

function loadSaved(key, fallback) {
  try {
    const raw = localStorage.getItem(key)
    if (!raw) return fallback
    return { ...fallback, ...JSON.parse(raw) }
  } catch {
    return fallback
  }
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY)
    return raw ? JSON.parse(raw) : []
  } catch {
    return []
  }
}

export const useSignovaStore = defineStore('signova', () => {
  // Persisted settings & history
  const settings = ref(loadSaved(SETTINGS_KEY, DEFAULT_SETTINGS))
  const history = ref(loadHistory())

  // Webcam & MediaPipe hand tracker state
  const sensorEnabled = ref(true)
  const webcamActive = ref(false)
  const cameraError = ref(null)
  const trackerStatus = ref('idle') // 'idle' | 'loading' | 'ready' | 'error'
  const trackerDelegate = ref('GPU')
  const trackerError = ref(null)
  const detectedHandsCount = ref(0)
  const liveGestureCue = ref('')

  // Recognition & pipeline state
  const isDetectionActive = ref(true)
  const pipelineState = ref('idle')
  const handDetected = ref(false)
  const candidateSign = ref(null)
  const holdProgress = ref(0)
  const statusNotice = ref('')
  const isTranslating = ref(false)
  const fps = ref(0)
  const latencyMs = ref(0)

  // Output state (finalized sentence + continuous ongoing signing array)
  const currentTranslation = ref(null)
  const pendingSigns = ref([]) // Continuous array of signs captured while hands keep signing
  const liveDraftTranslation = ref(null) // Live ongoing English + grammatical Ilocano preview
  const handsOffProgress = ref(0) // 0..1 countdown progress once hands leave frame
  const isFinalizingSentence = ref(false)
  let draftRequestSeq = 0

  // Speech state
  const isSpeaking = ref(false)
  const speakingLang = ref('ilo')
  const availableVoices = ref([])

  // Local Keras 311-class AI backend state
  const neuralStatus = ref('checking') // 'checking' | 'connected' | 'offline' | 'error'
  const neuralHealth = ref(null)
  const neuralLabels = ref([])
  const neuralError = ref(null)
  const liveTopPredictions = ref([])
  const neuralBufferFrames = ref(0)

  // Derived display output
  const composedIlocano = computed(() => currentTranslation.value?.ilocano || '')
  const composedEnglish = computed(() => currentTranslation.value?.english || '')
  const composedGloss = computed(() => currentTranslation.value?.aslGloss || '')
  const activePhonetic = computed(() => currentTranslation.value?.ipa || '')

  function applyTheme(theme) {
    if (typeof document !== 'undefined') {
      document.documentElement.setAttribute('data-theme', theme)
    }
  }

  watch(
    settings,
    (val) => {
      applyTheme(val.theme)
      ilocanoTranslator.setOnlineEnabled(val.onlineTranslation)
      try {
        localStorage.setItem(SETTINGS_KEY, JSON.stringify(val))
      } catch {
        // ignore
      }
    },
    { deep: true, immediate: true }
  )

  watch(
    history,
    (val) => {
      try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(val.slice(0, 150)))
      } catch {
        // ignore
      }
    },
    { deep: true }
  )

  function refreshVoices() {
    availableVoices.value = speechService.getVoices()
  }

  function speakText(text, lang = 'ilo') {
    const fallback = lang === 'en' ? composedEnglish.value : composedIlocano.value
    const target = (text || fallback || '').trim()
    if (!target) return

    speakingLang.value = lang
    speechService.speak(target, {
      rate: settings.value.speechRate,
      pitch: settings.value.speechPitch,
      volume: settings.value.speechVolume,
      voiceURI: settings.value.selectedVoiceURI,
      muted: settings.value.muted,
      lang,
      useNeuralTts: settings.value.useNeuralTts,
      neuralVoice: settings.value.neuralVoice,
      onStart: () => {
        isSpeaking.value = true
        pipelineState.value = 'speaking'
      },
      onEnd: () => {
        isSpeaking.value = false
        if (pipelineState.value === 'speaking') {
          pipelineState.value = isDetectionActive.value ? 'translated' : 'paused'
        }
      },
      onError: () => {
        isSpeaking.value = false
      },
    })
  }

  function stopSpeaking() {
    speechService.stop()
    isSpeaking.value = false
    if (pipelineState.value === 'speaking') {
      pipelineState.value = isDetectionActive.value ? 'idle' : 'paused'
    }
  }

  function toggleMute() {
    settings.value.muted = !settings.value.muted
    if (settings.value.muted && isSpeaking.value) {
      stopSpeaking()
    }
  }

  function cycleTheme() {
    const order = ['dark', 'light', 'high-contrast']
    settings.value.theme = order[(order.indexOf(settings.value.theme) + 1) % order.length]
  }

  function toggleDetection() {
    isDetectionActive.value = !isDetectionActive.value
    if (!isDetectionActive.value) {
      pipelineState.value = 'paused'
      handDetected.value = false
      detectedHandsCount.value = 0
      holdProgress.value = 0
      candidateSign.value = null
      liveGestureCue.value = ''
    } else {
      pipelineState.value = 'idle'
    }
  }

  function recordHistory(entry) {
    history.value.unshift({
      uid: `hist-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      ...entry,
    })
    if (history.value.length > 150) {
      history.value = history.value.slice(0, 150)
    }
  }

  function clearHistory() {
    history.value = []
  }

  let backendRetryTimer = null
  async function refreshNeuralBackend() {
    if (neuralStatus.value !== 'connected') {
      neuralStatus.value = 'checking'
    }
    const data = await neuralModelService.checkHealth()
    neuralStatus.value = neuralModelService.status
    neuralHealth.value = data
    neuralError.value = neuralModelService.error
    if (neuralModelService.labels.length > 0) {
      neuralLabels.value = neuralModelService.labels
    }
    // Auto-retry every 3s while the local AI + Native Ilocano TTS server is warming up
    if (neuralStatus.value !== 'connected') {
      if (!backendRetryTimer && typeof window !== 'undefined') {
        backendRetryTimer = window.setTimeout(() => {
          backendRetryTimer = null
          refreshNeuralBackend()
        }, 3000)
      }
    } else if (backendRetryTimer) {
      clearTimeout(backendRetryTimer)
      backendRetryTimer = null
    }
    return data
  }

  function setLiveNeuralPredictions(preds, bufferLen = 0) {
    liveTopPredictions.value = Array.isArray(preds) ? preds : []
    neuralBufferFrames.value = bufferLen
  }

  async function refreshLiveDraftTranslation() {
    const snapshot = pendingSigns.value.slice()
    if (snapshot.length === 0) {
      liveDraftTranslation.value = null
      return
    }
    const reqId = ++draftRequestSeq
    const glossInputs = snapshot.map((s) => s.label || s.english)
    const key = glossInputs.join('|')
    const interimEn = snapshot.map((s) => s.english).join(' ')

    if (!liveDraftTranslation.value) {
      liveDraftTranslation.value = {
        key,
        glosses: snapshot.map((s) => s.gloss),
        english: interimEn,
        ilocano: '…',
        ipa: '',
        engine: 'Updating live…',
        tier: 'verified',
        translationMs: 0,
      }
    }

    const res = await neuralModelService.translateSentence(glossInputs)
    if (reqId !== draftRequestSeq || pendingSigns.value.length === 0) return

    if (res && res.ilocano) {
      liveDraftTranslation.value = {
        key,
        glosses: res.glosses || snapshot.map((s) => s.gloss),
        english: res.english,
        ilocano: res.ilocano,
        ipa: res.ipa || '',
        engine: res.engine || 'Neural Ilocano Grammar',
        tier: res.tier || 'verified',
        translationMs: res.translationMs ?? 0,
      }
    } else {
      const fallback = await ilocanoTranslator.translate(interimEn)
      if (reqId !== draftRequestSeq || pendingSigns.value.length === 0) return
      liveDraftTranslation.value = {
        key,
        glosses: snapshot.map((s) => s.gloss),
        english: interimEn.charAt(0).toUpperCase() + interimEn.slice(1),
        ilocano: fallback.ilocano,
        ipa: fallback.ipa || '',
        engine: fallback.engine || 'Offline Ilocano',
        tier: fallback.tier || 'wiktionary',
        translationMs: fallback.translationMs ?? 0,
      }
    }
  }

  function addSpaceToSentence() {
    if (pendingSigns.value.length === 0) return
    const last = pendingSigns.value[pendingSigns.value.length - 1]
    if (last && last.label === 'space') return
    pendingSigns.value.push({
      uid: `sign-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      label: 'space',
      gloss: '␣',
      english: '␣',
      confidence: 1,
      latencyMs: 0,
    })
  }

  function addSignToSentence({ label, gloss, english, confidence = 0.9, latencyMs: infLatency = null, allowRepeat = false }) {
    const cleanLabel = (label || english || gloss || '').trim().toLowerCase()
    if (!cleanLabel) return

    const isSingleChar = /^[a-z0-9]$/.test(cleanLabel)
    const last = pendingSigns.value[pendingSigns.value.length - 1]
    if (!allowRepeat && !isSingleChar && last && last.label === cleanLabel) return

    if (pendingSigns.value.length >= 30) {
      pendingSigns.value.shift()
    }

    statusNotice.value = ''
    handsOffProgress.value = 0
    pendingSigns.value.push({
      uid: `sign-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      label: cleanLabel,
      gloss: (gloss || english || cleanLabel).toUpperCase(),
      english: english || cleanLabel,
      confidence: typeof confidence === 'number' ? confidence : 0.9,
      latencyMs: infLatency ?? latencyMs.value,
    })

    refreshLiveDraftTranslation()
  }

  function removePendingSign(uid) {
    pendingSigns.value = pendingSigns.value.filter((s) => s.uid !== uid)
    if (pendingSigns.value.length === 0) {
      liveDraftTranslation.value = null
      handsOffProgress.value = 0
    } else {
      refreshLiveDraftTranslation()
    }
  }

  function removeLastToken() {
    if (pendingSigns.value.length > 0) {
      pendingSigns.value.pop()
      if (pendingSigns.value.length === 0) {
        liveDraftTranslation.value = null
        handsOffProgress.value = 0
      } else {
        refreshLiveDraftTranslation()
      }
    } else {
      currentTranslation.value = null
    }
  }

  function clearOutput() {
    stopSpeaking()
    draftRequestSeq += 1
    pendingSigns.value = []
    liveDraftTranslation.value = null
    handsOffProgress.value = 0
    currentTranslation.value = null
    candidateSign.value = null
    holdProgress.value = 0
    statusNotice.value = ''
    if (isDetectionActive.value) {
      pipelineState.value = 'idle'
    }
  }

  async function finalizeSentence() {
    if (isFinalizingSentence.value || pendingSigns.value.length === 0) return

    const snapshot = pendingSigns.value.slice()
    const cachedDraft = liveDraftTranslation.value
    draftRequestSeq += 1
    pendingSigns.value = []
    liveDraftTranslation.value = null
    handsOffProgress.value = 0
    isFinalizingSentence.value = true
    isTranslating.value = true
    pipelineState.value = 'translating'
    statusNotice.value = ''

    const glossInputs = snapshot.map((s) => s.label || s.english)
    const key = glossInputs.join('|')
    const avgConfidence =
      snapshot.reduce((acc, s) => acc + (s.confidence || 0.9), 0) / snapshot.length
    const avgLatency = Math.round(
      snapshot.reduce((acc, s) => acc + (s.latencyMs || 0), 0) / snapshot.length
    )

    try {
      let result =
        cachedDraft && cachedDraft.key === key && cachedDraft.ilocano && cachedDraft.ilocano !== '…'
          ? cachedDraft
          : await neuralModelService.translateSentence(glossInputs)

      if (!result || !result.ilocano) {
        const joinedEn = snapshot.map((s) => s.english).join(' ')
        const fallback = await ilocanoTranslator.translate(joinedEn)
        result = {
          glosses: snapshot.map((s) => s.gloss),
          english: joinedEn.charAt(0).toUpperCase() + joinedEn.slice(1) + (snapshot.length > 1 ? '.' : ''),
          ilocano: fallback.ilocano,
          ipa: fallback.ipa || '',
          engine: fallback.engine || 'Offline Ilocano',
          tier: fallback.tier || 'wiktionary',
          translationMs: fallback.translationMs ?? 0,
        }
      }

      const record = {
        aslGloss: (result.glosses || snapshot.map((s) => s.gloss)).join(' + '),
        english: result.english,
        ilocano: result.ilocano,
        ipa: result.ipa || '',
        tier: result.tier || 'verified',
        engine: result.engine || 'Neural Ilocano Grammar',
        translationMs: result.translationMs ?? 0,
        confidence: Number(avgConfidence.toFixed(3)),
        latencyMs: avgLatency,
        timestamp: new Date().toISOString(),
      }

      currentTranslation.value = record
      pipelineState.value = 'translated'
      recordHistory(record)

      if (settings.value.autoSpeak && record.ilocano) {
        speakText(record.ilocano, 'ilo')
      }
    } finally {
      isTranslating.value = false
      isFinalizingSentence.value = false
    }
  }

  function confirmNeuralPrediction(pred, infLatency = null) {
    if (!pred) return
    addSignToSentence({
      label: pred.label || pred.lookupKey || pred.english,
      gloss: pred.gloss || String(pred.lookupKey || pred.label).toUpperCase(),
      english: pred.english || pred.label,
      confidence: typeof pred.confidence === 'number' ? pred.confidence : 0.92,
      latencyMs: infLatency ?? latencyMs.value,
    })
  }

  function confirmLiveSign({ sign, confidence, latencyMs: infLatency }) {
    addSignToSentence({
      label: sign.entryId || sign.english || sign.aslGloss,
      gloss: sign.aslGloss || (sign.english || '').toUpperCase(),
      english: sign.english || sign.aslGloss,
      confidence,
      latencyMs: infLatency,
    })
  }

  function updateLiveTrackingState({
    handsCount = 0,
    candidate = null,
    gestureCue = '',
    progress = 0,
    measuredFps = null,
    measuredLatency = null,
  }) {
    if (measuredFps !== null) fps.value = measuredFps
    if (measuredLatency !== null) latencyMs.value = measuredLatency

    detectedHandsCount.value = handsCount
    handDetected.value = handsCount > 0
    liveGestureCue.value = gestureCue

    if (handsCount > 0) {
      candidateSign.value = candidate
      holdProgress.value = progress
      if (!isSpeaking.value && !isTranslating.value) {
        pipelineState.value = candidate && progress > 0 && progress < 1 ? 'confirming' : 'tracking'
      }
    } else {
      candidateSign.value = null
      holdProgress.value = 0
      if (
        !isSpeaking.value &&
        !isTranslating.value &&
        pipelineState.value !== 'paused' &&
        pipelineState.value !== 'translated'
      ) {
        pipelineState.value = 'idle'
      }
    }
  }

  async function loadOfflineIlocanoLexicons() {
    try {
      const [verRes, kaiRes] = await Promise.all([
        fetch('/datasets/ilocano_verified_corpus.json'),
        fetch('/datasets/kaikki_ilocano_lexicon.json'),
      ])
      if (verRes.ok) {
        const ver = await verRes.json()
        ilocanoTranslator.setVerifiedCorpus(ver.entries || {})
      }
      if (kaiRes.ok) {
        const kai = await kaiRes.json()
        ilocanoTranslator.setLexicon(kai.enToIlo || {})
      }
    } catch {
      // Offline lexicons optional when backend is online
    }
  }

  let initialized = false
  function initPipeline() {
    if (initialized) return
    initialized = true

    refreshVoices()
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.addEventListener?.('voiceschanged', refreshVoices)
    }

    loadOfflineIlocanoLexicons()
    refreshNeuralBackend()
  }

  return {
    settings,
    history,
    sensorEnabled,
    webcamActive,
    cameraError,
    trackerStatus,
    trackerDelegate,
    trackerError,
    detectedHandsCount,
    liveGestureCue,
    addSpaceToSentence,
    isDetectionActive,
    pipelineState,
    handDetected,
    candidateSign,
    holdProgress,
    statusNotice,
    isTranslating,
    fps,
    latencyMs,
    currentTranslation,
    pendingSigns,
    liveDraftTranslation,
    handsOffProgress,
    isFinalizingSentence,
    composedIlocano,
    composedEnglish,
    composedGloss,
    activePhonetic,
    isSpeaking,
    speakingLang,
    availableVoices,
    neuralStatus,
    neuralHealth,
    neuralLabels,
    neuralError,
    liveTopPredictions,
    neuralBufferFrames,
    initPipeline,
    refreshNeuralBackend,
    setLiveNeuralPredictions,
    addSignToSentence,
    removePendingSign,
    removeLastToken,
    clearOutput,
    finalizeSentence,
    confirmNeuralPrediction,
    confirmLiveSign,
    updateLiveTrackingState,
    speakText,
    stopSpeaking,
    toggleMute,
    cycleTheme,
    toggleDetection,
    clearHistory,
  }
})
