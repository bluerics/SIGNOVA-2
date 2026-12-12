<script setup>
/**
 * SIGNOVA — Live Webcam & Sentence-Level Hand Tracking Panel
 *
 * Streams 30x126 two-hand MediaPipe landmarks [Left 63, Right 63] to the trained
 * 250-sign Conformer-BiGRU backend (`models/signova_unified.keras`).
 *
 * Sentence Workflow:
 *   1. While hands are in front of the webcam, each confirmed sign is added to
 *      the live phrase buffer (no premature word-by-word speech).
 *   2. Once the signer lowers their hands off camera for ~1.1s, the full phrase
 *      is automatically translated into grammatical English + grammatical Ilocano
 *      text and spoken aloud in Ilocano.
 */
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { Camera, CameraOff, Pause, Play, Hand, Scan, Upload, RotateCcw, Film } from 'lucide-vue-next'
import { classifyHandLandmarks } from '../services/aslClassifier'
import { handTrackerService } from '../services/handTrackerService'
import { neuralModelService } from '../services/neuralModelService'
import { useSignovaStore } from '../stores/signovaStore'

const store = useSignovaStore()
const videoEl = ref(null)
const canvasEl = ref(null)
const fileInputEl = ref(null)
const videoDevices = ref([])
const selectedDeviceId = ref('')
const showTrackerBox = ref(true)

// Uploaded ASL Test Video state (supports 1 clip, long continuous video, or multi-clip sentence queue)
const videoTestMode = ref(false)
const videoQueue = ref([]) // [{ name, url }]
const videoQueueIndex = ref(0)
const videoPlaying = ref(false)
const videoAnalyzing = ref(false)
const videoStatusText = ref('')

// Per-hand smoothed bounding boxes, last landmarks, velocity & 18-frame palm trajectory trails
const TRACKER_HOLD_MS = 320 // Keep tracker locked briefly through fast motion-blur frames
const handTrackState = {
  Left: { box: null, landmarks: null, score: 0.95, vx: 0, vy: 0, trail: [], lastSeen: 0 },
  Right: { box: null, landmarks: null, score: 0.95, vx: 0, vy: 0, trail: [], lastSeen: 0 },
}

const HANDS_OFF_FINALIZE_MS = 1400
const HANDS_OFF_GRACE_MS = 260 // Ignore brief motion-blur hand drop before starting countdown

// 7 Upper-Body Pose Anchor Indices (MediaPipe Pose 33-point layout):
// 0=Nose, 2=Left Eye, 5=Right Eye, 11=Left Shoulder, 12=Right Shoulder, 13=Left Elbow, 14=Right Elbow
const POSE_ANCHOR_INDICES = [0, 2, 5, 11, 12, 13, 14]

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
]

let mediaStream = null
let animFrameId = null
let lastVideoTime = -1
let lastDetectTimestamp = 0
let poseFrameCounter = 0
let cachedPoseLandmarks = null
let voteBuffer = []
let raw126Buffer = []
let lastNeuralCallMs = 0
let neuralStreakLabel = null
let neuralStreakCount = 0
let lastConfirmedNeuralLabel = null
let lastConfirmedNeuralAt = 0
let holdingSignId = null
let holdStartMs = 0
let lockedSignId = null
let lastHandSeenMs = 0
let handsLeftAtMs = 0
let hadHandsForPhrase = false
let unconfirmedGestureFrames = []
let tailFlushAttempted = false
let tailFlushInFlight = false
let frameTimestamps = []
let smoothedLatencyMs = 0
let lastStoreSyncMs = 0
let clipFrames126 = []
let clipLockedAnySign = false
let isLongContinuousClip = false
let videoNextTimer = null

const neuralActive = computed(
  () => store.settings.useNeuralBackend && store.neuralStatus === 'connected'
)

const activeVideoName = computed(() => videoQueue.value[videoQueueIndex.value]?.name || '')

function clearOverlay() {
  for (const side of ['Left', 'Right']) {
    handTrackState[side].box = null
    handTrackState[side].landmarks = null
    handTrackState[side].vx = 0
    handTrackState[side].vy = 0
    handTrackState[side].trail = []
    handTrackState[side].lastSeen = 0
  }
  const canvas = canvasEl.value
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height)
}

function renderSingleHand(ctx, side, st, w, h, alpha = 1) {
  const lm = st.landmarks
  if (!lm || !st.box) return

  const lineColor = side === 'Left' ? '#38bdf8' : '#2dd4bf'
  const glowColor = side === 'Left' ? 'rgba(56, 189, 248, 0.25)' : 'rgba(45, 212, 191, 0.25)'
  const dotColor = side === 'Left' ? '#e0f2fe' : '#ccfbf1'

  const palmX = lm[9].x * w
  const palmY = lm[9].y * h

  ctx.save()

  if (showTrackerBox.value) {
    // 1. Motion Trail Ribbon
    if (st.trail.length >= 2) {
      for (let t = 1; t < st.trail.length; t++) {
        const frac = t / st.trail.length
        ctx.beginPath()
        ctx.moveTo(st.trail[t - 1].x, st.trail[t - 1].y)
        ctx.lineTo(st.trail[t].x, st.trail[t].y)
        ctx.strokeStyle = lineColor
        ctx.globalAlpha = frac * 0.72 * alpha
        ctx.lineWidth = 1.5 + frac * 3.5
        ctx.lineCap = 'round'
        ctx.stroke()
      }
    }

    // 2. Smooth Hand Tracker Bounding Box + Corner Reticle Brackets
    const bx = st.box.minX
    const by = st.box.minY
    const bw = Math.max(24, st.box.maxX - st.box.minX)
    const bh = Math.max(24, st.box.maxY - st.box.minY)
    const corner = Math.min(18, bw * 0.25, bh * 0.25)

    ctx.fillStyle = glowColor
    ctx.globalAlpha = 0.22 * alpha
    ctx.fillRect(bx, by, bw, bh)

    ctx.strokeStyle = lineColor
    ctx.globalAlpha = 0.45 * alpha
    ctx.lineWidth = 1.25
    ctx.strokeRect(bx, by, bw, bh)

    ctx.globalAlpha = alpha
    ctx.strokeStyle = lineColor
    ctx.lineWidth = 3.2
    ctx.lineCap = 'round'
    ctx.beginPath()
    ctx.moveTo(bx, by + corner); ctx.lineTo(bx, by); ctx.lineTo(bx + corner, by)
    ctx.moveTo(bx + bw - corner, by); ctx.lineTo(bx + bw, by); ctx.lineTo(bx + bw, by + corner)
    ctx.moveTo(bx, by + bh - corner); ctx.lineTo(bx, by + bh); ctx.lineTo(bx + corner, by + bh)
    ctx.moveTo(bx + bw - corner, by + bh); ctx.lineTo(bx + bw, by + bh); ctx.lineTo(bx + bw, by + bh - corner)
    ctx.stroke()

    // Palm center crosshair tracker target
    ctx.beginPath()
    ctx.arc(palmX, palmY, 7, 0, Math.PI * 2)
    ctx.strokeStyle = lineColor
    ctx.lineWidth = 1.8
    ctx.stroke()
    ctx.beginPath()
    ctx.arc(palmX, palmY, 2.5, 0, Math.PI * 2)
    ctx.fillStyle = '#ffffff'
    ctx.fill()

    // Forward-readable tracker label pill (cancels CSS -scale-x-100 only in mirrored webcam mode)
    const labelText = `${side.toUpperCase()} HAND · ${Math.round(st.score * 100)}%`
    ctx.save()
    const labelY = by > 28 ? by - 6 : by + 22
    if (videoTestMode.value) {
      ctx.translate(st.box.minX, labelY)
    } else {
      ctx.translate(st.box.maxX, labelY)
      ctx.scale(-1, 1)
    }
    ctx.font = '700 11px Inter, Segoe UI, system-ui, sans-serif'
    const textW = ctx.measureText(labelText).width
    const pillW = textW + 14
    const pillH = 20
    ctx.fillStyle = 'rgba(11, 17, 23, 0.82)'
    ctx.beginPath()
    if (ctx.roundRect) {
      ctx.roundRect(0, -pillH + 4, pillW, pillH, 6)
    } else {
      ctx.rect(0, -pillH + 4, pillW, pillH)
    }
    ctx.fill()
    ctx.strokeStyle = lineColor
    ctx.lineWidth = 1.2
    ctx.stroke()
    ctx.fillStyle = '#f8fafc'
    ctx.fillText(labelText, 7, -2)
    ctx.restore()
  }

  // 3. 21-Point Hand Skeleton Bones & Landmarks
  ctx.globalAlpha = alpha
  ctx.strokeStyle = lineColor
  ctx.lineWidth = 2.4
  ctx.lineCap = 'round'
  for (const [a, b] of HAND_CONNECTIONS) {
    const pa = lm[a]
    const pb = lm[b]
    if (!pa || !pb) continue
    ctx.beginPath()
    ctx.moveTo(pa.x * w, pa.y * h)
    ctx.lineTo(pb.x * w, pb.y * h)
    ctx.stroke()
  }

  for (let j = 0; j < lm.length; j++) {
    const pt = lm[j]
    const isTip = j === 4 || j === 8 || j === 12 || j === 16 || j === 20
    ctx.beginPath()
    ctx.arc(pt.x * w, pt.y * h, isTip ? 4.8 : 2.8, 0, Math.PI * 2)
    ctx.fillStyle = isTip ? lineColor : dotColor
    ctx.fill()
  }

  ctx.restore()
}

function drawPoseAnchors(ctx, poseLm, w, h) {
  if (!showTrackerBox.value || !poseLm || poseLm.length < 15) return
  ctx.save()
  ctx.strokeStyle = 'rgba(45, 212, 191, 0.32)'
  ctx.lineWidth = 1.6
  ctx.setLineDash([4, 4])
  const pairs = [[11, 12], [11, 13], [12, 14]]
  for (const [a, b] of pairs) {
    const pa = poseLm[a]
    const pb = poseLm[b]
    if (!pa || !pb) continue
    ctx.beginPath()
    ctx.moveTo(pa.x * w, pa.y * h)
    ctx.lineTo(pb.x * w, pb.y * h)
    ctx.stroke()
  }
  ctx.setLineDash([])
  for (const idx of POSE_ANCHOR_INDICES) {
    const pt = poseLm[idx]
    if (!pt) continue
    ctx.beginPath()
    ctx.arc(pt.x * w, pt.y * h, idx === 0 ? 4.0 : 3.0, 0, Math.PI * 2)
    ctx.fillStyle = idx === 0 ? 'rgba(94, 234, 212, 0.72)' : 'rgba(45, 212, 191, 0.52)'
    ctx.fill()
  }
  ctx.restore()
}

function drawLandmarks(landmarksList, handednessList, video, poseLm = null) {
  const canvas = canvasEl.value
  if (!canvas || !video) return
  const w = video.videoWidth || 640
  const h = video.videoHeight || 480
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w
    canvas.height = h
  }
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, w, h)

  if (poseLm) {
    drawPoseAnchors(ctx, poseLm, w, h)
  }

  const now = performance.now()
  const seenSides = new Set()

  if (landmarksList && landmarksList.length > 0) {
    for (let i = 0; i < landmarksList.length; i++) {
      const lm = landmarksList[i]
      const handInfo = handednessList?.[i]?.[0]
      let side = handInfo?.categoryName || (i === 0 ? 'Right' : 'Left')
      if (seenSides.has(side)) {
        side = side === 'Left' ? 'Right' : 'Left'
      }
      seenSides.add(side)

      const trackScore = typeof handInfo?.score === 'number' ? handInfo.score : 0.95

      let minX = w
      let maxX = 0
      let minY = h
      let maxY = 0
      for (let j = 0; j < lm.length; j++) {
        const px = lm[j].x * w
        const py = lm[j].y * h
        if (px < minX) minX = px
        if (px > maxX) maxX = px
        if (py < minY) minY = py
        if (py > maxY) maxY = py
      }

      const pad = 22
      const rawBox = {
        minX: Math.max(4, minX - pad),
        maxX: Math.min(w - 4, maxX + pad),
        minY: Math.max(4, minY - pad),
        maxY: Math.min(h - 4, maxY + pad),
      }

      const st = handTrackState[side]
      const palmX = lm[9].x * w
      const palmY = lm[9].y * h

      if (st.landmarks && st.lastSeen > 0 && now - st.lastSeen < 200) {
        const prevX = st.landmarks[9].x * w
        const prevY = st.landmarks[9].y * h
        st.vx = st.vx * 0.4 + (palmX - prevX) * 0.6
        st.vy = st.vy * 0.4 + (palmY - prevY) * 0.6
      } else {
        st.vx = 0
        st.vy = 0
      }

      st.lastSeen = now
      st.score = trackScore
      st.landmarks = lm

      if (!st.box) {
        st.box = rawBox
      } else {
        // Tight tracking responsiveness (a = 0.65) so box follows fast motion cleanly
        const a = 0.65
        st.box = {
          minX: st.box.minX * (1 - a) + rawBox.minX * a,
          maxX: st.box.maxX * (1 - a) + rawBox.maxX * a,
          minY: st.box.minY * (1 - a) + rawBox.minY * a,
          maxY: st.box.maxY * (1 - a) + rawBox.maxY * a,
        }
      }

      st.trail.push({ x: palmX, y: palmY })
      if (st.trail.length > 18) st.trail.shift()

      renderSingleHand(ctx, side, st, w, h, 1)
    }
  }

  // Keep tracker & landmarks smoothly locked across brief motion-blur dropouts (< 320ms)
  for (const side of ['Left', 'Right']) {
    if (seenSides.has(side)) continue
    const st = handTrackState[side]
    const missedMs = now - st.lastSeen
    if (st.landmarks && st.box && missedMs <= TRACKER_HOLD_MS) {
      // Gentle damped motion extrapolation during brief blur
      const dx = (st.vx * 0.35) / w
      const dy = (st.vy * 0.35) / h
      st.vx *= 0.72
      st.vy *= 0.72
      st.landmarks = st.landmarks.map((pt) => ({
        x: Math.max(0, Math.min(1, pt.x + dx)),
        y: Math.max(0, Math.min(1, pt.y + dy)),
        z: pt.z,
      }))
      const shiftX = dx * w
      const shiftY = dy * h
      st.box = {
        minX: Math.max(4, Math.min(w - 28, st.box.minX + shiftX)),
        maxX: Math.max(28, Math.min(w - 4, st.box.maxX + shiftX)),
        minY: Math.max(4, Math.min(h - 28, st.box.minY + shiftY)),
        maxY: Math.max(28, Math.min(h - 4, st.box.maxY + shiftY)),
      }
      const fadeAlpha = Math.max(0.45, 1 - (missedMs / TRACKER_HOLD_MS) * 0.5)
      renderSingleHand(ctx, side, st, w, h, fadeAlpha)
    } else if (missedMs > TRACKER_HOLD_MS) {
      st.box = null
      st.landmarks = null
      st.vx = 0
      st.vy = 0
      st.trail = []
    }
  }
}

function extract147Frame(landmarksList, handednessList, poseLm = null) {
  const frame = new Array(147).fill(0)
  let leftFilled = false
  let rightFilled = false

  for (let i = 0; i < landmarksList.length && i < 2; i++) {
    const lm = landmarksList[i]
    if (!lm || lm.length < 21) continue

    const cat = handednessList?.[i]?.[0]?.categoryName || ''
    let slot = cat === 'Left' ? 'left' : cat === 'Right' ? 'right' : null
    if (slot === 'left' && leftFilled) slot = 'right'
    else if (slot === 'right' && rightFilled) slot = 'left'
    if (!slot) slot = !rightFilled ? 'right' : 'left'

    const offset = slot === 'left' ? 0 : 63
    if (slot === 'left') leftFilled = true
    else rightFilled = true

    for (let j = 0; j < 21; j++) {
      const pt = lm[j]
      frame[offset + j * 3] = pt.x
      frame[offset + j * 3 + 1] = pt.y
      frame[offset + j * 3 + 2] = pt.z
    }
  }

  // Append 7 Upper-Body Pose Anchors [126..146]: nose, L/R eye, L/R shoulder, L/R elbow
  if (poseLm && poseLm.length >= 15) {
    for (let k = 0; k < POSE_ANCHOR_INDICES.length; k++) {
      const pt = poseLm[POSE_ANCHOR_INDICES[k]]
      if (!pt) continue
      const off = 126 + k * 3
      frame[off] = pt.x
      frame[off + 1] = pt.y
      frame[off + 2] = pt.z
    }
  }
  return frame
}

async function runNeuralInference(framesSnapshot, handsCount, currentFps) {
  const res = await neuralModelService.predictSequence(framesSnapshot, {
    topK: 5,
    dualCrop: true,
  })
  if (!res || !Array.isArray(res.topK) || res.topK.length === 0) return
  if (!videoTestMode.value && (!store.isDetectionActive || !store.sensorEnabled)) return

  const now = performance.now()
  const top = res.topK[0]
  const second = res.topK[1]
  const threshold = store.settings.neuralConfidenceThreshold
  store.setLiveNeuralPredictions(res.topK, framesSnapshot.length)

  // Continuous multi-sign detection: accepts clear threshold hit OR strong top-1/top-2 margin
  const strongMargin = second ? top.confidence >= 0.24 && top.confidence >= second.confidence * 1.65 : false
  const passesThreshold = top.confidence >= Math.min(threshold, 0.30) || strongMargin

  if (passesThreshold) {
    if (neuralStreakLabel === top.label) {
      neuralStreakCount += 1
    } else {
      neuralStreakLabel = top.label
      neuralStreakCount = 1
    }

    // High-confidence or clear-margin signs confirm in 1 window; moderate signs confirm in 2 windows
    const neededStreak = top.confidence >= 0.45 || (strongMargin && top.confidence >= 0.30) ? 1 : 2
    const progress = Math.min(1, neuralStreakCount / neededStreak)
    const isDifferentSign = top.label !== lastConfirmedNeuralLabel
    const cooldownPassed = isDifferentSign || now - lastConfirmedNeuralAt > 1800

    if (neuralStreakCount >= neededStreak && cooldownPassed) {
      lastConfirmedNeuralLabel = top.label
      lastConfirmedNeuralAt = now
      neuralStreakCount = 0
      hadHandsForPhrase = true
      unconfirmedGestureFrames = []
      if (videoTestMode.value) clipLockedAnySign = true
      // Keep only the last 6 transition frames so the next continuous sign captures fast without blending!
      raw126Buffer = raw126Buffer.slice(-6)
      store.confirmNeuralPrediction(top, res.latencyMs)
      store.updateLiveTrackingState({
        handsCount,
        candidate: null,
        gestureCue: `Array [${store.pendingSigns.length}]: +${top.english} · keep signing!`,
        progress: 1,
        measuredFps: currentFps,
        measuredLatency: res.latencyMs,
      })
    } else {
      store.updateLiveTrackingState({
        handsCount,
        candidate: {
          id: `neural-${top.label}`,
          aslGloss: top.gloss,
          english: top.english,
        },
        gestureCue: `Signing… ${top.english} (${Math.round(top.confidence * 100)}%)`,
        progress,
        measuredFps: currentFps,
        measuredLatency: res.latencyMs,
      })
    }
  } else {
    neuralStreakLabel = null
    neuralStreakCount = 0
    store.updateLiveTrackingState({
      handsCount,
      candidate: null,
      gestureCue:
        store.pendingSigns.length > 0
          ? `Array [${store.pendingSigns.length}] · Next: ${top.english} (${Math.round(top.confidence * 100)}%)`
          : `Signing… Best: ${top.english} (${Math.round(top.confidence * 100)}%)`,
      progress: 0,
      measuredFps: currentFps,
      measuredLatency: res.latencyMs,
    })
  }
}

async function flushCompletedGestureOnHandsOff(framesSnapshot) {
  if (tailFlushInFlight || !framesSnapshot || framesSnapshot.length < 6) return
  tailFlushInFlight = true
  try {
    const res = await neuralModelService.predictSequence(framesSnapshot, {
      topK: 5,
      dualCrop: true,
      waitForInFlight: true,
    })
    if (!res || !Array.isArray(res.topK) || res.topK.length === 0) return
    const top = res.topK[0]
    const second = res.topK[1]
    const clearMargin = second ? top.confidence >= 0.20 && top.confidence >= second.confidence * 1.5 : false
    if (top.confidence >= 0.25 || clearMargin) {
      store.setLiveNeuralPredictions(res.topK, Math.min(30, framesSnapshot.length))
      store.confirmNeuralPrediction(top, res.latencyMs)
      hadHandsForPhrase = true
      handsLeftAtMs = performance.now()
    }
  } finally {
    tailFlushInFlight = false
  }
}

async function initHandTracker() {
  if (store.trackerStatus === 'ready' || store.trackerStatus === 'loading') return
  store.trackerStatus = 'loading'
  store.trackerError = null
  try {
    await handTrackerService.init()
    store.trackerStatus = 'ready'
    store.trackerDelegate = handTrackerService.delegate
  } catch (err) {
    store.trackerStatus = 'error'
    store.trackerError = err?.message || 'Failed to initialize MediaPipe HandLandmarker.'
  }
}

async function refreshCameraDevices() {
  if (!navigator.mediaDevices?.enumerateDevices) return
  try {
    const devices = await navigator.mediaDevices.enumerateDevices()
    videoDevices.value = devices.filter((d) => d.kind === 'videoinput')
    if (!selectedDeviceId.value && videoDevices.value.length > 0) {
      const currentTrack = mediaStream?.getVideoTracks?.()[0]
      const currentId = currentTrack?.getSettings?.()?.deviceId
      selectedDeviceId.value = currentId || videoDevices.value[0].deviceId
    }
  } catch {
    // ignore enumeration errors
  }
}

async function startSensor() {
  stopSensor()
  lastVideoTime = -1
  store.cameraError = null
  initHandTracker()

  if (!window.isSecureContext && location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
    store.cameraError =
      'Chrome blocks webcam on non-HTTPS IP addresses — open http://localhost:5173/ instead.'
    store.webcamActive = false
    return
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    store.cameraError = 'Webcam API unavailable — open http://localhost:5173/ in Chrome.'
    store.webcamActive = false
    return
  }

  const videoConstraints = selectedDeviceId.value
    ? { deviceId: { exact: selectedDeviceId.value }, width: { ideal: 640 }, height: { ideal: 480 } }
    : { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }

  try {
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      })
    } catch (firstErr) {
      // Fallback to unconstrained { video: true } for USB / desktop webcams that reject facingMode
      if (firstErr?.name === 'OverconstrainedError' || firstErr?.name === 'NotFoundError') {
        mediaStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      } else {
        throw firstErr
      }
    }

    if (videoEl.value) {
      videoEl.value.srcObject = mediaStream
      await videoEl.value.play()
    }
    store.webcamActive = true
    await refreshCameraDevices()
  } catch (err) {
    const name = err?.name || 'Error'
    if (name === 'NotReadableError' || name === 'TrackStartError') {
      store.cameraError =
        'Camera is already in use by another tab or app (close the camera in Antigravity / other browser tabs, then click Enable Webcam).'
    } else if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
      store.cameraError =
        'Camera permission blocked in Chrome — click the icon beside localhost:5173 in the address bar → Allow Camera → Reload.'
    } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
      store.cameraError = 'No webcam found — connect a camera and click Enable Webcam.'
    } else {
      store.cameraError = `Webcam error (${name}): ${err?.message || 'Could not start camera.'}`
    }
    store.webcamActive = false
  }
}

function handleCameraChange() {
  if (store.sensorEnabled) {
    startSensor()
  }
}

function stopSensor() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop())
    mediaStream = null
  }
  if (videoEl.value) {
    videoEl.value.srcObject = null
  }
  clearOverlay()
  voteBuffer = []
  raw126Buffer = []
  neuralStreakLabel = null
  neuralStreakCount = 0
  holdingSignId = null
  lockedSignId = null
  handsLeftAtMs = 0
  hadHandsForPhrase = false
  unconfirmedGestureFrames = []
  tailFlushAttempted = false
  tailFlushInFlight = false
  store.handsOffProgress = 0
  store.setLiveNeuralPredictions([], 0)
  store.webcamActive = false
}

function toggleWebcam() {
  if (videoTestMode.value) {
    exitVideoTestMode(true)
    return
  }
  store.sensorEnabled = !store.sensorEnabled
}

function triggerVideoUpload() {
  fileInputEl.value?.click()
}

function revokeVideoQueue() {
  for (const item of videoQueue.value) {
    try {
      URL.revokeObjectURL(item.url)
    } catch {
      // ignore
    }
  }
  videoQueue.value = []
  videoQueueIndex.value = 0
}

function stopLiveStreamOnly() {
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop())
    mediaStream = null
  }
  if (videoEl.value) {
    videoEl.value.srcObject = null
  }
  store.webcamActive = false
}

async function playVideoAtIndex(index) {
  if (videoNextTimer) {
    clearTimeout(videoNextTimer)
    videoNextTimer = null
  }
  const item = videoQueue.value[index]
  const video = videoEl.value
  if (!item || !video) return

  videoQueueIndex.value = index
  videoAnalyzing.value = false
  videoStatusText.value = `Loading ${item.name}…`
  clearOverlay()
  clipFrames126 = []
  clipLockedAnySign = false
  isLongContinuousClip = false
  raw126Buffer = []
  voteBuffer = []
  neuralStreakLabel = null
  neuralStreakCount = 0
  lastConfirmedNeuralLabel = null
  lastVideoTime = -1
  store.setLiveNeuralPredictions([], 0)

  video.srcObject = null
  video.src = item.url
  video.loop = false
  video.muted = true
  video.playsInline = true

  await new Promise((resolve) => {
    const onReady = () => {
      video.removeEventListener('loadedmetadata', onReady)
      video.removeEventListener('error', onReady)
      resolve()
    }
    video.addEventListener('loadedmetadata', onReady, { once: true })
    video.addEventListener('error', onReady, { once: true })
    video.load()
  })

  if (!videoTestMode.value) return

  const dur = Number.isFinite(video.duration) ? video.duration : 0
  isLongContinuousClip = dur > 4.5
  video.playbackRate = dur > 0 && dur < 1.25 ? 0.75 : 1.0
  video.currentTime = 0
  videoStatusText.value = isLongContinuousClip
    ? `Playing continuous clip (${dur.toFixed(1)}s)…`
    : `Tracking ASL clip (${dur > 0 ? dur.toFixed(1) + 's' : 'video'})…`

  try {
    await video.play()
    videoPlaying.value = true
  } catch (err) {
    videoPlaying.value = false
    videoStatusText.value = `Could not play video: ${err?.message || 'unsupported format'}`
  }
}

async function handleVideoFilesSelected(event) {
  const files = Array.from(event.target?.files || [])
  if (event.target) event.target.value = ''
  if (files.length === 0) return

  if (videoNextTimer) {
    clearTimeout(videoNextTimer)
    videoNextTimer = null
  }

  stopLiveStreamOnly()
  revokeVideoQueue()
  store.cameraError = null
  store.isDetectionActive = true
  videoTestMode.value = true
  videoPlaying.value = false
  videoStatusText.value = 'Initializing MediaPipe Hand AI…'

  await initHandTracker()
  if (!videoTestMode.value) return

  if (store.trackerStatus !== 'ready') {
    videoStatusText.value = store.trackerError || 'MediaPipe Hand AI failed to load.'
    return
  }

  videoQueue.value = files.map((file) => ({
    name: file.name,
    url: URL.createObjectURL(file),
  }))

  await playVideoAtIndex(0)
}

async function handleVideoEnded() {
  if (!videoTestMode.value) return
  videoPlaying.value = false

  const useNeural = store.settings.useNeuralBackend && store.neuralStatus === 'connected'
  const shouldClassifyWholeClip =
    !isLongContinuousClip || !clipLockedAnySign || raw126Buffer.length >= 12

  if (shouldClassifyWholeClip) {
    const framesToSend = !isLongContinuousClip || !clipLockedAnySign ? clipFrames126 : raw126Buffer

    if (framesToSend.length >= 4 && useNeural) {
      videoAnalyzing.value = true
      videoStatusText.value = `Classifying ${framesToSend.length} hand frames…`
      try {
        const res = await neuralModelService.predictSequence(framesToSend, {
          topK: 5,
          dualCrop: true,
          waitForInFlight: true,
        })
        if (!videoTestMode.value) return
        if (res && Array.isArray(res.topK) && res.topK.length > 0) {
          store.setLiveNeuralPredictions(res.topK, Math.min(30, framesToSend.length))
          const top = res.topK[0]
          store.confirmNeuralPrediction(top, res.latencyMs)
          videoStatusText.value = `Detected: ${top.english} (${Math.round(top.confidence * 100)}%)`
        } else {
          videoStatusText.value = 'No prediction returned — check local AI server.'
        }
      } catch (err) {
        videoStatusText.value = `Prediction error: ${err?.message || 'failed'}`
      } finally {
        videoAnalyzing.value = false
      }
    } else if (clipFrames126.length < 4) {
      videoStatusText.value = 'No hands detected in clip — try a clearer front-facing ASL video.'
    } else if (!useNeural) {
      videoStatusText.value = 'Local 347-class AI server is offline — click Reconnect.'
    }
  }

  if (!videoTestMode.value) return

  if (videoQueueIndex.value + 1 < videoQueue.value.length) {
    videoNextTimer = setTimeout(() => {
      if (videoTestMode.value) {
        playVideoAtIndex(videoQueueIndex.value + 1)
      }
    }, 400)
  } else if (store.pendingSigns.length > 0 && !store.isFinalizingSentence) {
    videoStatusText.value =
      videoQueue.value.length > 1
        ? `All ${videoQueue.value.length} clips done — translating full sentence…`
        : `${videoStatusText.value} · Translating to Ilocano…`
    videoNextTimer = setTimeout(() => {
      if (videoTestMode.value && store.pendingSigns.length > 0) {
        store.finalizeSentence()
      }
    }, 650)
  }
}

function replayVideoQueue() {
  if (!videoTestMode.value || videoQueue.value.length === 0) return
  store.clearOutput()
  playVideoAtIndex(0)
}

function exitVideoTestMode(enableWebcam = true) {
  if (videoNextTimer) {
    clearTimeout(videoNextTimer)
    videoNextTimer = null
  }
  videoTestMode.value = false
  videoPlaying.value = false
  videoAnalyzing.value = false
  videoStatusText.value = ''
  clipFrames126 = []
  clipLockedAnySign = false
  isLongContinuousClip = false
  if (videoEl.value) {
    try {
      videoEl.value.pause()
    } catch {
      // ignore
    }
    videoEl.value.removeAttribute('src')
    videoEl.value.load()
  }
  revokeVideoQueue()
  clearOverlay()
  raw126Buffer = []
  voteBuffer = []
  store.setLiveNeuralPredictions([], 0)

  if (enableWebcam) {
    store.sensorEnabled = true
    startSensor()
  }
}

function tickSensor() {
  const now = performance.now()
  const video = videoEl.value

  if (
    videoTestMode.value &&
    videoPlaying.value &&
    store.trackerStatus === 'ready' &&
    video &&
    video.readyState >= 2 &&
    video.videoWidth > 0 &&
    !video.paused &&
    !video.ended &&
    video.currentTime !== lastVideoTime
  ) {
    lastVideoTime = video.currentTime
    const detectTs = Math.max(lastDetectTimestamp + 1, Math.round(now))
    lastDetectTimestamp = detectTs

    const t0 = performance.now()
    let result = null
    try {
      result = handTrackerService.detectForVideo(video, detectTs)
    } catch {
      result = null
    }
    poseFrameCounter += 1
    if (handTrackerService.poseReady && (poseFrameCounter % 2 === 1 || !cachedPoseLandmarks)) {
      try {
        const poseRes = handTrackerService.detectPoseForVideo(video, detectTs)
        cachedPoseLandmarks = poseRes?.landmarks?.[0] || cachedPoseLandmarks
      } catch {
        // ignore transient pose errors
      }
    }
    const infMs = performance.now() - t0
    smoothedLatencyMs = smoothedLatencyMs === 0 ? infMs : smoothedLatencyMs * 0.8 + infMs * 0.2

    frameTimestamps.push(now)
    while (frameTimestamps.length > 0 && now - frameTimestamps[0] > 1000) {
      frameTimestamps.shift()
    }
    const currentFps = frameTimestamps.length
    const hands = result?.landmarks || []
    const useNeural = store.settings.useNeuralBackend && store.neuralStatus === 'connected'

    drawLandmarks(hands, result?.handednesses, video, cachedPoseLandmarks)

    if (hands.length > 0) {
      const frame147 = extract147Frame(hands, result?.handednesses, cachedPoseLandmarks)
      clipFrames126.push(frame147)

      if (isLongContinuousClip && useNeural) {
        raw126Buffer.push(frame147)
        if (raw126Buffer.length > 30) {
          raw126Buffer.shift()
        }
        if (raw126Buffer.length >= 14 && now - lastNeuralCallMs >= 240 && !neuralModelService.inFlight) {
          lastNeuralCallMs = now
          runNeuralInference(raw126Buffer.slice(), hands.length, currentFps)
        }
      } else if (now - lastStoreSyncMs > 90) {
        lastStoreSyncMs = now
        store.setLiveNeuralPredictions(store.liveTopPredictions, Math.min(30, clipFrames126.length))
        store.updateLiveTrackingState({
          handsCount: hands.length,
          candidate: null,
          gestureCue: `Video tracking (${clipFrames126.length} frames)…`,
          progress: Math.min(1, clipFrames126.length / 30),
          measuredFps: currentFps,
          measuredLatency: Math.round(smoothedLatencyMs),
        })
      }
    }
  } else if (
    !videoTestMode.value &&
    store.sensorEnabled &&
    store.webcamActive &&
    store.isDetectionActive &&
    store.trackerStatus === 'ready' &&
    video &&
    video.readyState >= 2 &&
    video.videoWidth > 0 &&
    video.currentTime !== lastVideoTime
  ) {
    lastVideoTime = video.currentTime
    const detectTs = Math.max(lastDetectTimestamp + 1, Math.round(now))
    lastDetectTimestamp = detectTs

    const t0 = performance.now()
    let result = null
    try {
      result = handTrackerService.detectForVideo(video, detectTs)
    } catch {
      result = null
    }
    poseFrameCounter += 1
    if (handTrackerService.poseReady && (poseFrameCounter % 2 === 1 || !cachedPoseLandmarks)) {
      try {
        const poseRes = handTrackerService.detectPoseForVideo(video, detectTs)
        cachedPoseLandmarks = poseRes?.landmarks?.[0] || cachedPoseLandmarks
      } catch {
        // ignore transient pose errors
      }
    }
    const infMs = performance.now() - t0
    smoothedLatencyMs = smoothedLatencyMs === 0 ? infMs : smoothedLatencyMs * 0.8 + infMs * 0.2

    frameTimestamps.push(now)
    while (frameTimestamps.length > 0 && now - frameTimestamps[0] > 1000) {
      frameTimestamps.shift()
    }
    const currentFps = frameTimestamps.length
    const hands = result?.landmarks || []
    const useNeural = store.settings.useNeuralBackend && store.neuralStatus === 'connected'

    drawLandmarks(hands, result?.handednesses, video, cachedPoseLandmarks)

    if (hands.length > 0) {
      lastHandSeenMs = now
      handsLeftAtMs = 0
      hadHandsForPhrase = true
      tailFlushAttempted = false
      if (store.handsOffProgress !== 0) {
        store.handsOffProgress = 0
      }

      if (useNeural) {
        const frame147 = extract147Frame(hands, result?.handednesses, cachedPoseLandmarks)
        raw126Buffer.push(frame147)
        if (raw126Buffer.length > 30) {
          raw126Buffer.shift()
        }
        unconfirmedGestureFrames.push(frame147)
        if (unconfirmedGestureFrames.length > 36) {
          unconfirmedGestureFrames.shift()
        }

        if (raw126Buffer.length >= 12 && now - lastNeuralCallMs >= 220 && !neuralModelService.inFlight) {
          lastNeuralCallMs = now
          runNeuralInference(raw126Buffer.slice(), hands.length, currentFps)
        } else if (now - lastStoreSyncMs > 100 && raw126Buffer.length < 12) {
          lastStoreSyncMs = now
          store.setLiveNeuralPredictions(store.liveTopPredictions, raw126Buffer.length)
          store.updateLiveTrackingState({
            handsCount: hands.length,
            candidate: null,
            gestureCue:
              store.pendingSigns.length > 0
                ? `Phrase (${store.pendingSigns.length} signs) · capturing next…`
                : `Capturing sign (${raw126Buffer.length}/30)…`,
            progress: raw126Buffer.length / 30,
            measuredFps: currentFps,
            measuredLatency: Math.round(smoothedLatencyMs),
          })
        }
      } else {
        const aspect = video.videoWidth / Math.max(1, video.videoHeight)
        const rawMatch = classifyHandLandmarks(hands, aspect)

        voteBuffer.push(rawMatch ? { id: rawMatch.sign.id, match: rawMatch } : null)
        if (voteBuffer.length > 4) voteBuffer.shift()

        let bestId = null
        let bestCount = 0
        let bestMatch = null
        const counts = {}
        for (const item of voteBuffer) {
          if (!item) continue
          counts[item.id] = (counts[item.id] || 0) + 1
          if (counts[item.id] >= bestCount) {
            bestCount = counts[item.id]
            bestId = item.id
            bestMatch = item.match
          }
        }

        if (bestId && bestCount >= 3 && bestMatch) {
          const sign = bestMatch.sign
          if (lockedSignId === sign.id) {
            if (now - lastStoreSyncMs > 80) {
              lastStoreSyncMs = now
              store.updateLiveTrackingState({
                handsCount: hands.length,
                candidate: null,
                gestureCue: `Added "${sign.english}" · lower hands to translate`,
                progress: 1,
                measuredFps: currentFps,
                measuredLatency: Math.round(smoothedLatencyMs),
              })
            }
          } else {
            if (holdingSignId !== sign.id) {
              holdingSignId = sign.id
              holdStartMs = now
              lockedSignId = null
            }
            const holdDuration = Math.max(200, store.settings.holdDurationMs)
            const progress = Math.min(1, (now - holdStartMs) / holdDuration)

            if (progress >= 1) {
              lockedSignId = sign.id
              holdingSignId = null
              hadHandsForPhrase = true
              store.confirmLiveSign({
                sign,
                confidence: bestMatch.confidence,
                latencyMs: Math.round(smoothedLatencyMs),
              })
              store.updateLiveTrackingState({
                handsCount: hands.length,
                candidate: null,
                gestureCue: `Added "${sign.english}" · lower hands to translate`,
                progress: 1,
                measuredFps: currentFps,
                measuredLatency: Math.round(smoothedLatencyMs),
              })
            } else if (now - lastStoreSyncMs > 50) {
              lastStoreSyncMs = now
              store.updateLiveTrackingState({
                handsCount: hands.length,
                candidate: sign,
                gestureCue: bestMatch.gestureCue,
                progress,
                measuredFps: currentFps,
                measuredLatency: Math.round(smoothedLatencyMs),
              })
            }
          }
        } else {
          holdingSignId = null
          if (now - lastStoreSyncMs > 90) {
            lastStoreSyncMs = now
            store.updateLiveTrackingState({
              handsCount: hands.length,
              candidate: null,
              gestureCue: 'Hand detected — hold sign steady',
              progress: 0,
              measuredFps: currentFps,
              measuredLatency: Math.round(smoothedLatencyMs),
            })
          }
        }
      }
    } else {
      // NO HANDS DETECTED IN FRAME:
      // 1) If user just finished a quick dynamic sign and lowered hands before live streak locked,
      //    classify that completed gesture immediately instead of discarding the buffer!
      if (
        useNeural &&
        hadHandsForPhrase &&
        !tailFlushAttempted &&
        !tailFlushInFlight &&
        unconfirmedGestureFrames.length >= 8 &&
        now - lastHandSeenMs >= HANDS_OFF_GRACE_MS
      ) {
        tailFlushAttempted = true
        const tailSnap = unconfirmedGestureFrames.slice(-30)
        unconfirmedGestureFrames = []
        flushCompletedGestureOnHandsOff(tailSnap)
      }

      // 2) Wait brief motion-blur grace, then finalize full array after 1.4s!
      if (hadHandsForPhrase && store.pendingSigns.length > 0 && !store.isFinalizingSentence && !tailFlushInFlight) {
        if (handsLeftAtMs === 0) {
          handsLeftAtMs = now
        }
        const rawElapsed = now - handsLeftAtMs
        if (rawElapsed >= HANDS_OFF_GRACE_MS) {
          const elapsed = rawElapsed - HANDS_OFF_GRACE_MS
          const prog = Math.min(1, elapsed / HANDS_OFF_FINALIZE_MS)
          store.handsOffProgress = prog

          if (elapsed >= HANDS_OFF_FINALIZE_MS) {
            handsLeftAtMs = 0
            hadHandsForPhrase = false
            unconfirmedGestureFrames = []
            tailFlushAttempted = false
            voteBuffer = []
            raw126Buffer = []
            neuralStreakLabel = null
            neuralStreakCount = 0
            lastConfirmedNeuralLabel = null
            holdingSignId = null
            lockedSignId = null
            store.setLiveNeuralPredictions([], 0)
            store.finalizeSentence()
          }
        }
      } else if (!tailFlushInFlight && now - lastHandSeenMs > 700) {
        voteBuffer = []
        raw126Buffer = []
        unconfirmedGestureFrames = []
        tailFlushAttempted = false
        neuralStreakLabel = null
        neuralStreakCount = 0
        lastConfirmedNeuralLabel = null
        holdingSignId = null
        lockedSignId = null
        if (store.liveTopPredictions.length > 0 || store.neuralBufferFrames > 0) {
          store.setLiveNeuralPredictions([], 0)
        }
        if (now - lastStoreSyncMs > 120) {
          lastStoreSyncMs = now
          store.updateLiveTrackingState({
            handsCount: 0,
            candidate: null,
            gestureCue: '',
            progress: 0,
            measuredFps: currentFps,
            measuredLatency: Math.round(smoothedLatencyMs),
          })
        }
      }
    }
  } else if (!store.isDetectionActive) {
    clearOverlay()
  }

  animFrameId = requestAnimationFrame(tickSensor)
}

watch(
  () => store.sensorEnabled,
  (enabled) => {
    if (videoTestMode.value) return
    if (enabled) startSensor()
    else stopSensor()
  }
)

onMounted(() => {
  if (store.sensorEnabled) {
    startSensor()
  }
  animFrameId = requestAnimationFrame(tickSensor)
})

onBeforeUnmount(() => {
  if (videoNextTimer) clearTimeout(videoNextTimer)
  revokeVideoQueue()
  stopSensor()
  if (animFrameId) cancelAnimationFrame(animFrameId)
})
</script>

<template>
  <section class="flex flex-col h-full min-h-0 app-surface border rounded-2xl overflow-hidden shadow-sm">
    <!-- Hidden File Picker for Test Video Upload (.mp4 / .webm / .mov, single or multi-clip sentence) -->
    <input
      ref="fileInputEl"
      type="file"
      accept="video/*"
      multiple
      class="hidden"
      @change="handleVideoFilesSelected"
    />

    <!-- Webcam / Test Video Header Strip -->
    <div class="flex items-center justify-between gap-2 px-4 py-2.5 border-b border-theme app-surface-2 shrink-0">
      <div class="flex items-center gap-2 min-w-0">
        <span
          v-if="videoTestMode"
          class="inline-flex items-center gap-1.5 rounded-full border border-sky-500/45 bg-sky-500/15 text-sky-300 px-2.5 py-0.5 text-xs font-semibold shrink-0"
        >
          <Film class="w-3 h-3" />
          <span>Test Video</span>
        </span>
        <span
          v-else
          class="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold shrink-0"
          :class="
            store.webcamActive && store.isDetectionActive
              ? 'border-emerald-500/45 bg-emerald-500/15 text-emerald-300'
              : 'border-slate-500/40 bg-slate-500/15 text-slate-300'
          "
        >
          <span
            class="w-2 h-2 rounded-full"
            :class="store.webcamActive && store.isDetectionActive ? 'bg-emerald-400 animate-pulse' : 'bg-slate-400'"
          ></span>
          <span>Live Webcam</span>
        </span>

        <span
          v-if="videoTestMode && videoQueue.length > 0"
          class="text-[11px] font-mono text-secondary-theme truncate"
          :title="activeVideoName"
        >
          {{ videoQueueIndex + 1 }}/{{ videoQueue.length }} · {{ activeVideoName }}
        </span>
        <span
          v-else-if="store.webcamActive"
          class="text-[11px] font-mono text-secondary-theme truncate"
        >
          {{ store.fps }} FPS · {{ store.detectedHandsCount }} {{ store.detectedHandsCount === 1 ? 'hand' : 'hands' }}
        </span>
      </div>

      <div class="flex items-center gap-1.5 shrink-0">
        <select
          v-if="!videoTestMode && videoDevices.length > 1"
          v-model="selectedDeviceId"
          @change="handleCameraChange"
          title="Select Webcam"
          class="h-8 max-w-[140px] rounded-xl border border-theme app-surface px-2 text-[11px] font-semibold text-primary-theme focus:outline-none focus:border-teal-500 cursor-pointer"
        >
          <option
            v-for="(dev, idx) in videoDevices"
            :key="dev.deviceId"
            :value="dev.deviceId"
          >
            {{ dev.label || `Camera ${idx + 1}` }}
          </option>
        </select>

        <button
          type="button"
          @click="triggerVideoUpload"
          title="Upload one or more ASL videos (.mp4/.webm) to test recognition & sentence translation"
          class="flex items-center gap-1.5 h-8 px-2.5 rounded-xl border border-sky-500/40 bg-sky-500/15 text-sky-300 hover:bg-sky-500/25 text-xs font-semibold transition active:scale-95 cursor-pointer"
        >
          <Upload class="w-3.5 h-3.5" />
          <span class="hidden sm:inline">{{ videoTestMode ? 'New Video' : 'Test Video' }}</span>
        </button>

        <button
          v-if="videoTestMode && videoQueue.length > 0"
          type="button"
          @click="replayVideoQueue"
          :disabled="videoPlaying || videoAnalyzing"
          title="Replay uploaded video(s)"
          class="flex items-center gap-1 h-8 px-2.5 rounded-xl border border-teal-500/40 bg-teal-500/15 text-teal-300 hover:bg-teal-500/25 text-xs font-semibold transition active:scale-95 cursor-pointer disabled:opacity-40"
        >
          <RotateCcw class="w-3.5 h-3.5" />
          <span class="hidden md:inline">Replay</span>
        </button>

        <button
          type="button"
          @click="showTrackerBox = !showTrackerBox"
          :title="showTrackerBox ? 'Hide Hand Tracker Box & Trail' : 'Show Hand Tracker Box & Trail'"
          class="flex items-center gap-1 h-8 px-2.5 rounded-xl border text-xs font-semibold transition active:scale-95 cursor-pointer"
          :class="
            showTrackerBox
              ? 'border-teal-500/40 bg-teal-500/15 text-teal-300'
              : 'border-theme app-surface text-secondary-theme'
          "
        >
          <Scan class="w-3.5 h-3.5" />
          <span class="hidden lg:inline">Tracker</span>
        </button>

        <button
          v-if="!videoTestMode"
          type="button"
          @click="store.toggleDetection"
          :disabled="!store.webcamActive"
          class="flex items-center gap-1.5 h-8 px-2.5 rounded-xl border text-xs font-semibold transition active:scale-95 cursor-pointer disabled:opacity-40"
          :class="
            store.isDetectionActive
              ? 'border-amber-500/35 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20'
              : 'border-teal-500/50 bg-teal-600 text-white hover:bg-teal-500'
          "
        >
          <Pause v-if="store.isDetectionActive" class="w-3.5 h-3.5" />
          <Play v-else class="w-3.5 h-3.5" />
          <span>{{ store.isDetectionActive ? 'Pause' : 'Resume' }}</span>
        </button>

        <button
          v-if="videoTestMode"
          type="button"
          @click="exitVideoTestMode(true)"
          title="Switch back to Live Webcam"
          class="flex items-center gap-1.5 h-8 px-2.5 rounded-xl border border-emerald-500/45 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25 text-xs font-semibold transition active:scale-95 cursor-pointer"
        >
          <Camera class="w-3.5 h-3.5" />
          <span class="hidden sm:inline">Live Cam</span>
        </button>

        <button
          v-else
          type="button"
          @click="toggleWebcam"
          :title="store.sensorEnabled ? 'Turn Off Webcam' : 'Turn On Webcam'"
          class="flex items-center justify-center w-8 h-8 rounded-xl border border-theme app-surface text-secondary-theme hover:text-primary-theme transition active:scale-95 cursor-pointer"
        >
          <Camera v-if="store.sensorEnabled" class="w-4 h-4 text-teal-400" />
          <CameraOff v-else class="w-4 h-4 text-rose-400" />
        </button>
      </div>
    </div>

    <!-- Live Mirrored Video (or Unmirrored Uploaded Test Video) + MediaPipe Hand Landmark Canvas -->
    <div class="relative flex-1 min-h-[240px] bg-black flex items-center justify-center overflow-hidden">
      <video
        ref="videoEl"
        autoplay
        playsinline
        muted
        @ended="handleVideoEnded"
        class="w-full h-full"
        :class="[
          videoTestMode ? 'object-contain' : 'object-cover -scale-x-100',
          { 'opacity-20': !videoTestMode && (!store.webcamActive || !store.isDetectionActive) },
        ]"
      />
      <canvas
        ref="canvasEl"
        class="absolute inset-0 w-full h-full pointer-events-none"
        :class="videoTestMode ? 'object-contain' : 'object-cover -scale-x-100'"
      />

      <!-- Floating Status Pill over Uploaded Test Video -->
      <div
        v-if="videoTestMode"
        class="absolute top-3 left-3 right-3 flex items-center justify-between gap-2 pointer-events-none"
      >
        <div
          class="inline-flex items-center gap-1.5 rounded-full bg-black/75 backdrop-blur-md border border-sky-400/30 px-3 py-1 text-xs font-semibold text-white"
        >
          <Film
            class="w-3.5 h-3.5"
            :class="videoPlaying || videoAnalyzing ? 'text-sky-400 animate-pulse' : 'text-emerald-400'"
          />
          <span>
            {{ videoStatusText || 'Upload 1 or more ASL clips (.mp4) to test' }}
          </span>
        </div>

        <span
          v-if="store.latencyMs > 0"
          class="rounded-full bg-black/75 backdrop-blur-md border border-white/15 px-2.5 py-1 text-[11px] font-mono text-teal-300"
        >
          {{ store.latencyMs }} ms
        </span>
      </div>

      <!-- Floating Live Gesture Status Pill over Webcam -->
      <div
        v-else-if="store.webcamActive && store.isDetectionActive"
        class="absolute top-3 left-3 right-3 flex items-center justify-between gap-2 pointer-events-none"
      >
        <div
          class="inline-flex items-center gap-1.5 rounded-full bg-black/70 backdrop-blur-md border border-white/15 px-3 py-1 text-xs font-semibold text-white"
        >
          <Hand
            class="w-3.5 h-3.5"
            :class="
              store.handsOffProgress > 0
                ? 'text-amber-400 animate-pulse'
                : store.handDetected
                  ? 'text-emerald-400'
                  : 'text-slate-400'
            "
          />
          <span>
            {{
              store.trackerStatus === 'loading'
                ? 'Loading MediaPipe Hand AI…'
                : store.handsOffProgress > 0
                  ? 'Hands off camera — Translating full sentence…'
                  : store.handDetected
                    ? store.liveGestureCue || 'Tracking hands…'
                    : store.pendingSigns.length > 0
                      ? 'Lower hands or tap Translate Sentence'
                      : 'Sign a phrase, then lower hands off camera'
            }}
          </span>
        </div>

        <span
          v-if="store.latencyMs > 0"
          class="rounded-full bg-black/70 backdrop-blur-md border border-white/15 px-2.5 py-1 text-[11px] font-mono text-teal-300"
        >
          {{ store.latencyMs }} ms
        </span>
      </div>

      <!-- Hands-Off Auto-Translate Countdown Bar over Bottom of Webcam -->
      <div
        v-if="store.handsOffProgress > 0"
        class="absolute bottom-0 inset-x-0 h-1.5 bg-black/60"
      >
        <div
          class="h-full bg-gradient-to-r from-amber-400 to-emerald-400 transition-all duration-75"
          :style="{ width: `${Math.round(store.handsOffProgress * 100)}%` }"
        ></div>
      </div>

      <!-- Camera Off / Permission Prompt Overlay -->
      <div
        v-if="!videoTestMode && !store.webcamActive"
        class="absolute inset-0 flex flex-col items-center justify-center text-center p-6 bg-slate-950/85"
      >
        <div class="w-14 h-14 rounded-2xl bg-teal-500/15 border border-teal-500/35 flex items-center justify-center mb-3 text-teal-400">
          <Camera class="w-7 h-7" />
        </div>
        <p class="text-sm font-semibold text-white">
          {{ store.cameraError || 'Webcam is turned off' }}
        </p>
        <div class="mt-3 flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            @click="store.sensorEnabled = true; startSensor()"
            class="px-4 py-2 rounded-xl bg-teal-600 hover:bg-teal-500 text-white text-xs font-bold transition active:scale-95 cursor-pointer"
          >
            Enable Webcam
          </button>
          <button
            type="button"
            @click="triggerVideoUpload"
            class="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl border border-sky-400/50 bg-sky-500/20 hover:bg-sky-500/30 text-sky-200 text-xs font-bold transition active:scale-95 cursor-pointer"
          >
            <Upload class="w-3.5 h-3.5" />
            <span>Upload Test Video</span>
          </button>
        </div>
      </div>

      <!-- Paused Overlay -->
      <div
        v-else-if="!videoTestMode && !store.isDetectionActive"
        class="absolute inset-0 flex flex-col items-center justify-center bg-black/55 backdrop-blur-[2px]"
      >
        <span class="px-4 py-1.5 rounded-full bg-black/75 border border-white/20 text-xs font-bold text-amber-300">
          Recognition Paused
        </span>
      </div>
    </div>
  </section>
</template>
