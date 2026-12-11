/**
 * SIGNOVA — Browser MediaPipe HandLandmarker Service
 *
 * Loads MediaPipe Tasks Vision locally from `/mediapipe/wasm` and
 * `/mediapipe/hand_landmarker.task` (with automatic GPU -> CPU fallback)
 * to detect real 21-point hand landmarks directly from the laptop webcam.
 */

import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'

class HandTrackerService {
  constructor() {
    this.landmarker = null
    this.loadingPromise = null
    this.status = 'idle' // 'idle' | 'loading' | 'ready' | 'error'
    this.error = null
    this.delegate = 'GPU'
  }

  async init() {
    if (this.landmarker) return this.landmarker
    if (this.loadingPromise) return this.loadingPromise

    this.status = 'loading'
    this.error = null

    this.loadingPromise = (async () => {
      const wasmPath = '/mediapipe/wasm'
      const modelPath = '/mediapipe/hand_landmarker.task'

      const vision = await FilesetResolver.forVisionTasks(wasmPath)

      // Try WebGL GPU delegate first; fall back seamlessly to CPU if unavailable
      try {
        this.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: modelPath,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.4,
          minTrackingConfidence: 0.35,
        })
        this.delegate = 'GPU'
      } catch {
        this.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: modelPath,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.4,
          minTrackingConfidence: 0.35,
        })
        this.delegate = 'CPU'
      }

      this.status = 'ready'
      return this.landmarker
    })().catch((err) => {
      this.status = 'error'
      this.error = err?.message || 'Failed to initialize MediaPipe HandLandmarker'
      this.loadingPromise = null
      throw err
    })

    return this.loadingPromise
  }

  detectForVideo(videoEl, timestampMs) {
    if (!this.landmarker || !videoEl || videoEl.readyState < 2) {
      return null
    }
    return this.landmarker.detectForVideo(videoEl, timestampMs)
  }
}

export const handTrackerService = new HandTrackerService()
