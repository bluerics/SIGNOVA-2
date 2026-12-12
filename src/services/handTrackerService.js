/**
 * SIGNOVA — Browser MediaPipe HandLandmarker + Upper-Body PoseLandmarker Service
 *
 * Loads MediaPipe Tasks Vision locally from `/mediapipe/wasm`,
 * `/mediapipe/hand_landmarker.task`, and `/mediapipe/pose_landmarker_lite.task`
 * (with automatic GPU -> CPU fallback) to detect 21-point two-hand landmarks
 * plus 7 upper-body face/shoulder/elbow anchor landmarks (147 dims/frame).
 */

import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision'

class HandTrackerService {
  constructor() {
    this.landmarker = null
    this.poseLandmarker = null
    this.loadingPromise = null
    this.status = 'idle' // 'idle' | 'loading' | 'ready' | 'error'
    this.error = null
    this.delegate = 'GPU'
    this.poseReady = false
  }

  async init() {
    if (this.landmarker) return this.landmarker
    if (this.loadingPromise) return this.loadingPromise

    this.status = 'loading'
    this.error = null

    this.loadingPromise = (async () => {
      const wasmPath = '/mediapipe/wasm'
      const handModelPath = '/mediapipe/hand_landmarker.task'
      const poseModelPath = '/mediapipe/pose_landmarker_lite.task'

      const vision = await FilesetResolver.forVisionTasks(wasmPath)

      // 1. HandLandmarker (GPU -> CPU fallback)
      try {
        this.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: handModelPath,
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
            modelAssetPath: handModelPath,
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

      // 2. Upper-Body PoseLandmarker (optional graceful load; anchors nose/eyes/shoulders/elbows)
      try {
        this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: poseModelPath,
            delegate: this.delegate,
          },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.4,
          minPosePresenceConfidence: 0.4,
          minTrackingConfidence: 0.35,
        })
        this.poseReady = true
      } catch {
        try {
          this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: poseModelPath,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.4,
            minPosePresenceConfidence: 0.4,
            minTrackingConfidence: 0.35,
          })
          this.poseReady = true
        } catch {
          this.poseLandmarker = null
          this.poseReady = false
        }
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

  detectPoseForVideo(videoEl, timestampMs) {
    if (!this.poseLandmarker || !videoEl || videoEl.readyState < 2) {
      return null
    }
    return this.poseLandmarker.detectForVideo(videoEl, timestampMs)
  }
}

export const handTrackerService = new HandTrackerService()
