<script setup>
import { computed } from 'vue'
import {
  Volume2,
  Square,
  X,
  AlertTriangle,
  Sparkles,
  CheckCircle2,
  Loader2,
  ArrowRight,
  Radio,
} from 'lucide-vue-next'
import { useSignovaStore } from '../stores/signovaStore'

const store = useSignovaStore()

const hasPending = computed(() => store.pendingSigns.length > 0)
const isLiveDraft = computed(() => hasPending.value && Boolean(store.liveDraftTranslation))

const displayEnglish = computed(() => {
  if (isLiveDraft.value) return store.liveDraftTranslation.english
  if (hasPending.value) return store.pendingSigns.map((s) => s.english).join(' ')
  return store.composedEnglish
})

const displayIlocano = computed(() => {
  if (isLiveDraft.value) return store.liveDraftTranslation.ilocano
  return store.composedIlocano
})

const hasOutput = computed(() => Boolean(displayEnglish.value || displayIlocano.value))

const sentenceFontClass = computed(() => {
  const maxLen = Math.max((displayEnglish.value || '').length, (displayIlocano.value || '').length)
  if (maxLen > 75) return 'text-xl sm:text-2xl leading-snug'
  if (maxLen > 36) return 'text-2xl sm:text-3xl leading-snug'
  return 'text-3xl sm:text-4xl leading-tight'
})

const confidencePercent = computed(() => {
  if (!store.currentTranslation?.confidence || hasPending.value) return null
  return Math.round(store.currentTranslation.confidence * 100)
})

function handleSpeakIlocano() {
  if (store.isSpeaking) {
    store.stopSpeaking()
  } else if (hasPending.value) {
    store.finalizeSentence()
  } else {
    store.speakText(store.composedIlocano, 'ilo')
  }
}
</script>

<template>
  <section class="flex flex-col min-h-0 app-surface border rounded-2xl overflow-hidden shadow-sm">
    <!-- Clean Header Bar -->
    <div class="flex items-center justify-between gap-2 px-5 py-3 border-b border-theme app-surface-2 shrink-0">
      <div class="flex items-center gap-2.5 min-w-0">
        <span
          class="text-[11px] font-bold uppercase tracking-[0.16em] px-2.5 py-0.5 rounded-full shrink-0"
          style="background: var(--accent-soft); color: var(--accent-text)"
        >
          ENGLISH &amp; ILOCANO TRANSLATION
        </span>

        <span
          v-if="hasPending"
          class="inline-flex items-center gap-1 text-[11px] font-bold text-amber-300 animate-pulse"
        >
          <Radio class="w-3 h-3" />
          ONGOING ({{ store.pendingSigns.length }})
        </span>
        <span
          v-else-if="confidencePercent !== null && hasOutput"
          class="inline-flex items-center gap-1 text-xs font-semibold font-mono tabular-nums text-emerald-400"
        >
          <CheckCircle2 class="w-3.5 h-3.5" />
          {{ confidencePercent }}%
        </span>
      </div>

      <!-- Speaking Audio Waveform Indicator -->
      <div
        v-if="store.isSpeaking"
        class="flex items-center gap-0.5 h-6 px-2.5 rounded-full bg-teal-500/15 border border-teal-500/35 shrink-0"
        aria-label="Speaking Ilocano audio"
      >
        <span
          v-for="i in 5"
          :key="i"
          class="w-1 h-3.5 rounded-full bg-teal-400 wave-bar"
          :style="{ animationDelay: `${i * 0.12}s` }"
        ></span>
      </div>
    </div>

    <!-- Wide Main Translation Stage -->
    <div class="flex-1 min-h-0 flex flex-col justify-between px-5 sm:px-7 py-5 gap-4 overflow-y-auto signova-scroll">
      <!-- Continuous Sign Array Buffer (grows live while signing; finalizes & speaks on hands-off) -->
      <div
        v-if="hasPending"
        class="rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 space-y-2.5 shrink-0"
      >
        <div class="flex items-center justify-between gap-2 text-xs">
          <span class="font-semibold text-amber-300">
            {{
              store.handsOffProgress > 0
                ? 'Hands off camera — Finalizing & speaking Ilocano…'
                : `Signing (${store.pendingSigns.length}) · Keep signing or lower hands to speak`
            }}
          </span>

          <div class="flex items-center gap-1.5 shrink-0">
            <button
              v-if="store.pendingSigns.some((s) => /^[a-z0-9]$/i.test(s.label))"
              type="button"
              @click="store.addSpaceToSentence"
              class="h-7 px-2.5 rounded-lg border border-amber-400/40 bg-black/25 hover:bg-black/40 text-amber-200 text-[11px] font-bold transition active:scale-95 cursor-pointer"
            >
              + Space
            </button>
            <button
              type="button"
              @click="store.finalizeSentence"
              :disabled="store.isFinalizingSentence"
              class="inline-flex items-center gap-1 h-7 px-2.5 rounded-lg bg-teal-600 hover:bg-teal-500 text-white text-[11px] font-bold transition active:scale-95 cursor-pointer disabled:opacity-50"
            >
              <span>Speak Now</span>
              <ArrowRight class="w-3 h-3" />
            </button>
          </div>
        </div>

        <div class="flex flex-wrap gap-1.5">
          <button
            v-for="(sig, idx) in store.pendingSigns"
            :key="sig.uid"
            type="button"
            @click="store.removePendingSign(sig.uid)"
            title="Tap to remove sign"
            class="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/35 bg-black/25 hover:border-rose-400/60 px-2.5 py-1 text-xs font-bold text-amber-100 transition active:scale-95 cursor-pointer"
          >
            <span class="font-mono text-[10px] text-amber-400/90">{{ idx + 1 }}.</span>
            <span>{{ sig.english }}</span>
            <X class="w-3 h-3 opacity-70" />
          </button>
        </div>

        <div v-if="store.handsOffProgress > 0" class="w-full h-1.5 rounded-full bg-amber-950/60 overflow-hidden">
          <div
            class="h-full bg-emerald-400 transition-all duration-75 rounded-full"
            :style="{ width: `${Math.round(store.handsOffProgress * 100)}%` }"
          ></div>
        </div>
      </div>

      <!-- Optional Notice -->
      <div
        v-if="store.statusNotice"
        class="flex items-center justify-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 text-amber-300 px-3 py-1.5 text-xs shrink-0"
      >
        <AlertTriangle class="w-4 h-4 shrink-0" />
        <span>{{ store.statusNotice }}</span>
      </div>

      <!-- Finalizing Spinner -->
      <div
        v-if="store.isTranslating && !hasOutput"
        class="flex-1 flex flex-col items-center justify-center gap-2 text-secondary-theme py-6"
      >
        <Loader2 class="w-8 h-8 animate-spin text-teal-400" />
        <span class="text-sm font-medium">Translating full sentence to Ilocano…</span>
      </div>

      <!-- Spacious Dual Full-Sentence Cards: English + Ilocano -->
      <div v-else-if="hasOutput" class="flex-1 flex flex-col justify-center gap-4">
        <!-- 1. Full Grammatical English Sentence -->
        <div
          class="flex-1 flex flex-col justify-center rounded-2xl border px-6 py-5 text-left transition"
          :class="hasPending ? 'border-amber-500/35 app-surface-2' : 'border-theme app-surface-2'"
        >
          <span class="text-[11px] font-bold uppercase tracking-[0.18em] text-secondary-theme mb-2">
            {{ hasPending ? 'ENGLISH TRANSLATION (LIVE)' : 'ENGLISH TRANSLATION' }}
          </span>
          <p class="font-bold text-primary-theme break-words" :class="sentenceFontClass">
            {{ displayEnglish }}
          </p>
        </div>

        <!-- 2. Full Grammatical Ilocano Translation -->
        <div
          class="flex-1 flex flex-col justify-center rounded-2xl border px-6 py-5 text-left transition"
          :class="
            hasPending
              ? 'border-teal-500/35 bg-teal-500/5'
              : 'border-teal-500/45 bg-teal-500/10'
          "
        >
          <div class="flex items-center gap-2 mb-2">
            <span class="text-[11px] font-bold uppercase tracking-[0.18em] text-teal-300">
              {{ hasPending ? 'ILOCANO TRANSLATION (LIVE PREVIEW)' : 'ILOCANO TRANSLATION' }}
            </span>
            <span
              v-if="store.isSpeaking"
              class="text-[11px] font-bold text-emerald-300 animate-pulse"
            >
              · Speaking…
            </span>
          </div>

          <p class="font-bold text-primary-theme break-words" :class="sentenceFontClass">
            {{ displayIlocano || '…' }}
          </p>
        </div>
      </div>

      <!-- Clean Ready State -->
      <div v-else class="flex-1 flex flex-col items-center justify-center text-center py-6">
        <div
          class="w-14 h-14 rounded-2xl flex items-center justify-center mb-3 border border-theme"
          style="background: var(--accent-soft); color: var(--accent-text)"
        >
          <Sparkles class="w-7 h-7" />
        </div>
        <p class="font-bold text-xl text-primary-theme">
          Ready for Sentence Signing
        </p>
        <p class="text-sm text-secondary-theme mt-1.5 max-w-md">
          Sign in front of the webcam — English and grammatical Ilocano translations appear here continuously, then speak aloud when you lower your hands.
        </p>
      </div>
    </div>

    <!-- Clean Single Primary Action: Speak Ilocano -->
    <div class="app-surface-2 border-t border-theme p-3.5 shrink-0">
      <button
        type="button"
        @click="handleSpeakIlocano"
        :disabled="!hasOutput && !store.isSpeaking"
        class="w-full h-12 px-5 flex items-center justify-center gap-2 rounded-xl font-bold text-base shadow-sm transition active:scale-[0.99] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
        :style="
          store.isSpeaking
            ? { backgroundColor: '#e11d48', color: '#ffffff' }
            : {
                backgroundColor: 'var(--accent-strong)',
                color: store.settings.theme === 'high-contrast' ? '#000000' : '#ffffff',
              }
        "
      >
        <Square v-if="store.isSpeaking" class="w-4 h-4 fill-current" />
        <Volume2 v-else class="w-5 h-5" />
        <span>
          {{
            store.isSpeaking
              ? 'Stop Ilocano Speech'
              : hasPending
                ? 'Finalize & Speak Ilocano'
                : store.settings.muted
                  ? 'Speak Ilocano (Muted)'
                  : 'Speak Ilocano'
          }}
        </span>
      </button>
    </div>
  </section>
</template>
