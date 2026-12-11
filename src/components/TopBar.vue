<script setup>
import { Volume2, VolumeX, History } from 'lucide-vue-next'
import { useSignovaStore } from '../stores/signovaStore'

defineProps({
  historyOpen: {
    type: Boolean,
    default: false,
  },
})

defineEmits(['toggle-history'])

const store = useSignovaStore()
</script>

<template>
  <header class="app-surface border-b h-14 px-4 flex items-center justify-between gap-3 shrink-0 select-none">
    <!-- Brand -->
    <div class="flex items-center gap-2.5 min-w-0">
      <div
        class="w-9 h-9 rounded-xl flex items-center justify-center shrink-0 shadow-sm"
        style="background: linear-gradient(135deg, #0d9488 0%, #14b8a6 100%)"
      >
        <svg viewBox="0 0 28 28" class="w-5 h-5 text-white" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M9 14V7.5a1.25 1.25 0 0 1 2.5 0V12" />
          <path d="M11.5 11.5V6.5a1.25 1.25 0 0 1 2.5 0V12" />
          <path d="M14 12V8a1.25 1.25 0 0 1 2.5 0v6.5" />
          <path d="M9 13.5l-1.6-1.4a1.2 1.2 0 0 0-1.7 1.7l3.2 4.5A5 5 0 0 0 13 20.5h1a5 5 0 0 0 5-5V12" />
          <path d="M22 9.5a5 5 0 0 1 0 7" stroke-opacity="0.85" />
          <path d="M24.5 7.5a8 8 0 0 1 0 11" stroke-opacity="0.55" />
        </svg>
      </div>
      <div class="leading-tight truncate">
        <div class="flex items-center gap-2">
          <span class="font-bold tracking-wide text-primary-theme text-base">
            SIGNOVA
          </span>
          <span
            class="text-[10px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded-md border"
            style="background: var(--accent-soft); color: var(--accent-text); border-color: var(--accent)"
          >
            English + Ilocano TTS
          </span>
        </div>
      </div>
    </div>

    <!-- Minimal Upper-Right Controls: Mute + History Drawer Button -->
    <div class="flex items-center gap-2 shrink-0">
      <button
        type="button"
        @click="store.toggleMute"
        :title="store.settings.muted ? 'Unmute Ilocano Speech' : 'Mute Ilocano Speech'"
        class="flex items-center justify-center w-9 h-9 rounded-xl border border-theme app-surface-2 transition active:scale-95 cursor-pointer"
        :class="store.settings.muted ? 'text-rose-400 border-rose-500/40' : 'text-primary-theme'"
      >
        <VolumeX v-if="store.settings.muted" class="w-4 h-4" />
        <Volume2 v-else class="w-4 h-4" />
      </button>

      <button
        type="button"
        @click="$emit('toggle-history')"
        title="View Translation History"
        class="inline-flex items-center gap-1.5 h-9 px-3 rounded-xl border text-xs font-semibold transition active:scale-95 cursor-pointer"
        :class="
          historyOpen
            ? 'border-teal-500/60 bg-teal-500/20 text-teal-200'
            : 'border-theme app-surface-2 text-primary-theme hover:border-teal-500/40'
        "
      >
        <History class="w-4 h-4 text-teal-400" />
        <span>History</span>
        <span
          v-if="store.history.length > 0"
          class="text-[11px] font-bold px-1.5 py-0.2 rounded-full bg-teal-500/20 text-teal-300"
        >
          {{ store.history.length }}
        </span>
      </button>
    </div>
  </header>
</template>
