<script setup>
import { Volume2, Trash2, Clock, CheckCircle2, X } from 'lucide-vue-next'
import { useSignovaStore } from '../stores/signovaStore'

defineProps({
  showClose: {
    type: Boolean,
    default: false,
  },
})

defineEmits(['close'])

const store = useSignovaStore()

function formatTime(iso) {
  try {
    return new Date(iso).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    })
  } catch {
    return ''
  }
}
</script>

<template>
  <section class="flex flex-col h-full min-h-0 app-surface border-l border-theme overflow-hidden shadow-2xl">
    <!-- Clean History Header -->
    <div class="flex items-center justify-between gap-2 px-4 py-3 border-b border-theme app-surface-2 shrink-0">
      <div class="flex items-center gap-2">
        <Clock class="w-4 h-4 text-teal-400" />
        <h2 class="text-xs font-bold uppercase tracking-wider text-primary-theme">
          Translation History
        </h2>
        <span
          v-if="store.history.length > 0"
          class="text-[11px] font-bold px-2 py-0.5 rounded-full bg-teal-500/15 text-teal-300"
        >
          {{ store.history.length }}
        </span>
      </div>

      <div class="flex items-center gap-1.5">
        <button
          type="button"
          @click="store.clearHistory"
          :disabled="store.history.length === 0"
          class="inline-flex items-center gap-1 h-7 px-2.5 rounded-lg border border-rose-500/35 bg-rose-500/10 text-rose-400 hover:bg-rose-500/20 text-[11px] font-semibold transition active:scale-95 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
        >
          <Trash2 class="w-3 h-3" />
          <span>Clear</span>
        </button>

        <button
          v-if="showClose"
          type="button"
          @click="$emit('close')"
          title="Close History"
          class="flex items-center justify-center w-7 h-7 rounded-lg border border-theme app-surface text-secondary-theme hover:text-primary-theme transition active:scale-95 cursor-pointer"
        >
          <X class="w-4 h-4" />
        </button>
      </div>
    </div>

    <!-- Scrollable History List -->
    <div class="flex-1 min-h-0 overflow-y-auto signova-scroll p-3.5 space-y-2.5">
      <div
        v-if="store.history.length === 0"
        class="h-full min-h-[160px] flex flex-col items-center justify-center text-center text-muted-theme text-xs px-4"
      >
        <p class="font-semibold text-secondary-theme text-sm">No translations yet</p>
        <p class="mt-1">Completed English &amp; Ilocano sentences appear here with 1-click Ilocano speech replay.</p>
      </div>

      <div
        v-for="item in store.history"
        :key="item.uid"
        class="flex items-center justify-between gap-3 rounded-xl border border-theme app-surface-2 px-3.5 py-3 hover:border-teal-500/40 transition"
      >
        <div class="min-w-0 flex-1">
          <div class="flex items-center gap-2">
            <span class="text-sm font-bold text-primary-theme break-words">
              {{ item.english }}
            </span>
            <span
              v-if="item.confidence"
              class="inline-flex items-center gap-0.5 text-[10px] font-mono text-emerald-400 shrink-0"
            >
              <CheckCircle2 class="w-3 h-3" />
              {{ Math.round(item.confidence * 100) }}%
            </span>
          </div>
          <div class="flex items-center gap-2 mt-1 text-xs">
            <span class="text-teal-400 font-semibold break-words">
              {{ item.ilocano }}
            </span>
          </div>
          <div class="flex items-center gap-2 mt-1 text-[10px] font-mono text-muted-theme">
            <span class="shrink-0">{{ formatTime(item.timestamp) }}</span>
          </div>
        </div>

        <button
          type="button"
          @click="store.speakText(item.ilocano, 'ilo')"
          title="Replay Ilocano Speech"
          class="shrink-0 w-9 h-9 rounded-xl border border-teal-500/35 bg-teal-500/10 hover:bg-teal-500/20 text-teal-300 flex items-center justify-center transition active:scale-95 cursor-pointer"
        >
          <Volume2 class="w-4 h-4" />
        </button>
      </div>
    </div>
  </section>
</template>
