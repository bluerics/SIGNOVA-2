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
      <img
        src="/signova-logo.png"
        alt="SIGNOVA Logo"
        class="w-10 h-10 rounded-xl object-contain shrink-0 shadow-sm"
      />
      <div class="leading-tight min-w-0 truncate">
        <span class="font-bold tracking-wide text-primary-theme text-sm sm:text-base truncate block">
          SIGNOVA: <span class="font-semibold text-secondary-theme">An AI system for translating ASL into spoken Ilocano</span>
        </span>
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
