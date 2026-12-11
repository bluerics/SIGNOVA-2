<script setup>
import { onMounted, ref } from 'vue'
import TopBar from './components/TopBar.vue'
import CameraSensor from './components/CameraSensor.vue'
import TranslationPanel from './components/TranslationPanel.vue'
import HistoryView from './components/HistoryView.vue'
import { useSignovaStore } from './stores/signovaStore'

const store = useSignovaStore()
const historyOpen = ref(false)

onMounted(() => {
  store.initPipeline()
})
</script>

<template>
  <div
    class="h-screen w-full flex flex-col overflow-hidden relative"
    style="background-color: var(--bg-app)"
  >
    <TopBar
      :history-open="historyOpen"
      @toggle-history="historyOpen = !historyOpen"
    />

    <!-- Clean 2-Column Workspace: Live Webcam (Left, 5 cols) + Wide Full-Height Translation (Right, 7 cols) -->
    <main class="flex-1 min-h-0 p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-12 gap-3 sm:gap-4 overflow-y-auto lg:overflow-hidden">
      <div class="lg:col-span-5 min-h-[340px] lg:min-h-0 flex flex-col">
        <CameraSensor class="flex-1" />
      </div>

      <div class="lg:col-span-7 min-h-[300px] lg:min-h-0 flex flex-col">
        <TranslationPanel class="flex-1" />
      </div>
    </main>

    <!-- Upper-Right Slide-Over History Drawer -->
    <div
      v-if="historyOpen"
      class="fixed inset-0 z-50 flex justify-end"
    >
      <div
        class="absolute inset-0 bg-black/55 backdrop-blur-[2px]"
        @click="historyOpen = false"
      ></div>
      <aside class="relative z-10 w-full max-w-md h-full">
        <HistoryView :show-close="true" @close="historyOpen = false" />
      </aside>
    </div>
  </div>
</template>
