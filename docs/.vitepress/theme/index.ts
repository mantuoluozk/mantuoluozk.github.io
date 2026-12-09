import { defineComponent, h, nextTick, onMounted, onUnmounted, watch } from 'vue'
import DefaultTheme from 'vitepress/theme'
import { useData, useRoute } from 'vitepress'
import 'katex/dist/katex.min.css'
import './custom.css'
import HomeIndex from './HomeIndex.vue'
import SectionList from './SectionList.vue'

const ThemeLayout = defineComponent({
  name: 'InferNotesLayout',
  setup() {
    const route = useRoute()
    const { isDark } = useData()

    function syncIframeTheme(dark: boolean) {
      if (typeof window === 'undefined') return
      const iframe = document.getElementById('model-diagram') as HTMLIFrameElement | null
      if (!iframe) return
      const theme = dark ? 'dark' : 'light'
      try {
        iframe.contentWindow?.postMessage({ type: 'theme-change', theme }, window.location.origin)
      } catch {
        // ignore cross-origin or pre-load errors
      }
      try {
        const doc = iframe.contentDocument
        if (doc?.documentElement) {
          if (dark) doc.documentElement.dataset.theme = 'dark'
          else delete doc.documentElement.dataset.theme
        }
      } catch {
        // ignore
      }
    }

    function bindQuantPageInteractions() {
      if (typeof window === 'undefined') return

      const controls = document.getElementById('model-matrix-controls')
      const table = document.getElementById('model-matrix-table')
      const search = document.getElementById('model-matrix-search') as HTMLInputElement | null
      const countEl = document.getElementById('model-matrix-count')

      if (controls && table && controls.dataset.bound !== '1') {
        controls.dataset.bound = '1'
        const pills = Array.from(controls.querySelectorAll<HTMLButtonElement>('.filter-pill'))
        const rows = Array.from(table.querySelectorAll<HTMLTableRowElement>('tbody tr'))
        let activeTag = 'all'

        const applyFilter = () => {
          const kw = (search?.value || '').trim().toLowerCase()
          let visible = 0
          for (const row of rows) {
            const tags = (row.dataset.tags || '').split(/\s+/).filter(Boolean)
            const tagOk = activeTag === 'all' || tags.includes(activeTag)
            const kwOk = !kw || (row.textContent || '').toLowerCase().includes(kw)
            const show = tagOk && kwOk
            row.hidden = !show
            if (show) visible += 1
          }
          if (countEl) {
            countEl.textContent = `当前显示 ${visible} / ${rows.length} 组代表模型`
          }
        }

        for (const pill of pills) {
          pill.addEventListener('click', () => {
            activeTag = pill.dataset.filter || 'all'
            for (const p of pills) p.classList.toggle('is-active', p === pill)
            applyFilter()
          })
        }

        search?.addEventListener('input', applyFilter)
        applyFilter()
      }

      const iframe = document.getElementById('model-diagram') as HTMLIFrameElement | null
      if (iframe) {
        if (iframe.dataset.bound !== '1') {
          iframe.dataset.bound = '1'
          iframe.addEventListener('load', () => syncIframeTheme(isDark.value))
          if (isDark.value) {
            const cur = iframe.getAttribute('src') || './architecture/?embed=1'
            if (!cur.includes('theme=')) {
              iframe.setAttribute('src', `${cur}${cur.includes('?') ? '&' : '?'}theme=dark`)
            }
          }
        } else {
          syncIframeTheme(isDark.value)
        }
      }

      const diagramLinks = Array.from(document.querySelectorAll<HTMLAnchorElement>('a[data-diagram-model]'))
      for (const link of diagramLinks) {
        if (link.dataset.bound === '1') continue
        link.dataset.bound = '1'
        link.addEventListener('click', (e) => {
          const frame = document.getElementById('model-diagram') as HTMLIFrameElement | null
          if (!frame) return
          e.preventDefault()
          const targetUrl = new URL(link.getAttribute('href') || './architecture/', window.location.href)
          targetUrl.searchParams.set('embed', '1')
          targetUrl.searchParams.set('theme', isDark.value ? 'dark' : 'light')
          frame.src = targetUrl.toString()
          const anchor = document.getElementById('architecture') || frame
          anchor.scrollIntoView({ behavior: 'smooth', block: 'start' })
        })
      }
    }

    const onWindowMessage = (event: MessageEvent) => {
      if (event.origin !== window.location.origin) return
      if (event.data && event.data.type === 'diagram-size') {
        const frame = document.getElementById('model-diagram') as HTMLIFrameElement | null
        const hVal = Number(event.data.height)
        if (frame && Number.isFinite(hVal) && hVal > 200) {
          frame.style.height = `${Math.ceil(hVal) + 8}px`
        }
      }
    }

    onMounted(() => {
      window.addEventListener('message', onWindowMessage)
      nextTick(bindQuantPageInteractions)
    })

    onUnmounted(() => {
      window.removeEventListener('message', onWindowMessage)
    })

    watch(() => route.path, () => {
      nextTick(bindQuantPageInteractions)
    })

    watch(isDark, (dark) => {
      syncIframeTheme(dark)
    })

    return () => h(DefaultTheme.Layout)
  }
})

export default {
  extends: DefaultTheme,
  Layout: ThemeLayout,
  enhanceApp({ app }: { app: any }) {
    app.component('HomeIndex', HomeIndex)
    app.component('SectionList', SectionList)
  }
}
