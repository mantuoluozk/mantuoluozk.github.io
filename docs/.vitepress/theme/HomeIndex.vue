<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { data as notes } from '../notes.data'

interface ExternalEntry {
  title: string
  href: string
  note: string
  external?: boolean
}

interface TrackDef {
  num: string
  title: string
  subtitle: string
  dirLink: string
  sections: string[]
  extras: ExternalEntry[]
}

const tracks: TrackDef[] = [
  {
    num: '01',
    title: '硬件微架构',
    subtitle: '计算单元、访存层次、Warp 调度与性能建模',
    dirLink: 'https://mantuoluozk.github.io/dcu-microarch-guide/',
    sections: ['microarch'],
    extras: [
      {
        title: 'DCU 微架构指南',
        href: 'https://mantuoluozk.github.io/dcu-microarch-guide/',
        note: '独立专题站与 HIP 微基准实验',
        external: true
      }
    ]
  },
  {
    num: '02',
    title: '算子开发',
    subtitle: 'Triton 融合算子与 HIP C++ 底层内核实现',
    dirLink: '/kernels/',
    sections: ['kernels'],
    extras: [
      {
        title: 'KernelSwift Triton 算子实战',
        href: 'https://mantuoluozk.github.io/kernelswift-2026-triton-kernels/',
        note: 'Triton 竞赛算子与融合实践',
        external: true
      },
      {
        title: 'Persistent LSTM (HIP)',
        href: 'https://github.com/mantuoluozk/persistent_lstm_hip',
        note: 'HIP 持久化算子源码',
        external: true
      }
    ]
  },
  {
    num: '03',
    title: '模型量化',
    subtitle: '低比特数值格式、打包契约、混合精度选层与误差分析',
    dirLink: '/quantization/',
    sections: ['quantization'],
    extras: [
      {
        title: '模型架构与量化路径交互图',
        href: '/quantization/architecture/index.html',
        note: '7 大模型族 20 变体，支持 CLI 开关模拟',
        external: true
      }
    ]
  },
  {
    num: '04',
    title: '推理优化与框架源码',
    subtitle: 'PD 分离、投机解码、并行通信与 SGLang / vLLM 执行链路',
    dirLink: '/inference/',
    sections: ['inference', 'frameworks'],
    extras: [
      {
        title: 'SGLang / vLLM 框架笔记目录',
        href: '/frameworks/',
        note: '调度器、Radix Cache 与并行通信路线',
        external: false
      }
    ]
  },
  {
    num: '05',
    title: '压测与性能调优',
    subtitle: 'Profiler 定位、显存账本与端到端吞吐复测',
    dirLink: '/tuning/',
    sections: ['tuning'],
    extras: [
      {
        title: 'Qwen3.8-27B on BW100 推理复测',
        href: 'https://github.com/mantuoluozk/qwen38-27b-BW100',
        note: 'INT8 TP2，单卡 348.89 output tok/s',
        external: true
      }
    ]
  }
]

const resolvedTracks = computed(() =>
  tracks.map((t) => {
    const items = t.sections.flatMap((sec) => notes.bySection[sec] || [])
    return {
      ...t,
      items
    }
  })
)
</script>

<template>
  <main class="study-home">
    <header class="study-masthead">
      <h1>mantuoluozk</h1>
      <p class="study-tagline">
        大模型推理工程长期笔记。记录从硬件微架构、Triton / HIP 算子、低比特量化到推理框架与端到端性能调优的工程实践。
      </p>
      <nav class="study-links" aria-label="快捷入口">
        <a :href="withBase('/projects.html')">项目与开源贡献</a>
        <a href="https://mantuoluozk.github.io/dcu-microarch-guide/" target="_blank" rel="noopener noreferrer">DCU 微架构指南</a>
        <a href="https://github.com/mantuoluozk" target="_blank" rel="noopener noreferrer">GitHub</a>
      </nav>
    </header>

    <section class="study-section" aria-labelledby="recent-heading">
      <div class="study-section-head">
        <h2 id="recent-heading">最近更新</h2>
        <span class="study-count">共收录 {{ notes.totalCount }} 篇长文</span>
      </div>

      <ol class="recent-list">
        <li v-for="item in notes.recent" :key="item.url" class="recent-item">
          <div class="recent-row">
            <time class="recent-date" :datetime="item.date">{{ item.date }}</time>
            <span class="recent-tag">{{ item.sectionLabel }}</span>
            <a class="recent-title" :href="withBase(item.url)">{{ item.title }}</a>
          </div>
          <p v-if="item.description" class="recent-desc">{{ item.description }}</p>
        </li>
      </ol>
    </section>

    <section class="study-section" aria-labelledby="stack-heading">
      <div class="study-section-head">
        <h2 id="stack-heading">全栈知识脉络</h2>
        <span class="study-count">自底向上，按目录自动收录</span>
      </div>

      <div class="stack-list">
        <article v-for="track in resolvedTracks" :key="track.num" class="stack-row">
          <div class="stack-meta">
            <span class="stack-num">{{ track.num }}</span>
            <div>
              <h3 class="stack-title">
                <a
                  v-if="track.dirLink.startsWith('http')"
                  :href="track.dirLink"
                  target="_blank"
                  rel="noopener noreferrer"
                >{{ track.title }}</a>
                <a v-else :href="withBase(track.dirLink)">{{ track.title }}</a>
              </h3>
              <p class="stack-sub">{{ track.subtitle }}</p>
            </div>
          </div>

          <ul class="stack-entries">
            <li v-for="doc in track.items" :key="doc.url" class="stack-entry">
              <a class="stack-entry-link" :href="withBase(doc.url)">{{ doc.title }}</a>
              <time class="stack-entry-date" :datetime="doc.date">{{ doc.date }}</time>
            </li>
            <li v-for="ext in track.extras" :key="ext.href" class="stack-entry is-ref">
              <a
                v-if="ext.external"
                class="stack-entry-link"
                :href="ext.href.startsWith('http') ? ext.href : withBase(ext.href)"
                target="_blank"
                rel="noopener noreferrer"
              >{{ ext.title }}</a>
              <a v-else class="stack-entry-link" :href="withBase(ext.href)">{{ ext.title }}</a>
              <span class="stack-entry-note">{{ ext.note }}</span>
            </li>
          </ul>
        </article>
      </div>
    </section>
  </main>
</template>
