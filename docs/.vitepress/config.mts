import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, type DefaultTheme } from 'vitepress'
import { withMermaid } from 'vitepress-plugin-mermaid'
import texmath from 'markdown-it-texmath'
import katex from 'katex'

const docsRoot = fileURLToPath(new URL('..', import.meta.url))

function extractDocMeta(filePath: string, fallbackName: string): { title: string; order: number } {
  const raw = fs.readFileSync(filePath, 'utf-8')
  let title = ''
  let order = 9999

  // 1. 优先读取 YAML frontmatter 的 title 与 order
  const fmMatch = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/)
  let body = raw
  if (fmMatch) {
    body = raw.slice(fmMatch[0].length)
    const fm = fmMatch[1]
    const tMatch = fm.match(/^title:\s*(.+)$/m)
    if (tMatch) {
      title = tMatch[1].trim().replace(/^['"]|['"]$/g, '')
    }
    const oMatch = fm.match(/^order:\s*(-?\d+(?:\.\d+)?)\s*$/m)
    if (oMatch) {
      order = Number(oMatch[1])
    }
  }

  // 2. 若无 frontmatter title，取正文第一个一级标题（跳过代码块）
  if (!title) {
    let inFence = false
    for (const line of body.split(/\r?\n/)) {
      if (/^\s*(?:```|~~~)/.test(line)) {
        inFence = !inFence
        continue
      }
      if (!inFence) {
        const h1 = line.match(/^#\s+(.+)$/)
        if (h1) {
          title = h1[1].trim()
          break
        }
      }
    }
  }

  return { title: title || fallbackName, order }
}

interface ScanOptions {
  indexText?: string
  pinned?: string[]
  extraItems?: DefaultTheme.SidebarItem[]
}

function scanDocsDir(dirName: string, options: ScanOptions = {}): DefaultTheme.SidebarItem[] {
  const dirPath = path.join(docsRoot, dirName)
  const items: DefaultTheme.SidebarItem[] = []

  if (options.indexText && fs.existsSync(path.join(dirPath, 'index.md'))) {
    items.push({ text: options.indexText, link: `/${dirName}/` })
  }

  if (fs.existsSync(dirPath)) {
    const entries = fs.readdirSync(dirPath, { withFileTypes: true })
    const pinned = options.pinned ?? []

    // 扫描当前目录下的所有 .md 文件（跳过 index.md 及下划线/点开头文件）
    const mdDocs = entries
      .filter((e) => e.isFile() && e.name.endsWith('.md') && e.name !== 'index.md' && !e.name.startsWith('_') && !e.name.startsWith('.'))
      .map((e) => {
        const slug = e.name.slice(0, -3)
        const meta = extractDocMeta(path.join(dirPath, e.name), slug)
        return {
          slug,
          text: meta.title,
          order: meta.order,
          link: `/${dirName}/${slug}`
        }
      })
      .sort((a, b) => {
        const pa = pinned.indexOf(a.slug)
        const pb = pinned.indexOf(b.slug)
        if (pa !== -1 || pb !== -1) {
          if (pa === -1) return 1
          if (pb === -1) return -1
          return pa - pb
        }
        if (a.order !== b.order) return a.order - b.order
        return a.slug.localeCompare(b.slug, 'zh-CN', { numeric: true })
      })

    for (const d of mdDocs) {
      items.push({ text: d.text, link: d.link })
    }

    // 同时支持一层子目录自动收纳（如 docs/kernels/triton/*.md）
    const subDirs = entries
      .filter((e) => e.isDirectory() && !e.name.startsWith('_') && !e.name.startsWith('.'))
      .sort((a, b) => a.name.localeCompare(b.name, 'zh-CN', { numeric: true }))

    for (const sub of subDirs) {
      const subItems = scanDocsDir(`${dirName}/${sub.name}`)
      if (subItems.length > 0) {
        items.push({
          text: sub.name,
          collapsed: false,
          items: subItems
        })
      }
    }
  }

  if (options.extraItems?.length) {
    items.push(...options.extraItems)
  }

  return items
}

function renderKatex(expr: string, displayMode: boolean): string {
  const html = katex.renderToString(expr.trim(), {
    displayMode,
    throwOnError: false,
    strict: false
  })
  return `<span v-pre>${html}</span>`
}

function renderMathInHtmlBlock(html: string): string {
  // 跳过 <script> / <style> / <pre> / <code> / <svg> 内部，避免误伤代码或图示
  const segments = html.split(/(<(?:script|style|pre|code|svg)\b[^>]*>[\s\S]*?<\/(?:script|style|pre|code|svg)>)/gi)
  return segments
    .map((seg, idx) => {
      if (idx % 2 === 1) return seg
      return seg
        .replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => renderKatex(expr, true))
        .replace(/\\\[([\s\S]+?)\\\]/g, (_, expr) => renderKatex(expr, true))
        .replace(/\\\(([\s\S]+?)\\\)/g, (_, expr) => renderKatex(expr, false))
    })
    .join('')
}

export default withMermaid(
  defineConfig({
    lang: 'zh-CN',
    title: 'mantuoluozk',
    description: '大模型全栈推理优化、海光 DCU/HCU 微架构与 GPU 算子技术门户与学习笔记',
    base: '/',
    lastUpdated: true,
    cleanUrls: false,
    ignoreDeadLinks: [
      /\/quantization\/architecture\//
    ],
    markdown: {
      lineNumbers: false,
      config: (md) => {
        // 支持 $...$, $$...$$ 以及 \(...\), \[...\]
        md.use(texmath, {
          engine: katex,
          delimiters: ['dollars', 'brackets'],
          katexOptions: {
            throwOnError: false,
            strict: false
          }
        })

        // 为 texmath 输出包裹 v-pre，防止 LaTeX annotation 中的 {{ }} 触发 Vue 模板解析
        for (const ruleName of ['math_inline', 'math_block', 'math_block_eqno', 'math_inline_double']) {
          const orig = md.renderer.rules[ruleName]
          if (orig) {
            md.renderer.rules[ruleName] = (...args) => `<span v-pre>${orig(...args)}</span>`
          }
        }

        // 同时渲染 raw HTML 容器（如 formula-card / callout）内部的 $$...$$ 与 \(...\)
        md.core.ruler.push('katex_in_html', (state) => {
          for (const token of state.tokens) {
            if (token.type === 'html_block' && /(\$\$|\\\(|\\\[)/.test(token.content)) {
              token.content = renderMathInHtmlBlock(token.content)
            } else if (token.type === 'inline' && token.children) {
              for (const child of token.children) {
                if (child.type === 'html_inline' && /(\$\$|\\\(|\\\[)/.test(child.content)) {
                  child.content = renderMathInHtmlBlock(child.content)
                }
              }
            }
          }
        })
      }
    },
    mermaid: {
      theme: 'default',
      flowchart: {
        useMaxWidth: true,
        htmlLabels: true
      }
    },
    vite: {
      optimizeDeps: {
        include: ['mermaid']
      }
    },
    themeConfig: {
      siteTitle: 'mantuoluozk · 推理全栈笔记',
      outline: {
        level: [2, 4],
        label: '本页目录'
      },
      search: {
        provider: 'local',
        options: {
          translations: {
            button: {
              buttonText: '搜索全站笔记',
              buttonAriaLabel: '搜索全站笔记'
            },
            modal: {
              noResultsText: '未找到相关内容',
              resetButtonTitle: '清除查询条件',
              footer: {
                selectText: '选择',
                navigateText: '切换',
                closeText: '关闭'
              }
            }
          }
        }
      },
      nav: [
        { text: '首页', link: '/' },
        { text: '全栈推理优化', link: '/inference/glm53-w4a8-handbook' },
        { text: '模型量化', link: '/quantization/one-click-quant' },
        { text: '算子与微架构', link: '/kernels/' },
        { text: '框架与调优', link: '/frameworks/' },
        {
          text: '专题站与项目',
          items: [
            { text: 'DCU 微架构指南 ↗', link: 'https://mantuoluozk.github.io/dcu-microarch-guide/' },
            { text: 'KernelSwift Triton 算子 ↗', link: 'https://mantuoluozk.github.io/kernelswift-2026-triton-kernels/' },
            { text: 'Qwen3.8-27B on BW100 ↗', link: 'https://github.com/mantuoluozk/qwen38-27b-BW100' },
            { text: 'Persistent LSTM (HIP) ↗', link: 'https://github.com/mantuoluozk/persistent_lstm_hip' }
          ]
        }
      ],
      sidebar: [
        {
          text: '一、全栈推理优化实战',
          collapsed: false,
          items: scanDocsDir('inference', {
            pinned: ['glm53-w4a8-handbook']
          })
        },
        {
          text: '二、大模型量化专题',
          collapsed: false,
          items: scanDocsDir('quantization', {
            pinned: ['one-click-quant'],
            extraItems: [
              { text: '交互式模型量化架构图（独立全屏）', link: '/quantization/architecture/index.html', target: '_blank' }
            ]
          })
        },
        {
          text: '三、算子开发与微架构',
          collapsed: false,
          items: scanDocsDir('kernels', {
            indexText: '算子学习路线与目录',
            extraItems: [
              { text: 'DCU 微架构指南 ↗', link: 'https://mantuoluozk.github.io/dcu-microarch-guide/' },
              { text: 'KernelSwift Triton 算子实战 ↗', link: 'https://mantuoluozk.github.io/kernelswift-2026-triton-kernels/' }
            ]
          })
        },
        {
          text: '四、推理框架源码',
          collapsed: false,
          items: scanDocsDir('frameworks', {
            indexText: 'SGLang / vLLM 框架笔记'
          })
        },
        {
          text: '五、压测与性能调优',
          collapsed: false,
          items: scanDocsDir('tuning', {
            indexText: '压测与调优复盘'
          })
        }
      ],
      socialLinks: [
        { icon: 'github', link: 'https://github.com/mantuoluozk' }
      ],
      docFooter: {
        prev: '上一篇',
        next: '下一篇'
      },
      lastUpdated: {
        text: '最后更新'
      },
      footer: {
        message: '大模型全栈推理优化、DCU 微架构与 GPU 算子技术笔记 · 基于 VitePress 构建',
        copyright: 'Copyright © 2026 mantuoluozk'
      }
    }
  })
)
