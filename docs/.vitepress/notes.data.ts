import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

export interface NoteItem {
  title: string
  url: string
  section: string
  sectionLabel: string
  date: string
  description: string
  order: number
}

export interface NotesData {
  recent: NoteItem[]
  bySection: Record<string, NoteItem[]>
  totalCount: number
}

const docsRoot = fileURLToPath(new URL('..', import.meta.url))
const repoRoot = path.resolve(docsRoot, '..')

const SECTION_LABELS: Record<string, string> = {
  microarch: '微架构',
  kernels: '算子开发',
  quantization: '模型量化',
  inference: '推理优化',
  frameworks: '推理框架',
  tuning: '压测调优'
}

function getGitDate(filePath: string): string {
  try {
    const rel = path.relative(repoRoot, filePath).replace(/\\/g, '/')
    const out = execFileSync('git', ['log', '-1', '--format=%cs', '--', rel], {
      cwd: repoRoot,
      encoding: 'utf-8',
      stdio: ['ignore', 'pipe', 'ignore']
    }).trim()
    if (/^\d{4}-\d{2}-\d{2}$/.test(out)) return out
  } catch {
    // ignore when git history unavailable
  }
  const stat = fs.statSync(filePath)
  return stat.mtime.toISOString().slice(0, 10)
}

function parseMeta(filePath: string, fallbackSlug: string) {
  const raw = fs.readFileSync(filePath, 'utf-8')
  let title = ''
  let date = ''
  let description = ''
  let order = 9999

  const fmMatch = raw.match(/^---\r?\n([\s\S]*?)\r?\n---/)
  let body = raw
  if (fmMatch) {
    body = raw.slice(fmMatch[0].length)
    const fm = fmMatch[1]
    const t = fm.match(/^title:\s*(.+)$/m)
    if (t) title = t[1].trim().replace(/^['"]|['"]$/g, '')
    const d = fm.match(/^date:\s*(.+)$/m)
    if (d) date = d[1].trim().replace(/^['"]|['"]$/g, '')
    const desc = fm.match(/^description:\s*(.+)$/m)
    if (desc) description = desc[1].trim().replace(/^['"]|['"]$/g, '')
    const o = fm.match(/^order:\s*(-?\d+(?:\.\d+)?)\s*$/m)
    if (o) order = Number(o[1])
  }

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

  if (!date) {
    date = getGitDate(filePath)
  }

  return {
    title: title || fallbackSlug,
    date,
    description,
    order
  }
}

function walkSection(section: string, subRel = ''): NoteItem[] {
  const fullDir = path.join(docsRoot, section, subRel)
  if (!fs.existsSync(fullDir)) return []

  const results: NoteItem[] = []
  const entries = fs.readdirSync(fullDir, { withFileTypes: true })
  for (const e of entries) {
    if (e.name.startsWith('.') || e.name.startsWith('_')) continue
    if (e.isDirectory()) {
      results.push(...walkSection(section, subRel ? `${subRel}/${e.name}` : e.name))
    } else if (e.isFile() && e.name.endsWith('.md') && e.name !== 'index.md') {
      const slug = e.name.slice(0, -3)
      const filePath = path.join(fullDir, e.name)
      const meta = parseMeta(filePath, slug)
      const relUrl = subRel ? `/${section}/${subRel}/${slug}.html` : `/${section}/${slug}.html`
      results.push({
        title: meta.title,
        url: relUrl,
        section,
        sectionLabel: SECTION_LABELS[section] || section,
        date: meta.date,
        description: meta.description,
        order: meta.order
      })
    }
  }
  return results
}

declare const data: NotesData
export { data }

export default {
  watch: ['../**/*.md'],
  load(): NotesData {
    const bySection: Record<string, NoteItem[]> = {}
    const all: NoteItem[] = []

    for (const sec of Object.keys(SECTION_LABELS)) {
      const items = walkSection(sec).sort((a, b) => {
        if (a.order !== b.order) return a.order - b.order
        if (a.date !== b.date) return b.date.localeCompare(a.date)
        return a.url.localeCompare(b.url, 'zh-CN', { numeric: true })
      })
      bySection[sec] = items
      all.push(...items)
    }

    const recent = [...all].sort((a, b) => {
      if (a.date !== b.date) return b.date.localeCompare(a.date)
      if (a.order !== b.order) return a.order - b.order
      return a.title.localeCompare(b.title, 'zh-CN')
    })

    return {
      recent: recent.slice(0, 12),
      bySection,
      totalCount: all.length
    }
  }
}
