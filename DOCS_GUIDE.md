# 站点维护说明

## 零配置新增一篇笔记

直接把 `.md` 文件放入对应目录即可，**无需修改 `config.mts` 或首页**——构建时会自动更新首页「最近更新」、对应「全栈知识脉络」列表、左侧边栏以及全站中文搜索：

- `docs/microarch/` — 01 硬件微架构（补充短文；完整体系书维护在独立仓库 `dcu-microarch-guide`）
- `docs/kernels/` — 02 算子开发（Triton / HIP）
- `docs/quantization/` — 03 模型量化
- `docs/inference/` — 04 推理优化实战
- `docs/frameworks/` — 05 推理框架源码（SGLang / vLLM）
- `docs/tuning/` — 06 压测与性能调优

### 推荐文章头（Frontmatter，可选）

```markdown
---
title: 文章标题
date: 2026-12-10
description: 一句话简介，展示在首页和分类目录列表下方。
---
```

不写 frontmatter 也可以：标题自动读取正文第一个 `# 一级标题`（或文件名），日期自动读取最后一次 git 提交日期。

### 图片、公式与流程图

- 图片放进 `docs/public/images/xxx.png`，正文写 `![说明](/images/xxx.png)`。
- 数学公式支持 `$...$`、`$$...$$`、`\(...\)`、`\[...\]`（本地 KaTeX 渲染，无外链 CDN）。
- 流程图直接写 ```` ```mermaid ```` 代码块。

## 本地预览与上线

```bash
npm run docs:dev     # 本地预览 http://localhost:5173/
npm run docs:build   # 本地检查生产构建
```

推送 `main` 分支（或在 GitHub 网页上传 `.md` 提交）后，GitHub Actions 约 1 分钟自动部署上线。
