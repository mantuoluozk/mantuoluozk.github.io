# mantuoluozk.github.io · AI 推理与 GPU/DCU 性能工程个人总站

在线访问：<https://mantuoluozk.github.io/>

本仓库既是个人技术门户主页，也是统一维护的全栈推理学习笔记库（已整合 GLM-5.3 W4A8 优化手册与海光 `one-click-quant` 量化笔记，并聚合跳转 `dcu-microarch-guide`、`KernelSwift` 等独立项目）。

## 目录结构

```text
mantuoluozk.github.io/
├── .github/workflows/deploy.yml   # 推送 main 分支自动构建并发布到 GitHub Pages
└── docs/
    ├── .vitepress/
    │   ├── config.mts             # 导航栏、目录自动扫描侧边栏、KaTeX 与 Mermaid 配置
    │   └── theme/                 # 自定义样式与量化笔记交互增强
    ├── index.md                   # 个人技术门户 + 全站目录首页
    ├── inference/                 # 一、全栈推理优化实战（放入 .md 自动入侧边栏）
    ├── quantization/              # 二、大模型量化专题（放入 .md 自动入侧边栏）
    ├── kernels/                   # 三、算子开发与微架构（放入 .md 自动入侧边栏）
    ├── frameworks/                # 四、推理框架源码（放入 .md 自动入侧边栏）
    ├── tuning/                    # 五、压测与性能调优（放入 .md 自动入侧边栏）
    └── public/                    # 静态资源（图片放 images/，以及交互式量化架构图）
```

## 以后如何新增一篇笔记？（零配置，无需修改 `config.mts`）

1. 直接把写好的 `.md` 文件放进 `docs/inference/`、`docs/quantization/`、`docs/kernels/`、`docs/frameworks/` 或 `docs/tuning/` 中的任意目录（也支持在里面再建一层子目录）。
   - 侧边栏标题自动读取 YAML frontmatter 里的 `title:`，没有则自动取文章第一个 `# 标题`，再没有则取文件名。
   - 如需手动控制排序，可在文件开头加 `order: 10`，或直接按 `01-xxx.md`、`02-xxx.md` 命名。
   - 原生支持 **Mermaid 流程图**、**`$...$` / `$$...$$` / `\(...\)` KaTeX 公式**；截图放到 `docs/public/images/xxx.png` 后在正文写 `![说明](/images/xxx.png)`。
2. 本地 `git add . && git commit -m "docs: add note" && git push`（或直接在 GitHub 网页点 **Add file → Upload files** 拖进去提交），约 1 分钟后自动构建上线并加入全站搜索。
