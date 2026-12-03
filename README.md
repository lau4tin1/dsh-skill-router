# dsh-skill-router

一个给 DeepSeek Harness（DSH）用的技能路由插件：把技能的 `name + description + whenToUse` 做语义向量化，用户任务进来时自动匹配最相关的技能，并把技能正文直接注入提示词，不需要模型多跑一轮来加载技能。

## 特性

- 本地 embedding（transformers.js + ONNX），中英文跨语言匹配。
- 只注入明显相关的技能，避免误匹配污染上下文。
- 技能变更自动增量更新索引，重启后不重复嵌入。
- 兼容 DSH `0.1.5-rc.2` ~ `0.2.2-rc.5`。

## 环境要求

- Node `>= 24.9.0`
- dsh `>= 0.1.5-rc.2`（最新 `0.2.2-rc.5`）
- pnpm（安装插件时用到）

## 安装

```sh
npm install -g pnpm      # 如果还没有 pnpm
dsh plugin --profile web add dsh-skill-router
```

`web` 可换成你的 profile 名。

如果安装时提示 `ERR_PNPM_IGNORED_BUILDS`，打开 `~/.dsh/profiles/<name>/pnpm-workspace.yaml`，把 `allowBuilds` 里的项改成 `true` 后重跑安装命令。

## 使用

装好后无需额外配置即可工作。首次真正跑任务时会自动下载 embedding 模型（默认 `Xenova/bge-m3`，约 543MB）到 `~/.dsh/skill-router/models`，之后完全离线。

默认配置：

```yaml
enabled: true
embedding:
  model: Xenova/bge-m3
  dtype: q8
cacheDir: ~/.dsh/skill-router
rule: largest-gap
minScore: 0.2
ratioThreshold: 0.75
maxSkills: 4
```

随插件一起挂载的 `cordis.patch.yml` 已启用 z-score 门控：`minScore: 0.05`、`zThreshold: 2.5`。要修改配置，在 profile 的 `cordis.patch.yml` 里按插件 id `skill-router` 覆盖即可。

主要配置项：

- `embedding.model`：Hugging Face ONNX embedding 模型，默认 `Xenova/bge-m3`（中英多语言）。
- `embedding.dtype`：`q8`（默认）或 `fp32`。
- `rule`：`largest-gap`（默认）或 `ratio-to-max`；设置 `zThreshold` 后改用 z-score 门控。
- `minScore` / `ratioThreshold` / `maxSkills`：相关分下限、比例阈值、注入数量上限。

国内网络下载模型时，可设环境变量 `HF_ENDPOINT=https://hf-mirror.com` 走镜像。

## 开发

```sh
npm install
npm run typecheck   # 针对 DSH 0.2.2-rc.5 类型检查
npm run build       # 生成 lib/index.js
node demo\e2e.ts    # 用 .agents/skills 跑路由用例（首次下载模型）
```

设计细节见 [DESIGN.md](DESIGN.md)。
