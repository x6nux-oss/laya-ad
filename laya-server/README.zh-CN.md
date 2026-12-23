<a href="README.md">English</a> | 简体中文

<p align="center"><img src="frontend/public/laya-server-logo-black.png" alt="LAYA SERVER" width="120" /></p>

<h1 align="center">LAYA SERVER</h1>

<p align="center">
  <a href="https://github.com/x6nux-oss/laya-ad/releases"><img src="https://img.shields.io/github/v/release/x6nux-oss/laya-ad" alt="Release"></a>
  <a href="https://github.com/x6nux-oss/laya-ad/stargazers"><img src="https://img.shields.io/github/stars/x6nux-oss/laya-ad" alt="GitHub stars"></a>
  <a href="https://github.com/x6nux-oss/laya-ad/pkgs/container/laya-ad"><img src="https://img.shields.io/badge/image-GHCR-blue" alt="GHCR 镜像"></a>
  <a href="https://laya-ai.com/projects#project-1panel-dev-laya-server"><img src="https://laya-ai.com/badges/listed-on-laya-ai.svg" alt="Listed on laya-ai.com"></a>
</p>

LAYA SERVER 是 Laya 结构化决策模型的自托管 API 与 Web 界面，兼容 TypeSafe Jev API 格式。它将[上游 Laya](https://github.com/NandhaKishorM/laya) 的 System One 推理能力封装为独立服务，方便开发者在自己的应用中部署和使用。

## 快速开始

CPU 镜像发布到 GitHub Container Registry（GHCR），支持 `linux/amd64`。先在当前 shell 导出 `LAYA_ADMIN_PASSWORD`（至少 10 个字符），再运行 Docker。

```sh
docker run -d --name laya-server --platform linux/amd64 --init --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -v laya-data:/data \
  -e LAYA_ADMIN_USERNAME=admin \
  -e LAYA_ADMIN_PASSWORD \
  -e LAYA_HF_ENDPOINT=https://huggingface.co \
  -e LAYA_MODEL_VERSION=v3.2 \
  ghcr.io/x6nux-oss/laya-ad:v3.2
```

Docker 和 Compose 默认使用 `LAYA_MODEL_VERSION=v3.2` 和 `LAYA_MODEL_PRECISION=fp8`。每个容器只加载[六种权重精度](https://huggingface.co/x6nux/laya-ad/tree/v3.2)中的一种：`fp32`、`fp16`、`bf16`、`fp8`、`int8` 或 `int4`。已有 `.env` 或 Compose 配置会覆盖默认值。要切换到 FP8，请设置 `LAYA_MODEL_PRECISION=fp8` 并重新创建容器。服务只下载所选目录，每次启动校验 SHA-256。加载后将全部权重还原为 FP32 计算，文件更小不代表推理更快。设 `LAYA_HF_ENDPOINT=https://hf-mirror.com` 可切换镜像站。

v3.2 使用单一 Scan Wide 模型（`laya-scan-6`）。每次请求都处理完整 `state`、字形和读音特征以及全部问题，不选段、不截断，也不使用 v3.0 的题目或正文缓存。新旧模型判断可能不同，迁移前请复核。

### 部署设置

- **线程**：默认按容器可用 CPU 和配额限制 PyTorch 线程数，尊重已有的 `OMP_NUM_THREADS` 或 `MKL_NUM_THREADS`。可用正整数 `LAYA_CPU_THREADS` 手动覆盖，建议不要超过实际配额。
- **离线部署**：将所选精度的完整目录（含分词器和配置）挂载到 `LAYA_MODEL_DIR/<version>/<precision>/`，设置 `LAYA_AUTO_DOWNLOAD=0`。默认配置下将 `fp8/` 挂载至 `/data/models/ad-clf/v3.2/fp8/`。
- **升级**：v3.1 已撤回，不再支持。请同步更新镜像标签、模型版本和请求 ID。保留 `/data` 卷即可沿用数据库。移除 `LAYA_PRELOAD` 和全部 `LAYA_JEV_*` 设置，核对精度配置，再重新创建容器。服务不会自动回退到磁盘上的旧权重。
- **旧版 v3.0**：仅显式设置 `LAYA_MODEL_VERSION=v3.0` 时才使用 [v3.0-variants](https://huggingface.co/x6nux/laya-ad/tree/v3.0-variants)，此时请求的模型改为 `laya-ad-v3.0`。
- **CPU 缓存（仅 v3.0）**：每进程最多缓存 32 道题的编码，按 API 密钥隔离，Playground 单独使用。正文复用默认关闭（`LAYA_CPU_REUSE_STATE=0`），仅限可信部署设为 `1`。同一密钥可复用最近一条超过 1024 tokens 且 token 和字形边界均一致的正文。指纹和向量属于敏感数据（8K 时额外约 194 MiB），不缓存正文原文或答案，不落盘。每次成功使用后重新计时 60 秒，空闲时过期条目仍在内存，下次评分时清理。更换正文、密钥或使用 Playground 评分会清空或替换该条目。

访问 `http://127.0.0.1:8080` 登录，在 **API Keys** 页面创建密钥。完整密钥只显示一次，请将其导出为 `LAYA_API_KEY` 供下方示例使用。`/health/ready` 表示模型已通过校验并加载，实际推理请用下方请求验证。

使用 Docker Compose 时，在 `laya-server/` 将 `.env.example` 复制为 `.env`，设置管理员用户名，并在 `LAYA_ADMIN_PASSWORD` 和 `LAYA_ADMIN_PASSWORD_HASH` 中二选一，然后运行 `docker compose up -d`。用 `LAYA_IMAGE_TAG` 固定镜像标签。Compose 默认监听 `127.0.0.1:8080`。

若需远程访问，可在反向代理上配置 HTTPS 并转发到服务器的 `127.0.0.1:8080`。

## 调用 API

```sh
curl -fsS http://127.0.0.1:8080/v1/models -H "Authorization: Bearer $LAYA_API_KEY"
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H "Authorization: Bearer $LAYA_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"laya-ad-v3.2","state":{"message":{"text":"兼职刷单，日结返佣，私聊报名！"}},"questions":{"is_ad":{"type":"choice","instructions":"当前消息是否为广告或引流？","criteria":{"ad":"广告或招揽","clean":"正常交流"}},"severity":{"type":"score","instructions":"评估威胁程度","criteria":["无害","轻度推广","明显引流","诈骗、色情或恶意刷屏"]}}}'
```

`model` 必填，请使用 `GET /v1/models` 返回的模型 ID（v3.2 六种精度均为 `"laya-ad-v3.2"`）。完整上下文通过 `state` 一次传入，支持文本、XML 字符串、JSON 对象或数组，上限 8192 tokens。所有问题和模板另有合计 8192 tokens 的预算，超限返回 HTTP 400，不截断。模型根据 `instructions` 和 `criteria` 回答 `choice`、`noul`、`score` 问题。

成功响应包含 `answers`、`model` 和实际的 `usage` token 计数。以上虚构示例用 `answers.is_ad.probabilities.ad`（不是 `confidence`）初筛：高危用户 ≥ 0.85，普通用户 ≥ 0.95。`answers.severity.score` 是威胁等级的期望值（0–3）。这些值仅用于初筛和人工复核，服务不判断用户分群，不调用外部大模型，也不自动处罚。请在处置前复核。

## 镜像发布

推送到 `main` 后，GitHub Actions 发布 `latest` 和 `sha-<short>`。推送 `v*` Git 标签后发布同名镜像标签。工作流登录 GHCR 只需自带的 `GITHUB_TOKEN` 和 `packages: write` 权限。

手动发布时，用有包写权限的凭据登录 GHCR，再从 `laya-server/` 运行脚本。

```sh
docker login ghcr.io
cd laya-server
PUSH_LATEST=0 bash build_push.sh manual-test
```

示例只发布 `linux/amd64` 的 `ghcr.io/x6nux-oss/laya-ad:manual-test`。脚本默认标签为 `v3.2`，并会同时更新 `latest`，设置 `PUSH_LATEST=0` 可只推送指定标签。可用位置参数或 `TAG` 指定标签，用 `IMAGE` 和 `PLATFORM` 覆盖镜像地址与平台。

## 许可与反馈

本项目采用 [Apache License 2.0](LICENSE) 许可证。问题和建议请提交至 [GitHub Issues](https://github.com/x6nux-oss/laya-ad/issues)。

## 用量统计与存储

单次用量见响应中的 `usage`。`duration_ms` 只计推理及结果校验时间。SQLite 异步统计可能延迟，过载、存储故障或停机时可能丢失记录，不适合计费或严格配额。

密钥验证和撤销仍同步访问 SQLite。建议将 `/data` 放在低延迟的持久化存储上。批量限制与停机行为见[写入器](backend/server/usage_writer.py)和[回归测试](backend/tests/test_usage_writer.py)。
