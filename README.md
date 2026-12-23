# laya-ad v3.2 · Jev API 与 Docker

laya-ad 提供中文广告初筛 API 和 Web 管理界面。`linux/amd64` CPU 镜像支持 [Laya v3.2 Scan Wide 六种权重精度](https://huggingface.co/x6nux/laya-ad/tree/v3.2)：`fp32`、`fp16`、`bf16`、`fp8`、`int8`、`int4`。默认 `LAYA_MODEL_VERSION=v3.2` 和 `LAYA_MODEL_PRECISION=fp8`，已有环境变量优先。每次启动只加载一种，校验 SHA-256 后将加载的全部权重还原为 FP32 计算，文件更小不代表推理更快。

```sh
docker pull ghcr.io/x6nux-oss/laya-ad:v3.2
```

使用 [中文部署指南](laya-server/README.zh-CN.md) 或 [English deployment guide](laya-server/README.md) 配置管理员、启动服务并验证推理。也可以使用 [Docker Compose](laya-server/compose.yaml) 部署。

v3.2 通过单一 Scan Wide 模型（`laya-scan-6`）处理完整 `state`，根据 `instructions` 与选项或等级 `criteria` 动态决策，保留字形和读音特征。不选段、不截断，也不复用 v3.0 的题目或正文缓存。

使用 `GET /v1/models` 查看可用模型。调用 `POST /v1/systemone` 时必须显式指定 `model`，默认部署使用 `"laya-ad-v3.2"`。通过 `state` 一次传入文本、XML 字符串或 JSON，上限 8192 tokens；问题与模板另有 8192 tokens 预算。按 `answers.is_ad.probabilities.ad`（不是 `confidence`）初筛（高危 ≥ 0.85，普通 ≥ 0.95），并结合威胁分复核；不要据此自动处罚。

默认 FP8 在 7,961 条短历史回放中，两个阈值的广告召回率为 99.21% / 99.16%，正常记录误报率为 6.92% / 6.47%。这不是线上盲测，也不代表长文或自定义题目的效果。近 8K 的合成对照、分精度结果和适用范围见[模型说明](https://huggingface.co/x6nux/laya-ad/blob/v3.2/README.md)。

v3.1 已撤回，不再支持。升级时请同步更新镜像标签、模型版本和请求 ID，移除 `LAYA_PRELOAD` 和全部 `LAYA_JEV_*` 设置，保留 `/data` 卷即可沿用数据库。仅显式设置 `LAYA_MODEL_VERSION=v3.0` 时才使用 [v3.0-variants](https://huggingface.co/x6nux/laya-ad/tree/v3.0-variants)，此时请求 `laya-ad-v3.0`。

推送到 `main` 时，GitHub Actions 构建并检查镜像，随后发布 `latest` 和 `sha-<七位提交号>`。推送 `v*` 版本标签时发布同名镜像标签。[发布工作流](.github/workflows/docker-release.yml)

[Apache License 2.0](laya-server/LICENSE) · [项目来源](laya-server/UPSTREAM.md)
