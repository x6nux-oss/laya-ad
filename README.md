# laya-ad v3.0 · Jev API 与 Docker

laya-ad 提供中文广告初筛 API 和 Web 管理界面。`linux/amd64` CPU 镜像支持 [Laya v3.0 六种权重精度](https://huggingface.co/x6nux/laya-ad/tree/v3.0-variants)：`fp32`、`fp16`、`bf16`、`fp8`、`int8`、`int4`。从镜像 `v3.0.1` 起默认 `LAYA_MODEL_PRECISION=fp8`，已有环境变量优先。每次启动只加载一种，校验 SHA-256 后还原为 FP32 计算，文件更小不代表推理更快。

```sh
docker pull ghcr.io/x6nux-oss/laya-ad:v3.0.1
```

使用 [中文部署指南](laya-server/README.zh-CN.md) 或 [English deployment guide](laya-server/README.md) 配置管理员、启动服务并验证推理。也可以使用 [Docker Compose](laya-server/compose.yaml) 部署。

使用 `GET /v1/models` 查看可用模型。调用 `POST /v1/systemone` 时必须显式指定 `model: "laya-ad-v3.0"`。通过 `state` 一次传入文本、XML 字符串或 JSON。建议根据广告概率和威胁分复核，不要仅凭一次判断封禁用户。

升级时保留 `/data` 卷即可沿用数据库，请移除 `LAYA_PRELOAD` 和全部 `LAYA_JEV_*` 设置。容器仅支持内置校验信息的已发布版本，当前为 `v3.0`。使用后续版本前需更新镜像。

推送到 `main` 时，GitHub Actions 构建并检查镜像，随后发布 `latest` 和 `sha-<七位提交号>`。推送 `v*` 版本标签时发布同名镜像标签。[发布工作流](.github/workflows/docker-release.yml)

[Apache License 2.0](laya-server/LICENSE) · [项目来源](laya-server/UPSTREAM.md)
