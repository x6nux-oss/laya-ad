# laya-ad Docker

laya-ad 提供中文广告识别 API 和 Web 管理界面，兼容 Jev `/v1/systemone`。镜像面向 `linux/amd64` 的 CPU 服务器。首次启动时会从 Hugging Face 下载所选模型，并缓存在 `/data` 卷。

```sh
docker pull ghcr.io/x6nux-oss/laya-ad:latest
```

使用 [中文部署指南](laya-server/README.zh-CN.md) 或 [English deployment guide](laya-server/README.md) 配置管理员、启动服务并验证推理。也可以使用 [Docker Compose](laya-server/compose.yaml) 部署。

推送到 `main` 时，GitHub Actions 构建并检查镜像，随后发布 `latest` 和 `sha-<七位提交号>`。推送 `v*` 版本标签时发布同名镜像标签。[发布工作流](.github/workflows/docker-release.yml)

[Apache License 2.0](laya-server/LICENSE) · [项目来源](laya-server/UPSTREAM.md)
