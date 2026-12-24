# laya-server（laya-ad 独立维护分支）

- 基线来源：https://github.com/1Panel-dev/laya-server @ `19471b2d377ec29e85ac50ad65877f2937c5340b`（2026-10-10，Apache-2.0）
- **自本版本起完全独立维护，不跟随上游。** 上游 SHA 仅作出身记录。

## 本分支相对上游的改动

1. **Jev v3.3 Scan Wide**：本分支仅加载 [Laya 中文广告初筛模型](https://huggingface.co/x6nux/laya-ad/tree/v3.3) 的 `fp32`、`fp16`、`bf16` 权重。
   默认 `LAYA_MODEL_PRECISION=fp32`。每次只加载一种，统一按 FP32 计算。
   通过 `/v1/systemone` 显式请求 `laya-ad-v3.3`，支持完整上下文、动态 `instructions` 与 `criteria`、字形和读音特征。配置和示例见[服务手册](README.zh-CN.md)。
2. **版本校验**：只支持镜像内置 SHA-256 校验信息的版本。默认 `v3.3`，可显式设置 `LAYA_MODEL_VERSION=v3.2` 或 `v3.0` 并使用对应请求 ID。v3.1 已撤回，不再支持。升级时保留 `/data` 卷即可沿用数据库。

GitHub Actions 将 `linux/amd64` 镜像发布到 `ghcr.io/x6nux-oss/laya-ad`。推送到 `main` 发布
`latest` 和 `sha-<short>`，推送 `v*` Git 标签发布同名镜像标签。
