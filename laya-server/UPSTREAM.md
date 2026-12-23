# laya-server（laya-ad 独立维护分支）

- 基线来源：https://github.com/1Panel-dev/laya-server @ `19471b2d377ec29e85ac50ad65877f2937c5340b`（2026-10-10，Apache-2.0）
- **自本版本起完全独立维护，不跟随上游。** 上游 SHA 仅作出身记录。

## 本分支相对上游的改动

1. **Jev v3.2 Scan Wide**：[Laya 中文广告初筛模型](https://huggingface.co/x6nux/laya-ad/tree/v3.2)提供 `fp32`、`fp16`、`bf16`、`fp8`、`int8`、`int4` 六种权重精度。
   默认 `LAYA_MODEL_PRECISION=fp8`。每次只加载一种，加载后全部还原为 FP32 计算，不保证推理加速。
   通过 `/v1/systemone` 显式请求 `laya-ad-v3.2`，支持完整上下文、动态 `instructions` 与 `criteria`、字形和读音特征；CPU 推理不做选段或截断。配置和示例见[服务手册](README.zh-CN.md)。
2. **版本校验**：只支持镜像内置 SHA-256 校验信息的已发布版本，当前默认为 `v3.2`；显式 `LAYA_MODEL_VERSION=v3.0` 仍使用 `v3.0-variants`。v3.1 已撤回，不再支持。升级时保留 `/data` 卷即可沿用数据库。使用新模型版本前需更新镜像。

GitHub Actions 将 `linux/amd64` 镜像发布到 `ghcr.io/x6nux-oss/laya-ad`。推送到 `main` 发布
`latest` 和 `sha-<short>`，推送 `v*` Git 标签发布同名镜像标签。
