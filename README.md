# laya-ad v3.3 · Jev API 与 Docker

laya-ad 提供中文广告初筛 API 和 Web 管理界面。`linux/amd64` CPU 镜像默认使用 [Laya v3.3 Scan Wide](https://huggingface.co/x6nux/laya-ad/tree/v3.3) 和 `LAYA_MODEL_PRECISION=fp32`，也支持 `fp16`、`bf16`。每次启动只加载一种权重，校验 SHA-256 后统一按 FP32 计算。

```sh
docker pull ghcr.io/x6nux-oss/laya-ad:v3.3
```

使用 [中文部署指南](laya-server/README.zh-CN.md) 或 [English deployment guide](laya-server/README.md) 配置管理员、启动服务并验证推理。也可以使用 [Docker Compose](laya-server/compose.yaml) 部署。

v3.3 保留字形和读音特征，根据 `instructions` 与选项或等级 `criteria` 动态决策。对匹配的广告题，模型区分参考示例和发送者本人的证据。针对贴纸与联络资料的额外判断仅适用于去除参考示例后不超过 1,024 tokens、含正文且不走多人长历史分支的请求。

使用 `GET /v1/models` 查看可用模型。调用 `POST /v1/systemone` 时必须显式指定 `model`，默认部署使用 `"laya-ad-v3.3"`。通过 `state` 一次传入文本、XML 字符串或 JSON，上限 8192 tokens；问题与模板另有 8192 tokens 预算。按 `answers.is_ad.probabilities.ad`（不是 `confidence`）初筛（高危 ≥ 0.85，普通 ≥ 0.95），并结合威胁分复核；不要据此自动处罚。

FP32 在同一批 7,961 条历史回放中，85% / 95% 阈值的广告召回率为 99.19% / 99.16%，正常记录误报率为 4.04% / 3.80%。这些请求未触发联络分支。在另一次技术与联络合成盲验中，80 对样本各用两套指令，160 对中误报 22 / 18 条、漏报 4 / 8 条。正常资料仍可能被误判。这不是线上盲测，也不代表长文或自定义题目的效果。详见[模型说明](https://huggingface.co/x6nux/laya-ad/blob/v3.3/README.md)。

升级时请同步设置 `LAYA_IMAGE_TAG=v3.3`、`LAYA_MODEL_VERSION=v3.3` 及对应请求 ID。将旧 FP8、INT8、INT4 配置改为 `LAYA_MODEL_PRECISION=fp32`，移除 `LAYA_PRELOAD` 和全部 `LAYA_JEV_*` 设置，保留 `/data` 卷并重建容器。可显式设置 `LAYA_MODEL_VERSION=v3.2` 或 `v3.0` 并使用对应请求 ID，同样只支持三档浮点权重。v3.1 已撤回，不再支持。

推送到 `main` 时，GitHub Actions 构建并检查镜像，随后发布 `latest` 和 `sha-<七位提交号>`。推送 `v*` 版本标签时发布同名镜像标签。[发布工作流](.github/workflows/docker-release.yml)

[Apache License 2.0](laya-server/LICENSE) · [项目来源](laya-server/UPSTREAM.md)
