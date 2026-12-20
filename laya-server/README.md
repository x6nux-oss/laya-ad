English | <a href="README.zh-CN.md">简体中文</a>

<p align="center"><img src="frontend/public/laya-server-logo-black.png" alt="LAYA SERVER" width="120" /></p>

<h1 align="center">LAYA SERVER</h1>

<p align="center">
  <a href="https://github.com/x6nux-oss/laya-ad/releases"><img src="https://img.shields.io/github/v/release/x6nux-oss/laya-ad" alt="Release"></a>
  <a href="https://github.com/x6nux-oss/laya-ad/stargazers"><img src="https://img.shields.io/github/stars/x6nux-oss/laya-ad" alt="GitHub stars"></a>
  <a href="https://github.com/x6nux-oss/laya-ad/pkgs/container/laya-ad"><img src="https://img.shields.io/badge/image-GHCR-blue" alt="GHCR image"></a>
  <a href="https://laya-ai.com/projects#project-1panel-dev-laya-server"><img src="https://laya-ai.com/badges/listed-on-laya-ai.svg" alt="Listed on laya-ai.com"></a>
</p>

LAYA SERVER is a self-hosted API and web interface for Laya's structured decision models, compatible with the TypeSafe Jev API format. It packages the System One inference capabilities of [upstream Laya](https://github.com/NandhaKishorM/laya) as a standalone service, making them easier to deploy and use in your applications.

## Quick Start

The CPU image is published on GitHub Container Registry (GHCR) for `linux/amd64`. Export `LAYA_ADMIN_PASSWORD` with at least 10 characters in your shell before running Docker.

```sh
docker run -d --name laya-server --platform linux/amd64 --init --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -v laya-data:/data \
  -e LAYA_ADMIN_USERNAME=admin \
  -e LAYA_ADMIN_PASSWORD \
  -e LAYA_HF_ENDPOINT=https://huggingface.co \
  -e LAYA_MODEL_VERSION=v3.0 \
  ghcr.io/x6nux-oss/laya-ad:v3.0.1
```

Starting with image `v3.0.1`, Docker and Compose default to `LAYA_MODEL_VERSION=v3.0` and `LAYA_MODEL_PRECISION=fp8`. Each container loads one of [six weight formats](https://huggingface.co/x6nux/laya-ad/tree/v3.0-variants): `fp32`, `fp16`, `bf16`, `fp8`, `int8` or `int4`. Existing `.env` or Compose settings override the default. To switch to FP8, set `LAYA_MODEL_PRECISION=fp8` and recreate the container. The service downloads only the selected directory, verifies SHA-256 hashes at startup and restores the weights to FP32 for inference. Smaller files do not guarantee faster inference. Set `LAYA_HF_ENDPOINT=https://hf-mirror.com` to use a mirror.

- **Offline:** mount the selected directory, including its tokenizer and configuration, at `LAYA_MODEL_DIR/v3.0/<precision>/` and set `LAYA_AUTO_DOWNLOAD=0`. With the defaults, mount `fp8/` at `/data/models/ad-clf/v3.0/fp8/`.
- **Upgrades:** keep `/data` to reuse the database. Remove `LAYA_PRELOAD` and all `LAYA_JEV_*` settings. The image supports only releases with built-in verification hashes, currently `v3.0`. Update the image before selecting a newer release.

Sign in at `http://127.0.0.1:8080` and create a key on the **API Keys** page. The full key is shown only once. Export it as `LAYA_API_KEY` for the example below. `/health/ready` indicates that the model passed verification and loaded. Use the example request to check inference.

For Docker Compose, copy `.env.example` to `.env` in `laya-server/`, set the administrator username and exactly one of `LAYA_ADMIN_PASSWORD` or `LAYA_ADMIN_PASSWORD_HASH`, then run `docker compose up -d`. Set `LAYA_IMAGE_TAG` to pin the image. Compose binds to `127.0.0.1:8080` by default.

For remote access, configure HTTPS on a reverse proxy and forward requests to `127.0.0.1:8080` on the server.

## Call the API

```sh
curl -fsS http://127.0.0.1:8080/v1/models -H "Authorization: Bearer $LAYA_API_KEY"
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H "Authorization: Bearer $LAYA_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"laya-ad-v3.0","state":{"message":{"text":"兼职刷单，日结返佣，私聊报名！"}},"questions":{"is_ad":{"type":"choice","instructions":"当前消息是否为广告或引流？","criteria":{"ad":"广告或招揽","clean":"正常交流"}},"severity":{"type":"score","instructions":"评估威胁程度","criteria":["无害","轻度推广","明显引流","诈骗、色情或恶意刷屏"]}}}'
```

The `model` field is required and must be `"laya-ad-v3.0"` for all six formats. Send the full `state` once as text, an XML string, a JSON object or an array (up to 8192 tokens). All questions and templates share a separate 8192 tokens. Over-limit requests return HTTP 400 instead of being truncated. The model uses `instructions` and `criteria` for `choice`, `noul` and `score` questions.

Successful responses include `answers`, `model`, and token counts in `usage`. For the synthetic example above, compare `answers.is_ad.probabilities.ad` (not `confidence`) against your review threshold: ≥ 0.85 for high-risk users or ≥ 0.95 for regular users. `answers.severity.score` is the expected level (0–3). The service does not assign risk groups, call a second model or ban users. Review flagged messages before taking action.

## Image publishing

GitHub Actions publishes `latest` and `sha-<short>` for pushes to `main`. A push of a `v*` Git tag publishes an image with the same tag. The job's built-in `GITHUB_TOKEN` with `packages: write` is the only credential the workflow needs.

To publish manually, sign in to GHCR with credentials that can write the package, then run the script from `laya-server/`.

```sh
docker login ghcr.io
cd laya-server
PUSH_LATEST=0 bash build_push.sh manual-test
```

This example publishes only `ghcr.io/x6nux-oss/laya-ad:manual-test` for `linux/amd64`. The script defaults to `v3.0.1` and also updates `latest` unless you set `PUSH_LATEST=0`. Use a tag argument or `TAG` to select a tag, and `IMAGE` or `PLATFORM` to change the destination or platform.

## Usage statistics and storage

Use the response's `usage` field for individual predictions. `duration_ms` measures
prediction and result validation. SQLite statistics can lag or lose events during
overload, storage failures or shutdown. Avoid using them for billing or strict quotas.

Keep `/data` on low-latency persistent storage. Authentication and revocation still
access SQLite synchronously. For batching limits and shutdown behavior, see the
[writer](backend/server/usage_writer.py) and [regression tests](backend/tests/test_usage_writer.py).

## License and Feedback

This project is licensed under [Apache License 2.0](LICENSE). For issues and suggestions, visit [GitHub Issues](https://github.com/x6nux-oss/laya-ad/issues).
