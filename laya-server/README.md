English | <a href="README.zh-CN.md">简体中文</a>

<p align="center"><img src="frontend/public/laya-server-logo-black.png" alt="LAYA SERVER" width="120" /></p>

<h1 align="center">LAYA SERVER</h1>

<p align="center">
  <a href="https://github.com/1Panel-dev/laya-server/releases"><img src="https://img.shields.io/github/v/release/1Panel-dev/laya-server" alt="Release"></a>
  <a href="https://github.com/1Panel-dev/laya-server/stargazers"><img src="https://img.shields.io/github/stars/1Panel-dev/laya-server" alt="GitHub stars"></a>
  <a href="https://github.com/x6nux-oss/laya-ad/pkgs/container/laya-ad"><img src="https://img.shields.io/badge/image-GHCR-blue" alt="GHCR image"></a>
  <a href="https://laya-ai.com/projects#project-1panel-dev-laya-server"><img src="https://laya-ai.com/badges/listed-on-laya-ai.svg" alt="Listed on laya-ai.com"></a>
</p>

LAYA SERVER is a self-hosted API and web interface for Laya's structured decision models, compatible with the TypeSafe Jev API format. It packages the System One inference capabilities of [upstream Laya](https://github.com/NandhaKishorM/laya) as a standalone service, making them easier to deploy and use in your applications.

## Quick Start

The image is published on GitHub Container Registry (GHCR) for `linux/amd64`. Export `LAYA_ADMIN_PASSWORD` with at least 10 characters in your shell before running Docker. Replace `latest` with a commit or release tag to pin the image.

```sh
docker run -d --name laya-server --platform linux/amd64 --init --restart unless-stopped \
  -p 8080:8080 \
  -v laya-data:/data \
  -e LAYA_ADMIN_USERNAME=admin \
  -e LAYA_ADMIN_PASSWORD \
  -e LAYA_HF_ENDPOINT=https://huggingface.co \
  -e LAYA_MODEL_VERSION=v2.2 \
  -e LAYA_MODEL_PRECISION=fp8 \
  ghcr.io/x6nux-oss/laya-ad:latest
```

On first start, the container downloads `v2.2/fp8` by default from `x6nux/laya-ad` on Hugging Face into the `laya-data` volume. Set `LAYA_HF_ENDPOINT=https://hf-mirror.com` to use a mirror, `LAYA_MODEL_PRECISION` to choose `fp32/fp16/bf16/fp8/int8/int4`, and `LAYA_PRELOAD=fp8,int4` to preload several precisions. With `LAYA_AUTO_DOWNLOAD=0`, admins can install models on demand from `/internal/models/catalog`.

Sign in at `http://YOUR_SERVER_IP:8080` and create a key on the **API Keys** page. The full key is shown only once. `/health/ready` checks the model files.

For Docker Compose, copy `.env.example` to `.env` in `laya-server/`, set the administrator username and exactly one of `LAYA_ADMIN_PASSWORD` or `LAYA_ADMIN_PASSWORD_HASH`, then run `docker compose up -d`. Set `LAYA_IMAGE_TAG` to pin the image. Compose binds to `127.0.0.1:8080` by default.

`YOUR_SERVER_IP` is your server's IP address. To use a domain name, configure HTTPS on a reverse proxy and forward requests to port 8080 on the server.

## Screenshot

![LAYA SERVER Playground](docs/images/screenshot-en.png)

## Call the API

```sh
curl -X POST http://YOUR_SERVER_IP:8080/v1/systemone \
  -H 'Authorization: Bearer YOUR_API_KEY' \
  -H 'Content-Type: application/json' \
  -d '{"state":{"message":{"text":"加微信免费领取涨粉秘籍，名额有限！"}},"questions":{"is_ad":{"type":"choice","instructions":"判断是否广告","criteria":{"ad":"广告","clean":"正常"}}}}'
```

Successful responses include `answers`, `model`, and actual token counts in `usage`. Choice questions are routed by criteria: `{ad, clean}` returns the binary decision; the seven kind labels (`crypto, gambling, porn, porn_bait, promo, scam, spam_flood`) return kind probabilities — add `none` to get a label for normal messages, otherwise the answer is `unsupported=true`; `{account, message}` routes to the scope head; and 4-level severity `score` questions using the trained labels (`harmless`, `mild promotion`, `clear traffic-driving`, `scam, explicit porn or mass flooding`) route to the severity head (v2.x four-head models). Older binary-only models return `unsupported=true` for these questions.

## Image publishing

GitHub Actions publishes `latest` and `sha-<short>` for pushes to `main`. A push of a `v*` Git tag publishes an image with the same tag. The job's built-in `GITHUB_TOKEN` with `packages: write` is the only credential the workflow needs.

To publish manually, sign in to GHCR with credentials that can write the package, then run the script from `laya-server/`.

```sh
docker login ghcr.io
cd laya-server
PUSH_LATEST=0 bash build_push.sh manual-test
```

This example publishes only `ghcr.io/x6nux-oss/laya-ad:manual-test` for `linux/amd64`. The script defaults to `v2.2` and also updates `latest` unless you set `PUSH_LATEST=0`. Use a tag argument or `TAG` to select a tag, and `IMAGE` or `PLATFORM` to change the destination or platform.

## Usage statistics and storage

Inference responses enqueue usage statistics without waiting for SQLite writes. A single
background thread per process reuses a connection, writes batches of up to 100 events,
and coalesces `last_used_at` updates by API key. Partial batches flush after up to one
second when the writer is idle; slow storage can delay statistics further. The `usage`
field in each inference response is unchanged. `duration_ms` measures model prediction
and result validation, not queue time or database writes.

Statistics are best-effort, eventually consistent telemetry, not a billing or quota
ledger. Each process buffers up to 1,000 queued events plus one in-flight batch. A full
queue drops new statistics with rate-limited warnings. SQLite failures roll back where
possible, log and drop the affected batch, then reconnect for later batches; failed
batches are not retried because an uncertain commit could double-count usage. Neither
condition turns successful inference into an HTTP 503. API-key authentication and
revocation still use the database synchronously.

Graceful shutdown attempts to drain the queue for up to five seconds. An in-flight
SQLite call cannot be cancelled safely and may outlive that wait; forced termination,
a shutdown timeout, or storage errors can lose unflushed statistics. Keep `/data` on
low-latency persistent storage: background batching reduces write pressure but does
not fix slow authentication reads or database locking.

## License and Feedback

This project is licensed under [Apache License 2.0](LICENSE). For issues and suggestions, visit [GitHub Issues](https://github.com/1Panel-dev/laya-server/issues).
