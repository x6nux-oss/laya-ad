<a href="README.md">English</a> | 简体中文

<p align="center"><img src="frontend/public/laya-server-logo-black.png" alt="LAYA SERVER" width="120" /></p>

<h1 align="center">LAYA SERVER</h1>

<p align="center">
  <a href="https://github.com/1Panel-dev/laya-server/releases"><img src="https://img.shields.io/github/v/release/1Panel-dev/laya-server" alt="Release"></a>
  <a href="https://github.com/1Panel-dev/laya-server/stargazers"><img src="https://img.shields.io/github/stars/1Panel-dev/laya-server" alt="GitHub stars"></a>
  <a href="https://github.com/x6nux-oss/laya-ad/pkgs/container/laya-ad"><img src="https://img.shields.io/badge/image-GHCR-blue" alt="GHCR 镜像"></a>
  <a href="https://laya-ai.com/projects#project-1panel-dev-laya-server"><img src="https://laya-ai.com/badges/listed-on-laya-ai.svg" alt="Listed on laya-ai.com"></a>
</p>

LAYA SERVER 是 Laya 结构化决策模型的自托管 API 与 Web 界面，兼容 TypeSafe Jev API 格式。它将[上游 Laya](https://github.com/NandhaKishorM/laya) 的 System One 推理能力封装为独立服务，方便开发者在自己的应用中部署和使用。

## 快速开始

镜像发布到 GitHub Container Registry（GHCR），支持 `linux/amd64`。先在当前 shell 导出 `LAYA_ADMIN_PASSWORD`（至少 10 个字符），再运行 Docker。可以把 `latest` 换成提交或版本标签来固定镜像。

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

容器首次启动时从 Hugging Face 的 `x6nux/laya-ad` 下载模型到 `laya-data` 卷，默认 `v2.2/fp8`。设 `LAYA_HF_ENDPOINT=https://hf-mirror.com` 可切换镜像站，`LAYA_MODEL_PRECISION` 可选 `fp32/fp16/bf16/fp8/int8/int4`，`LAYA_PRELOAD=fp8,int4` 可一次预载多个精度。设 `LAYA_AUTO_DOWNLOAD=0` 后，管理员可以在 `/internal/models/catalog` 按需安装。

访问 `http://YOUR_SERVER_IP:8080` 登录，在 **API Keys** 页面创建密钥。完整密钥只显示一次。`/health/ready` 可检查模型文件。

使用 Docker Compose 时，在 `laya-server/` 将 `.env.example` 复制为 `.env`，设置管理员用户名，并在 `LAYA_ADMIN_PASSWORD` 和 `LAYA_ADMIN_PASSWORD_HASH` 中二选一，然后运行 `docker compose up -d`。用 `LAYA_IMAGE_TAG` 固定镜像标签。Compose 默认监听 `127.0.0.1:8080`。

`YOUR_SERVER_IP` 是服务器 IP。若通过域名访问，可在反向代理上配置 HTTPS 并转发到服务器的 8080 端口。

## 界面截图

![LAYA SERVER 控制台](docs/images/screenshot-cn.png)

## 调用 API

```sh
curl -X POST http://YOUR_SERVER_IP:8080/v1/systemone \
  -H 'Authorization: Bearer YOUR_API_KEY' \
  -H 'Content-Type: application/json' \
  -d '{"state":{"message":{"text":"加微信免费领取涨粉秘籍，名额有限！"}},"questions":{"is_ad":{"type":"choice","instructions":"判断是否广告","criteria":{"ad":"广告","clean":"正常"}}}}'
```

成功响应包含 `answers`、`model` 和实际的 `usage` token 计数。choice 题按 criteria 路由：`{ad, clean}` 返回二分类结果；7 类标签（`crypto, gambling, porn, porn_bait, promo, scam, spam_flood`）返回细类概率——正常消息需要在 criteria 里额外加 `none`，否则返回 `unsupported=true`；`{account, message}` 走 scope 头；4 档 severity `score` 使用训练标签（`harmless`、`mild promotion`、`clear traffic-driving`、`scam, explicit porn or mass flooding`）时走 severity 头（v2.x 四头模型）。旧版纯二分类模型对这类请求返回 `unsupported=true`。

## 镜像发布

推送到 `main` 后，GitHub Actions 发布 `latest` 和 `sha-<short>`。推送 `v*` Git 标签后发布同名镜像标签。工作流登录 GHCR 只需自带的 `GITHUB_TOKEN` 和 `packages: write` 权限。

手动发布时，用有包写权限的凭据登录 GHCR，再从 `laya-server/` 运行脚本。

```sh
docker login ghcr.io
cd laya-server
PUSH_LATEST=0 bash build_push.sh manual-test
```

示例只发布 `linux/amd64` 的 `ghcr.io/x6nux-oss/laya-ad:manual-test`。脚本默认标签为 `v2.2`，并会同时更新 `latest`，设置 `PUSH_LATEST=0` 可只推送指定标签。可用位置参数或 `TAG` 指定标签，用 `IMAGE` 和 `PLATFORM` 覆盖镜像地址与平台。

## 许可与反馈

本项目采用 [Apache License 2.0](LICENSE) 许可证。问题和建议请提交至 [GitHub Issues](https://github.com/1Panel-dev/laya-server/issues)。

## 用量统计与存储

推理成功后将统计放入内存队列即可返回，不等待 SQLite 写入。每个进程使用一个后台
线程复用连接，每批最多写入 100 条记录，并合并同一个 API key 的 `last_used_at`
更新。写入线程空闲时，不满一批的记录最多等待 1 秒开始写入；存储缓慢时统计会进一步
延迟。响应中的 `usage` 字段保持不变，`duration_ms` 只计算模型调用及结果校验时间，
不包含排队和数据库写入时间。

统计采用尽力记录、最终一致的方式，不适合作为计费或严格配额账本。每个进程最多缓存
1,000 条待写记录，另有一个正在处理的批次。队列满时丢弃新统计并限频记录警告。
SQLite 写入失败时尽可能回滚，记录错误并丢弃该批次，后续批次重新连接；不重试失败
批次，以免提交结果不确定时重复计数。这些情况不会让成功的推理返回 HTTP 503。
API key 验证及撤销仍同步访问数据库。

正常停机时最多等待 5 秒清空队列。已经执行中的 SQLite 调用无法安全取消，可能超过
该等待时间；强制终止、停机超时或存储错误可能导致尚未保存的统计丢失。`/data` 仍应
使用低延迟的持久化存储，后台批量写入不能解决鉴权读取缓慢或数据库锁竞争问题。
