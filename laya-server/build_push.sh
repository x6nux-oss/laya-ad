#!/usr/bin/env bash
# 本地构建并推送 laya-ad 镜像到 GHCR。
#   docker login ghcr.io
#   PUSH_LATEST=0 bash build_push.sh manual-test
#   TAG=manual-test IMAGE=ghcr.io/example/laya-ad PUSH_LATEST=0 bash build_push.sh
set -euo pipefail
cd "$(dirname "$0")"

TAG="${1:-${TAG:-v3.0.1}}"
IMAGE="${IMAGE:-ghcr.io/x6nux-oss/laya-ad}"
PLATFORM="${PLATFORM:-linux/amd64}"
PUSH_LATEST="${PUSH_LATEST:-1}"

echo "[build] ${IMAGE}:${TAG} (${PLATFORM})"
docker build --platform "${PLATFORM}" -t "${IMAGE}:${TAG}" .

if [ "${PUSH_LATEST}" = "1" ]; then
  docker tag "${IMAGE}:${TAG}" "${IMAGE}:latest"
fi

echo "[push] ${IMAGE}:${TAG}"
docker push "${IMAGE}:${TAG}"
if [ "${PUSH_LATEST}" = "1" ]; then
  echo "[push] ${IMAGE}:latest"
  docker push "${IMAGE}:latest"
fi

echo "[done] ${IMAGE}:${TAG}"
