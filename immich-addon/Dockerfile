# syntax=docker/dockerfile:1
# Immich server with the takeout-rater add-on. See README.md.
ARG IMMICH_VERSION=v3.4.2

# The results are plain JavaScript, so this stage always runs on the building machine's own architecture and an
# arm64 image for a Raspberry Pi can be built on a PC without emulation.
FROM --platform=$BUILDPLATFORM node:24-bookworm AS build
ARG IMMICH_VERSION
ENV CI=1 COREPACK_ENABLE_DOWNLOAD_PROMPT=0
RUN npm install --global corepack@latest && corepack enable pnpm
RUN git clone --quiet --depth 1 --branch "$IMMICH_VERSION" -c advice.detachedHead=false \
  https://github.com/immich-app/immich.git /immich
WORKDIR /immich
RUN pnpm --filter immich... --filter immich-web... install --frozen-lockfile --ignore-scripts && \
  pnpm --filter @immich/sdk build && \
  pnpm --filter @immich/plugin-sdk build

COPY patches/ /patches/
COPY overlay/ ./
RUN git apply --verbose "/patches/$IMMICH_VERSION.patch"
RUN pnpm --filter immich build && pnpm --filter immich-web build
RUN mkdir -p /out/dist/controllers /out/dist/repositories && \
  cp -r server/dist/rater /out/dist/ && \
  cp server/dist/controllers/index.js /out/dist/controllers/ && \
  cp server/dist/repositories/index.js /out/dist/repositories/

FROM ghcr.io/immich-app/immich-server:$IMMICH_VERSION
COPY --from=build /out/dist/ /usr/src/app/server/dist/
COPY --from=build /immich/web/build/ /build/www/
