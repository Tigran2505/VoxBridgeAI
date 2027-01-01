FROM node:22-bookworm-slim AS node
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VOX_DATA_DIR=/var/lib/voxbridge
WORKDIR /app
COPY --from=node /usr/local/bin/node /usr/local/bin/node
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && node --version \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vox \
    && install -d -o vox -g vox -m 0750 /var/lib/voxbridge
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -m pip check
COPY --chmod=0644 eco_model.py ./
RUN python eco_model.py
COPY --chmod=0644 bot.py media.py dubbing.py economy.py eco_config.py stems.py soundtrack.py lipsync.py video_links.py web_video.py ./
COPY --chmod=0644 cinema.py cinema_voice.py ./
COPY --chmod=0644 gemini.py checkpoints.py orders.py storefront.py longform.py merchant.py operations.py preflight.py availability.py ./
USER vox
RUN python -c "import bot, economy, sherpa_onnx, yt_dlp, eco_model; from media import ffmpeg; assert eco_model.installed(); ffmpeg('-version')"
CMD ["python", "bot.py"]

FROM runtime AS test
COPY --chmod=0644 setup_bot.py clip_tool.py test_*.py ./
RUN --network=none python -m unittest discover -v

FROM runtime AS production
