FROM ghcr.io/astral-sh/uv:bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgles2 \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ADD . /app

RUN uv sync --locked

ENTRYPOINT ["uv", "run", "ia_mdvr.py"]
