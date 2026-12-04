FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV GIT_LFS_SKIP_SMUDGE=1

WORKDIR /app

# Install Linux dependencies, Git and Git LFS
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    git \
    git-lfs \
    && rm -rf /var/lib/apt/lists/*

RUN git lfs install --system

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Explicitly retrieve the VisageCNN submodule
RUN rm -rf /app/visagecnn \
    && git clone --branch deploy/lazy-import-fix --single-branch \
       https://github.com/6kumaran/VisageCNN-HackPrix.git /app/visagecnn \
    && git -C /app/visagecnn checkout 60dde59908bcceb54e02b6a71294d6d469b337f6 \
    && git -C /app/visagecnn lfs pull

EXPOSE 8080

CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-8080} --workers 1 --threads 2 --timeout 120 app:app"]
