FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    build-essential \
    ca-certificates \
    curl \
    git \
    jq \
    libffi-dev \
    libssl-dev \
    openssh-server \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    sudo \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

RUN useradd -m -s /bin/bash -G sudo orca \
    && echo "orca ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers.d/orca

RUN mkdir -p /workspace && chown orca:orca /workspace

USER orca
WORKDIR /workspace

CMD ["sleep", "infinity"]
