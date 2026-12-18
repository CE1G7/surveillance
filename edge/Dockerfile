# Multi-arch defaults: linux/amd64 -> ultralytics:latest, linux/arm64 -> ultralytics:latest-jetson-jetpack6.
# Override either architecture explicitly with --build-arg BASE_IMAGE=... (used by docker-compose.*.yml).
ARG TARGETARCH
ARG BASE_IMAGE=base-${TARGETARCH}

FROM ultralytics/ultralytics:latest AS base-amd64
FROM ultralytics/ultralytics:latest-jetson-jetpack6 AS base-arm64

FROM ${BASE_IMAGE}

WORKDIR /usr/src/app

# ultralytics/numpy/opencv are already installed in the base image, so pip leaves them (and its CUDA torch) alone
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 1935

CMD [ "python", "./src/main.py" ]
