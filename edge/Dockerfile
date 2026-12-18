# Default targets the Jetson (JetPack 6 / L4T r36.x): ships CUDA torch, TensorRT, OpenCV and ultralytics.
# x86 dev machines override this with ultralytics/ultralytics:latest (see docker-compose.dev.yml).
ARG BASE_IMAGE=ultralytics/ultralytics:latest-jetson-jetpack6
FROM ${BASE_IMAGE}

WORKDIR /usr/src/app

# ultralytics/numpy/opencv are already installed in the base image, so pip leaves them (and its CUDA torch) alone
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 1935

CMD [ "python", "./src/main.py" ]
