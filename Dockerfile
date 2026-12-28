FROM python:3.10-slim

ENV PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y \
        git \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 \
        libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY app_demo/requirements.txt .

RUN pip install --upgrade pip

# Nếu requirements KHÔNG chứa torch
RUN pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cpu

RUN pip install -r requirements.txt

COPY . .

EXPOSE 8052

CMD ["streamlit", "run", "demo.py", "--server.address=0.0.0.0", "--server.port=8052"]