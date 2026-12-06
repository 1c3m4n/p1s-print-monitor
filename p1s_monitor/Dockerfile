FROM python:3.12-slim-bookworm
WORKDIR /opt/monitor
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements.txt
RUN python -c "import urllib.request, hashlib; p = 'model.onnx'; urllib.request.urlretrieve('https://github.com/TheSpaghettiDetective/obico-server/releases/download/ml-models-2026-11-23/model-weights-5a6b1be1fa.onnx', p); assert hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest() == '0a6ebd8e30dbf6a450c50f9c0a5406f04ba7eb1c99fd5996e888c78bb383b9aa'"
COPY *.py panel.html ./
CMD ["python", "monitor.py"]
