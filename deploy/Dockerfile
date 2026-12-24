# Build from the repository root: docker build -f deploy/Dockerfile .
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-arena.txt .
RUN pip install --no-cache-dir -r requirements-arena.txt
# The model weights are part of the image: a run needs nothing but the price data.
ENV HF_HOME=/models
COPY arena/ arena/
RUN python -c "from arena import models; [m._pipeline() if hasattr(m, '_pipeline') else m._model() for m in models.load().values() if m.KIND == 'pretrained AI']" && chmod -R a+rX /models
ENV HF_HUB_OFFLINE=1
USER 10001
ENTRYPOINT ["python", "-m", "arena.run"]
