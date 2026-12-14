FROM python:3.12-slim-bookworm
ARG TORCH_BUILD=cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    VRMA_TO_TEXT_MODELS=/models HOME=/tmp
WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir "torch==2.8.0+${TORCH_BUILD}" \
       --index-url "https://download.pytorch.org/whl/${TORCH_BUILD}" \
    && python -m pip install --no-cache-dir -r requirements.txt -r requirements-api.txt \
    && python -m pip check \
    && mkdir /models && chown 1000:1000 /models
COPY vrma_to_text/ vrma_to_text/
COPY wave.vrma vrma_to_text.py realtime_client.py make_sample.py ./
USER 1000:1000
EXPOSE 28002
HEALTHCHECK --interval=30s --timeout=5s --start-period=5m --retries=3 \
    CMD ["python", "-m", "vrma_to_text.container", "health"]
CMD ["python", "-m", "vrma_to_text.container", "serve"]
