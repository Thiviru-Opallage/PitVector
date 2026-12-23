FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PITVECTOR_DB=/app/data/pitvector.sqlite
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system pitvector && useradd --system --gid pitvector pitvector \
    && mkdir -p /app/data && chown pitvector:pitvector /app/data
COPY pyproject.toml ./
COPY pitvector ./pitvector
RUN pip install --no-cache-dir .
COPY app.py ./
COPY assets ./assets
COPY .streamlit ./.streamlit
USER pitvector
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0"]

