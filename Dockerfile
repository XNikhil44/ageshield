FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY agentshield ./agentshield
RUN pip install --no-cache-dir . \
 && useradd --create-home --uid 10001 shield \
 && mkdir /data && chown shield /data
USER shield
ENV AGENTSHIELD_AUDIT=/data/agentshield.audit.jsonl
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/healthz', timeout=2)" || exit 1
CMD ["uvicorn", "agentshield.api:app", "--host", "0.0.0.0", "--port", "8080"]
