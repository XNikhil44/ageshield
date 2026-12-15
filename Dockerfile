FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY agentshield ./agentshield
RUN pip install --no-cache-dir .
ENV AGENTSHIELD_AUDIT=/data/agentshield.audit.jsonl
VOLUME /data
EXPOSE 8080
CMD ["uvicorn", "agentshield.api:app", "--host", "0.0.0.0", "--port", "8080"]
