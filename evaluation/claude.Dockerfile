# Claude Code and plain Python, nothing from pip: this container holds the subscription token.
FROM node:22-bookworm-slim AS cli
RUN npm install --global --prefix /opt/claude-code --no-audit --no-fund @anthropic-ai/claude-code@2.1.337

FROM python:3.11-slim-bookworm
COPY --from=cli /opt/claude-code /opt/claude-code
RUN useradd --uid 10001 exam
USER exam
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "-m", "evaluation.exam", "/exam.json"]
