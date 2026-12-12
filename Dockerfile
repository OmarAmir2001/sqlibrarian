# Dockerfile: the recipe for SQLibrarian's image (the API and the Gradio page use the same one)
#   docker compose --env-file .env -f infra/docker-compose.yml up -d --build
FROM python:3.12-slim

# 1. The tool that installs our packages
RUN pip install --no-cache-dir uv

# 2. Inside the image, the project lives in /app
WORKDIR /app

# 3. The package list first, then the packages: this layer is reused while only code changes.
#    No dev tools; the `ui` extra brings Gradio. Training packages never go in this image.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra ui --no-install-project

# 4. Then our code and the schema text the model reads, then the project itself
COPY src ./src
COPY data/eval/schema.txt ./data/eval/schema.txt
RUN uv sync --locked --no-dev --extra ui

# 5. What runs when a container starts: the API (compose runs the UI with another command)
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "sqlibrarian.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
