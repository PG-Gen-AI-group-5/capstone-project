# Single image for the dashboard and the pipeline. Python 3.11 matches the project's target.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=180

WORKDIR /app

# CPU-only torch first: the default PyPI wheel pulls the CUDA stack (several GB) on linux.
RUN pip install --upgrade pip \
 && pip install torch --index-url https://download.pytorch.org/whl/cpu

# Everything the project needs is a manylinux wheel, so no compiler is installed here.
COPY pyproject.toml README.md ./
COPY src ./src
COPY config.yaml ./
COPY data/manual ./data/manual

RUN pip install -e ".[agents,dashboard,models]"

EXPOSE 8501

# Files the dashboard reads (data/, report/) are mounted at run time, see docker-compose.yml.
CMD ["streamlit", "run", "src/dashboard/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
