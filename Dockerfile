FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

RUN groupadd --system storyweaver && useradd --system --gid storyweaver storyweaver
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY apps ./apps
COPY src ./src
COPY config.py ./
COPY alembic.ini ./
COPY alembic ./alembic

USER storyweaver
EXPOSE 8000
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
