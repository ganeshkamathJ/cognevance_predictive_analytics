FROM python:3.13-slim
WORKDIR /project
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && useradd --create-home --uid 10001 churn
COPY src/ src/
COPY app/ app/
COPY .streamlit/config.toml .streamlit/config.toml
USER churn
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
