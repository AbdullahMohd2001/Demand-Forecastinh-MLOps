FROM python:3.10-slim

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ./src ./src
COPY ./app ./app

EXPOSE 8000

ENV MLFLOW_TRACKING_URI=http://host.docker.internal:5000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]