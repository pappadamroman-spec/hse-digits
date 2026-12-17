FROM python:3.14-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt requirements-web.txt ./
RUN python -m pip install --no-cache-dir -r requirements-web.txt

COPY app.py model.py storage.py ./
COPY templates ./templates
COPY static ./static
COPY tests ./tests
RUN python model.py

EXPOSE 8000
CMD ["python", "app.py"]
