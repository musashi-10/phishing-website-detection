FROM python:3.11-slim

WORKDIR /app

# Install system deps for whois / dns
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl dnsutils whois \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
