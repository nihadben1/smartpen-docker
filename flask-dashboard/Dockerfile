FROM python:3.10-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpng-dev libfreetype6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN set -ex; \
        for i in 1 2 3 4 5; do \
            pip install --no-cache-dir -r requirements.txt --default-timeout=100 && break || sleep 5; \
        done

COPY app.py ./

EXPOSE 5050 9000
CMD ["python", "-u", "app.py"]