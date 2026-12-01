FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN set -ex; \
		for i in 1 2 3 4 5; do \
			pip install --no-cache-dir -r requirements.txt --default-timeout=100 && break || sleep 5; \
		done

COPY dashboard.py .

EXPOSE 8501
CMD ["streamlit", "run", "dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]