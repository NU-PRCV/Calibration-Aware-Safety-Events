# Container for the Streamlit demo, for Google Cloud Run.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PORT=8080

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

# Code and the small files the demo reads.
COPY app/ app/
COPY src/ src/
COPY configs/ configs/
COPY outputs/gt_events_C1.csv outputs/gt_events_C6.csv outputs/
COPY results/tracks/ results/tracks/

# Trimmed WILDTRACK copy made by deploy/prepare_data.py (C1 + C6 only).
COPY deploy_data/Wildtrack_dataset/ data/Wildtrack_dataset/

EXPOSE 8080

# Cloud Run sends traffic to $PORT. CORS/XSRF are turned off because
# Cloud Run sits in front of the app as a proxy.
CMD exec streamlit run app/demo.py \
    --server.port=${PORT} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false
