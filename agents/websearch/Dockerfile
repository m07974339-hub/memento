# Web Search Service Dockerfile

FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY agents/websearch/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY agents/websearch/ .

# Create data directory for cache
RUN mkdir -p /app/data

# Expose port
EXPOSE 8002

# Run the service
CMD ["python", "api.py"]

