FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
COPY smart_contract_auditor/requirements.txt smart_contract_auditor/

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Run inference
CMD ["python", "inference.py"]
