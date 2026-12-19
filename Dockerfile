# Start from an official, lightweight Python 3.11 image on Linux
FROM python:3.11-slim

# Set the working folder inside the container to /app
WORKDIR /app

# Stop Python from buffering print() logs so they show up immediately in EKS
ENV PYTHONUNBUFFERED=1

# Prevent Python from writing .pyc cache files inside the container
ENV PYTHONDONTWRITEBYTECODE=1

# Copy requirements.txt into /app first (Docker caches this step if packages don't change)
COPY requirements.txt .

# Upgrade pip and install all Python dependencies without saving install cache
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Pre-download the HuggingFace embedding model during build so startup is fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Copy your Python script into the container
COPY sdsu_rag_assignment.py .

# Copy the source PDF into the container so Part 2 can read it
COPY 2020-2021-graduate-bulletin.pdf .

# Optional: copy pre-built chunk cache and Chroma DB if you already created them locally
# COPY bulletin_chunks.json .
# COPY chroma_sdsu_bulletin/ ./chroma_sdsu_bulletin/

# Run your script when the container starts
CMD ["python", "sdsu_rag_assignment.py"]