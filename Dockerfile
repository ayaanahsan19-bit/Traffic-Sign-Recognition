# Multi-stage Dockerfile for Traffic Sign Recognition System
# Optimized for production deployment with proper layer caching

# Base stage - Python environment
FROM python:3.9-slim as base

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    TF_CPP_MIN_LOG_LEVEL=2

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    unzip \
    pkg-config \
    libopencv-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libgtk2.0-dev \
    libcanberra-gtk-module \
    libcanberra-gtk3-module \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Development stage - For building and testing
FROM base as development

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Install development dependencies
RUN pip install --no-cache-dir pytest pytest-cov black flake8 mypy

# Copy source code
COPY . .

# Create necessary directories
RUN mkdir -p logs models reports experiments data/processed

# Set permissions
RUN chmod +x src/cli.py

# Development entrypoint
CMD ["python", "-m", "pytest", "tests/", "-v"]

# Production stage - Optimized for runtime
FROM base as production

# Set working directory
WORKDIR /app

# Copy only necessary files for production
COPY requirements.txt .
COPY src/ ./src/
COPY app/ ./app/
COPY configs/ ./configs/
COPY .gitignore .

# Install Python dependencies (production only)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

# Create necessary directories with proper permissions
RUN mkdir -p logs models reports experiments data/processed && \
    chown -R appuser:appuser logs models reports experiments data

# Switch to non-root user
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Expose port for Streamlit
EXPOSE 8501

# Default command for Streamlit app
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]

# Training stage - For model training
FROM development as training

# Set working directory
WORKDIR /app

# Training entrypoint
CMD ["python", "-m", "src.cli", "train", "--model-type", "custom_cnn", "--epochs", "50"]

# GPU-enabled stage - For GPU training
FROM nvidia/cuda:11.2-devel-ubuntu20.04 as gpu

# Install Python and system dependencies
RUN apt-get update && apt-get install -y \
    python3.9 \
    python3.9-pip \
    python3.9-dev \
    build-essential \
    cmake \
    git \
    wget \
    unzip \
    pkg-config \
    libopencv-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libgtk2.0-dev \
    && rm -rf /var/lib/apt/lists/*

# Create symlink for python
RUN ln -s /usr/bin/python3.9 /usr/bin/python

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    TF_CPP_MIN_LOG_LEVEL=2 \
    CUDA_VISIBLE_DEVICES=0

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Create directories
RUN mkdir -p logs models reports experiments data/processed

# GPU training entrypoint
CMD ["python", "-m", "src.cli", "train", "--model-type", "transfer_learning", "--epochs", "100"]
