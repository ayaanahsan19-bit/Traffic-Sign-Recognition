# Makefile for Traffic Sign Recognition System
# Provides convenient commands for development, testing, and deployment

.PHONY: help install install-dev test lint format clean build run docker-build docker-run docker-stop deploy

# Default target
help:
	@echo "Traffic Sign Recognition System - Available Commands:"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  install      Install production dependencies"
	@echo "  install-dev  Install development dependencies"
	@echo "  setup        Setup development environment (git hooks, etc.)"
	@echo ""
	@echo "Development:"
	@echo "  test         Run unit tests"
	@echo "  test-cov     Run tests with coverage"
	@echo "  lint         Run code linting"
	@echo "  format       Format code with black and isort"
	@echo "  type-check   Run type checking with mypy"
	@echo ""
	@echo "Application:"
	@echo "  run          Run Streamlit application"
	@echo "  train        Train a model"
	@echo "  evaluate     Evaluate a model"
	@echo "  validate     Validate dataset"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build Build Docker image"
	@echo "  docker-run   Run application with Docker"
	@echo "  docker-stop  Stop Docker containers"
	@echo "  docker-clean Clean Docker resources"
	@echo ""
	@echo "Deployment:"
	@echo "  deploy-staging   Deploy to staging"
	@echo "  deploy-prod      Deploy to production"
	@echo ""
	@echo "Maintenance:"
	@echo "  clean        Clean temporary files"
	@echo "  deep-clean   Deep clean including caches"

# Variables
PYTHON := python
PIP := pip
DOCKER_COMPOSE := docker-compose
APP_PORT := 8501
MLFLOW_PORT := 5000

# Setup & Installation
install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements.txt
	$(PIP) install pytest pytest-cov pytest-mock black flake8 mypy isort pre-commit bandit safety

setup: install-dev
	pre-commit install
	@echo "Development environment setup complete!"

# Development
test:
	$(PYTHON) -m pytest tests/ -v

test-cov:
	$(PYTHON) -m pytest tests/ --cov=src --cov-report=html --cov-report=term

test-slow:
	$(PYTHON) -m pytest tests/ -v -m "slow"

test-integration:
	$(PYTHON) -m pytest tests/ -v -m "integration"

lint:
	@echo "Running flake8..."
	flake8 src/ app/ tests/ --max-line-length=88 --extend-ignore=E203,W503
	@echo "Running bandit..."
	bandit -r src/ -f json -o bandit-report.json || true
	@echo "Running safety..."
	safety check -r requirements.txt

format:
	@echo "Formatting with black..."
	black src/ app/ tests/
	@echo "Sorting imports with isort..."
	isort src/ app/ tests/

type-check:
	mypy src/ --ignore-missing-imports --no-strict-optional

check-all: format lint type-check test

# Application
run:
	$(PYTHON) -m streamlit run app/app.py --server.port=$(APP_PORT)

train:
	$(PYTHON) -m src.cli train --model-type custom_cnn --epochs 50

train-transfer:
	$(PYTHON) -m src.cli train --model-type transfer_learning --epochs 30

evaluate:
	$(PYTHON) -m src.cli evaluate --model-path models/best_model.h5 --model-type custom_cnn

validate:
	$(PYTHON) -m src.cli validate --dataset-path data/raw/GTSRB

compare:
	$(PYTHON) -m src.cli compare --models custom_cnn transfer_learning

info:
	$(PYTHON) -m src.cli info --experiments

# Docker
docker-build:
	docker build -t traffic-sign-recognition:latest .

docker-build-dev:
	docker build --target development -t traffic-sign-recognition:dev .

docker-build-gpu:
	docker build --target gpu -t traffic-sign-recognition:gpu .

docker-run:
	$(DOCKER_COMPOSE) up -d app

docker-run-dev:
	$(DOCKER_COMPOSE) --profile development up

docker-run-gpu:
	$(DOCKER_COMPOSE) --profile gpu up

docker-stop:
	$(DOCKER_COMPOSE) down

docker-clean:
	$(DOCKER_COMPOSE) down -v --remove-orphans
	docker system prune -f

docker-logs:
	$(DOCKER_COMPOSE) logs -f

docker-shell:
	$(DOCKER_COMPOSE) exec app bash

# MLflow
mlflow-start:
	mlflow server --host 0.0.0.0 --port $(MLFLOW_PORT) --default-artifact-root ./experiments/mlflow

mlflow-ui:
	@echo "Opening MLflow UI at http://localhost:$(MLFLOW_PORT)"
	$(PYTHON) -c "import webbrowser; webbrowser.open('http://localhost:$(MLFLOW_PORT)')"

# Deployment
deploy-staging:
	@echo "Deploying to staging environment..."
	# Add staging deployment commands here
	$(DOCKER_COMPOSE) --profile staging up -d

deploy-prod:
	@echo "Deploying to production environment..."
	# Add production deployment commands here
	$(DOCKER_COMPOSE) --profile production up -d

deploy-monitoring:
	$(DOCKER_COMPOSE) --profile monitoring up -d

# Data Management
download-data:
	@echo "Please download GTSRB dataset manually from:"
	@echo "https://benchmark.ini.rub.de/gtsrb_dataset.html"
	@echo "Extract to data/raw/GTSRB/"

validate-data:
	$(PYTHON) -m src.cli validate --dataset-path data/raw/GTSRB --output reports/validation_report.json

process-data:
	@echo "Processing dataset..."
	$(PYTHON) -c "
from src.dataset import get_dataset_manager
dm = get_dataset_manager()
datasets = dm.load_datasets()
print('Dataset processing complete!')
"

# Performance & Monitoring
benchmark:
	$(PYTHON) -m pytest tests/test_performance.py -v

profile:
	$(PYTHON) -m cProfile -o profile.stats -m src.cli train --model-type custom_cnn --epochs 1
	$(PYTHON) -c "
import pstats
p = pstats.Stats('profile.stats')
p.sort_stats('cumulative').print_stats(20)
"

monitor:
	$(DOCKER_COMPOSE) --profile monitoring up -d
	@echo "Grafana available at http://localhost:3000 (admin/admin)"
	@echo "Prometheus available at http://localhost:9090"

# Maintenance
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/
	rm -rf dist/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf bandit-report.json

deep-clean: clean
	rm -rf .tox/
	rm -rf venv/
	rm -rf env/
	rm -rf .venv/
	$(DOCKER_COMPOSE) down -v --remove-orphans
	docker system prune -af

# Documentation
docs-build:
	@echo "Building documentation..."
	# Add documentation build commands here

docs-serve:
	@echo "Serving documentation..."
	# Add documentation serve commands here

# Version & Release
version:
	$(PYTHON) -c "import src._version; print(src._version.version)"

tag:
	@echo "Creating git tag..."
	git tag -a v$(shell make version) -m "Release version $(shell make version)"
	git push origin v$(shell make version)

# Quick development commands
dev-setup: install-dev setup
dev-test: format lint test
dev-deploy: docker-build docker-run

# Production commands
prod-build: docker-build
prod-deploy: deploy-prod deploy-monitoring

# Help for specific areas
help-docker:
	@echo "Docker Commands:"
	@echo "  docker-build    Build Docker image"
	@echo "  docker-run      Run with Docker Compose"
	@echo "  docker-stop     Stop containers"
	@echo "  docker-clean    Clean Docker resources"
	@echo "  docker-logs     View logs"
	@echo "  docker-shell    Access container shell"

help-data:
	@echo "Data Commands:"
	@echo "  download-data   Download GTSRB dataset"
	@echo "  validate-data   Validate dataset"
	@echo "  process-data    Process dataset"

help-deploy:
	@echo "Deployment Commands:"
	@echo "  deploy-staging   Deploy to staging"
	@echo "  deploy-prod      Deploy to production"
	@echo "  deploy-monitoring Deploy monitoring stack"
