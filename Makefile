.PHONY: setup download train evaluate verify test build start clean

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

setup:
	python3.11 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	cd frontend && npm install

download:
	$(PYTHON) -m ml.download_data

extract:
	$(PYTHON) -m ml.extract_and_clean

train:
	$(PYTHON) -m ml.train

evaluate:
	$(PYTHON) -m ml.evaluate

verify:
	$(PYTHON) -m ml.verify_onnx

pipeline: download extract train evaluate verify

test:
	$(PYTHON) -m pytest -v

build:
	cd frontend && npm run build

start:
	./scripts/start.sh

clean:
	rm -rf data/raw data/processed frontend/dist frontend/public/ort frontend/public/mediapipe
