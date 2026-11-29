# One command to reproduce the registered model:  make reproduce   (or: make reproduce-docker)
.PHONY: setup reproduce reproduce-docker baseline mlflow-ui export-runs weights weights-parts train-parts parts-coverage seed-real test

setup:            ## install the training dependencies into the current Python
	pip install -e ".[train,dev]"

reproduce:        ## validate -> leakage -> prepare -> baselines -> train -> register, then diff metrics
	bash scripts/reproduce.sh

reproduce-docker: ## the same inside Docker, logging to the compose MLflow at http://localhost:5000
	docker compose --profile train run --rm train

baseline:         ## data checks and baselines only (CPU, a few minutes)
	bash scripts/reproduce.sh baseline

mlflow-ui:        ## browse local runs and the registry at http://localhost:5001
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

export-runs:      ## write runs and registry to docs/mlflow/ for submission
	python scripts/export_mlflow.py --out docs/mlflow

weights:          ## download the champion model from the DagsHub registry to models/damage-seg.pt
	python scripts/fetch_weights.py

weights-parts:    ## download the champion car-parts model to models/parts-seg.pt
	python scripts/fetch_weights.py --model-uri models:/crashcase-parts-seg@champion --out models/parts-seg.pt

train-parts:      ## carparts-seg -> CrashCase part names -> YOLOv8n-seg (GPU: use training/kaggle_parts/)
	dvc repro prepare_parts train_parts

parts-coverage:   ## share of CarDD test damage that the parts model puts on a part
	python scripts/parts_coverage.py --images datasets/CarDD_COCO/test2017

seed-real:        ## rebuild the claim index from real CarDD val crops (YOLO + CLIP), in the compose stack
	docker compose run --rm -e CC_DETECTOR_BACKEND=yolo -e CC_EMBEDDER_BACKEND=clip \
	  -v ./datasets/CarDD_COCO/val2017:/data/val:ro api python scripts/seed_claims.py --images /data/val --replace

test:
	pytest -q
