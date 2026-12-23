.PHONY: install sample data index label-pairs label evaluate lint format test api ui docker

install:
	pip install -r requirements-dev.txt && pip install -e .

sample:
	python scripts/make_sample_data.py

data:
	python scripts/prepare_data.py

index:
	python scripts/build_index.py

label-pairs:
	python scripts/make_label_pairs.py

label:
	streamlit run app/label.py

evaluate:
	python scripts/evaluate.py

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

test:
	pytest -q

api:
	uvicorn app.api:app --reload --port 8000

ui:
	streamlit run app/ui.py

docker:
	docker compose up --build
