.PHONY: install lint format test api ui docker

install:
	pip install -r requirements-dev.txt && pip install -e .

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
