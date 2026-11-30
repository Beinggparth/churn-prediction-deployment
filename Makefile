.PHONY: setup train test api ui smoke docker up

setup:
	pip install -r requirements-dev.txt
	python scripts/train_model.py

train:
	python scripts/train_model.py

test:
	python -m pytest -v

api:
	uvicorn app.main:app --reload --port 8000

ui:
	streamlit run frontend/streamlit_app.py

smoke:
	python scripts/smoke_test.py $(or $(URL),http://localhost:8000)

docker:
	docker build -t churn-api .
	docker run --rm -p 8000:8000 churn-api

up:
	docker compose up --build
