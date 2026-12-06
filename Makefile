.PHONY: install download ingest index ask api app eval test lint

install:
	pip install -r requirements-dev.txt && pip install -e .

download:      ## fetch the handbook PDF into data/raw/
	python scripts/download_handbook.py

ingest:        ## parse PDF -> section chunks (data/processed/chunks.jsonl)
	python scripts/ingest.py

index:         ## embed chunks into Chroma + build BM25
	python scripts/build_index.py

ask:           ## make ask Q="What is the maximum number of absences?"
	python scripts/ask.py "$(Q)"

api:
	uvicorn api.main:app --reload --port 8000

app:
	streamlit run app/streamlit_app.py

eval:
	python eval/run_eval.py

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
