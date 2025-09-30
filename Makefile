.PHONY: install lint test run-app index clean

install:
	pip install -e ".[dev]"
	pre-commit install

lint:
	ruff format .
	ruff check . --fix
	mypy src/

test:
	pytest tests/ -v --cov=src/buffett_rag

run-app:
	streamlit run src/buffett_rag/ui/streamlit_app.py

index:
	python -c "from buffett_rag.pipeline.rag_pipeline import RAGPipeline; from buffett_rag.config.settings import Settings; RAGPipeline(Settings()).build_index()"

clean:
	rm -rf .cache/
	rm -rf data/
