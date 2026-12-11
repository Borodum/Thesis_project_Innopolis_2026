.PHONY: install test lint clean run

install:
	pip install -r requirements.txt
	pip install -e .

test:
	pytest tests/ -v

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/

run:
	bash run.sh
