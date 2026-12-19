PYTHON = uv run
DATABASE = data/processed/database.db
SAVE_DIR = data
SRCH_RES = data/dataset_answer.json
RESP_DIR = data
MOULINETTE = ./moulinette/moulinette

EMBEDDING ?= True
OVERLAP_RATIO ?= 0.20
CHUNK_SIZE ?= 1000
TOP_K ?= 10

ARG1 = $(word 2, $(MAKECMDGOALS))

answer_data:
	$(PYTHON) src answer_dataset --student_search_results_path=$(SRCH_RES) --save_directory=$(RESP_DIR)

search_data:
	$(PYTHON) src search_dataset --dataset_path=$(ARG1) --k=$(TOP_K) --save_directory=$(SAVE_DIR) --embedding=$(EMBEDDING)

index:
	$(PYTHON) src index --max_chunk_size=$(CHUNK_SIZE) --embedding=$(EMBEDDING) \
		--overlap_ratio=$(OVERLAP_RATIO)

evaluate:
	$(PYTHON) $(MOULINETTE) evaluate_student_search_results $(SRCH_RES) $(ARG1) --k $(TOP_K) --max_context_length $(CHUNK_SIZE)

pipeline: search_data evaluate

delete_cache:
	rm -rf data/cache

show-gpu:
	nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv -l 1

clean:
	find . -type f -name '*.py[co]' -delete -o -type d -name __pycache__ -delete
	rm -rf .mypy_cache .pytest_cache build dist *.egg-info

fclean: clean delete_cache
	rm -rf data/processed/database.db
	rm -rf data/processed/rag.db
	rm -rf data/processed/tantivy_index
