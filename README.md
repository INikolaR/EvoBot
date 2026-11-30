To run the assistant, download ZIP file of the repository and run the following commands:

```
pip install -r requirements.txt
```

```
python -m main
```

To run the experiments, download the ZIP file of the repository and run the following commands.

No-RAG experiments:

```
python -m experiments.no_rag_generate "Qwen/Qwen2.5-72B-Instruct" # or another model name
python -m experiments.judge "<file with outputs>"
```

Golden context generator:

```
python -m experiments.generators "Qwen/Qwen2.5-14B-Instruct" "experiment_results/generator" # model name can be changed here
python -m experiments.judge "experiment_results/generator" "experiment_results/generator/judge_outputs" "experiment_results/generator/judge_reports"
```

Retriever:
```
python -m experiments.retrievers <"FixedChunker"/"RecursiveChunker"/"SemanticChunker"> "Qwen/Qwen3-Embedding-4B" "experiment_results/retriever" # model name can be changed here
python -m experiments.retriever_judge "experiment_results/retriever" "experiment_results/retriever/judge_outputs" "experiment_results/retriever/judge_reports"
```
