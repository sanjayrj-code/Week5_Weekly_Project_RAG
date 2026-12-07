import json
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import llm_factory
from ragas.run_config import RunConfig
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from src.common import ROOT, RESULTS, save_json

load_dotenv(ROOT / ".env")

MODEL_NAME = "openai/gpt-4o-mini"
ANSWERS_FILE = RESULTS / "task8_all30_answers.json"

api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing from .env")

os.environ["OPENAI_API_KEY"] = api_key
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

evaluator_llm = llm_factory(MODEL_NAME, client=client)

evaluator_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Loading the 30 previously saved answers...")

with ANSWERS_FILE.open("r", encoding="utf-8") as file:
    saved_records = json.load(file)

ragas_records = [
    {
        "user_input": item["user_input"],
        "retrieved_contexts": item["retrieved_contexts"],
        "response": item["response"],
        "reference": item["reference"],
    }
    for item in saved_records
]

dataset = EvaluationDataset.from_list(ragas_records)

metrics = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
]

for metric in metrics:
    metric.llm = evaluator_llm

answer_relevancy.embeddings = evaluator_embeddings

print("Questions:", len(ragas_records))
print("Running all four RAGAS metrics...")

result = evaluate(
    dataset=dataset,
    metrics=metrics,
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
    raise_exceptions=False,
    show_progress=True,
    run_config=RunConfig(max_workers=1, timeout=180, max_retries=5),
)

result_df = result.to_pandas()

csv_path = RESULTS / "task8_all30_metrics.csv"
result_df.to_csv(csv_path, index=False)

summary = {
    "questions_evaluated": len(ragas_records),
    "answers_file": ANSWERS_FILE.name,
    "metrics_file": csv_path.name,
    "metrics": {},
    "valid_scores": {},
}

for metric_name in [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]:
    if metric_name in result_df.columns:
        values = result_df[metric_name].dropna()
        summary["metrics"][metric_name] = (
            float(values.mean()) if not values.empty else None
        )
        summary["valid_scores"][metric_name] = int(values.count())

save_json("task8_all30_summary.json", summary)

print("\n" + "=" * 60)
print("TASK 8: UPDATED RAGAS EVALUATION SUMMARY")
print("=" * 60)
print(json.dumps(summary, indent=2))
print("\nSaved:")
print("results/task8_all30_metrics.csv")
print("results/task8_all30_summary.json")
