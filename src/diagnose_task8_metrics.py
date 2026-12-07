import json
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import llm_factory
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

from src.common import ROOT, RESULTS

load_dotenv(ROOT / ".env")
api_key = os.getenv("OPENROUTER_API_KEY")

os.environ["OPENAI_API_KEY"] = api_key
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

llm = llm_factory("openai/gpt-4o-mini", client=client)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

with (RESULTS / "task8_all30_answers.json").open(
    "r", encoding="utf-8"
) as file:
    records = json.load(file)

item = records[0]

dataset = EvaluationDataset.from_list([{
    "user_input": item["user_input"],
    "retrieved_contexts": item["retrieved_contexts"],
    "response": item["response"],
    "reference": item["reference"],
}])

metrics = [
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
]

for metric in metrics:
    metric.llm = llm

answer_relevancy.embeddings = embeddings

print("Running all four metrics in ONE evaluation call...")

try:
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=True,
        show_progress=True,
    )
    print("\nRESULT:")
    print(result.to_pandas().to_string(index=False))

except Exception as error:
    print("\nEVALUATION ERROR:")
    print(type(error).__name__)
    print(str(error))
