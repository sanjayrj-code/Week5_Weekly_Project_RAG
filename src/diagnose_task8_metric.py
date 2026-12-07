import os
import json
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import llm_factory
from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas.metrics import answer_relevancy

load_dotenv()

key = os.getenv("OPENROUTER_API_KEY")
os.environ["OPENAI_API_KEY"] = key
os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"

client = AsyncOpenAI(
    api_key=key,
    base_url="https://openrouter.ai/api/v1",
)

llm = llm_factory("openai/gpt-4o-mini", client=client)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

with open("results/task8_all30_answers.json", encoding="utf-8") as f:
    saved = json.load(f)

record = saved[0]
dataset = EvaluationDataset.from_list([{
    "user_input": record["user_input"],
    "response": record["response"],
    "retrieved_contexts": record["retrieved_contexts"],
    "reference": record["reference"],
}])

answer_relevancy.llm = llm
answer_relevancy.embeddings = embeddings

print("Testing answer relevancy on one saved question...")

result = evaluate(
    dataset,
    metrics=[answer_relevancy],
    raise_exceptions=True,
    show_progress=True,
)

print(result.to_pandas().to_string(index=False))
