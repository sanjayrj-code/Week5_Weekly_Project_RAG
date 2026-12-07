import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OPENROUTER_API_KEY is missing.")

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
)

evaluator_llm = llm_factory(
    "openai/gpt-4o-mini",
    client=client,
)

evaluator_embeddings = HuggingFaceEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2"
)

print("RAGAS evaluator LLM configured successfully.")
print("LLM model: openai/gpt-4o-mini")
print("Embedding model: sentence-transformers/all-MiniLM-L6-v2")
print("RAGAS setup completed successfully.")
