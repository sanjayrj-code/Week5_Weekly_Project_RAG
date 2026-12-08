"""Interactive live demo for the Enterprise RAG project."""

import re
import time
import yaml

from src.common import ROOT
from src.task2 import (
    route_question,
    get_leave_balance,
    get_payslip,
    count_employees,
)
from src.task3 import build_indexes, source_name
from src.task4 import hybrid_search
from src.task5 import load_reranker, rerank_documents
from src.task8 import (
    CSV_DIR,
    generate_answer,
    load_csv_context,
    load_sql_context,
)


def load_demo_config():
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)["retrieval"]


def detect_csv_source(question):
    q = question.lower()

    if any(term in q for term in [
        "leaves.csv",
        "annual leave balance",
        "leave type",
    ]):
        return "leaves.csv"

    if any(term in q for term in [
        "employees.csv",
        "employee name",
        "job role",
        "which department",
        "ravi",
        "meena",
        "asha",
    ]):
        return "employees.csv"

    return None


def detect_route(question):
    q = question.lower()
    policy_terms = [
        "policy", "eligibility", "eligible",
        "carry forward", "parental leave",
        "notice period", "password", "it-110",
        "hr-204",
    ]

    has_policy = any(term in q for term in policy_terms)
    csv_source = detect_csv_source(question)

    sql_terms = [
        "enterprise database", "payslip",
        "net pay", "salary",
    ]
    is_sql = any(term in q for term in sql_terms)

    if csv_source:
        return ("BOTH" if has_policy else "CSV"), csv_source

    base_route = route_question(question)

    if is_sql or base_route in ("SQL", "BOTH"):
        return ("BOTH" if has_policy else "SQL"), None

    return "RAG", None


def retrieve_pdf(question, docs, bm25, vector, reranker, settings):
    retrieved = hybrid_search(
        question,
        docs,
        bm25,
        vector,
        k=settings["top_k"],
        weight=settings["bm25_weight"],
    )

    if settings["use_reranker"] and reranker:
        ranked, _, _ = rerank_documents(
            question,
            retrieved,
            reranker,
        )
    else:
        ranked = retrieved

    final_docs = ranked[:settings["final_top_k"]]

    contexts = [
        doc.page_content
        for doc in final_docs
        if doc.page_content.strip()
    ]

    sources = list(dict.fromkeys(
        source_name(doc) for doc in final_docs
    ))

    return contexts, sources


def retrieve_csv(question, source):
    contexts = load_csv_context(source)
    return contexts, [source] if contexts else []


def retrieve_sql(question):
    q = question.lower()
    contexts = []
    sources = []
    tools = []

    employee_match = re.search(
        r"\bemployee(?:\s+id)?\s*(\d+)\b",
        q,
    )
    emp_id = int(employee_match.group(1)) if employee_match else None

    if "payslip" in q or "net pay" in q or "salary" in q:
        table = "payslips"

        if emp_id is not None:
            month_match = re.search(r"\b(20\d{2}-\d{2})\b", q)
            month = month_match.group(1) if month_match else "2026-11"
            tools.append(get_payslip(emp_id, month))

    elif "balance" in q:
        table = "leaves"

        if emp_id is not None:
            tools.append(get_leave_balance(emp_id))

    else:
        table = "employees"

        if "how many" in q or "count" in q:
            department = None

            if "engineering" in q:
                department = "Engineering"
            elif "hr" in q:
                department = "HR"

            if department:
                tools.append(count_employees(department))

    contexts.extend(load_sql_context("enterprise.db:" + table))
    sources.append("enterprise.db:" + table)

    if tools:
        contexts.append(
            "SQL function tool results:\n" + str(tools)
        )

    return contexts, sources, tools


def answer_one_question(
    question,
    docs,
    bm25,
    vector,
    reranker,
    settings,
):
    started = time.perf_counter()

    route, csv_source = detect_route(question)

    contexts = []
    sources = []
    tools = []

    if route in ("RAG", "BOTH"):
        pdf_contexts, pdf_sources = retrieve_pdf(
            question,
            docs,
            bm25,
            vector,
            reranker,
            settings,
        )
        contexts.extend(pdf_contexts)
        sources.extend(pdf_sources)

    if route == "CSV" or (route == "BOTH" and csv_source):
        csv_contexts, csv_sources = retrieve_csv(
            question,
            csv_source,
        )
        contexts.extend(csv_contexts)
        sources.extend(csv_sources)

    if route == "SQL" or (route == "BOTH" and not csv_source):
        sql_contexts, sql_sources, tools = retrieve_sql(question)
        contexts.extend(sql_contexts)
        sources.extend(sql_sources)

    answer = generate_answer(question, contexts)

    elapsed = time.perf_counter() - started

    print("\n" + "=" * 65)
    print("DETECTED ROUTE:", route)
    print("=" * 65)
    print("\nANSWER")
    print("-" * 65)
    print(answer)

    print("\nDATA SOURCES")
    print("-" * 65)

    for source in sorted(set(sources)):
        print("-", source)

    if tools:
        print("\nSQL FUNCTION CALLS")
        print("-" * 65)

        for tool in tools:
            print(tool)

    print("\nRetrieved context sections:", len(contexts))
    print("Processing time:", round(elapsed, 2), "seconds")
    print("=" * 65)


def main():
    print("\n" + "=" * 65)
    print("       ENTERPRISE RAG - INTERACTIVE LIVE DEMO")
    print("=" * 65)

    settings = load_demo_config()

    print("\nLoading document indexes...")
    docs, bm25, vector = build_indexes(
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
    )

    print("Documents indexed:", len(docs))

    reranker = None

    if settings["use_reranker"]:
        print("\nLoading cross-encoder reranker...")
        reranker = load_reranker()

    print("\nDemo is ready!")
    print("\nExample questions:")
    print("1. What is the annual leave policy?")
    print("2. Who is eligible for parental leave?")
    print("3. What password practices are required by IT-110?")
    print("4. What is employee 101's annual leave balance in 2026?")
    print("5. What is employee 101's net pay for November 2026?")
    print("6. How many employees are in Engineering in employees.csv?")
    print("7. What is the leave policy and employee 101's balance?")
    print("\nType 'exit' to stop the demo.")

    while True:
        try:
            question = input("\nAsk your question: ").strip()

            if question.lower() in ("exit", "quit"):
                print("\nThank you for trying Enterprise RAG!")
                break

            if not question:
                print("Please enter a question.")
                continue

            answer_one_question(
                question,
                docs,
                bm25,
                vector,
                reranker,
                settings,
            )

        except KeyboardInterrupt:
            print("\n\nDemo stopped.")
            break

        except Exception as error:
            print("\nCould not process the question:", error)


if __name__ == "__main__":
    main()
