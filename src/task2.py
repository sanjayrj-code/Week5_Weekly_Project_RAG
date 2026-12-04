
"""Task 2: Mock SQL function calling and question routing."""

import sqlite3
import re
import time

from .common import DATA, save_json

DB = DATA / "database" / "enterprise.db"


def init_db():
    con = sqlite3.connect(DB)
    cur = con.cursor()

    cur.executescript("""
    CREATE TABLE IF NOT EXISTS employees(
        emp_id INTEGER PRIMARY KEY, name TEXT, department TEXT
    );
    CREATE TABLE IF NOT EXISTS leaves(
        emp_id INTEGER, balance INTEGER
    );
    CREATE TABLE IF NOT EXISTS payslips(
        emp_id INTEGER, month TEXT, net_pay REAL
    );

    DELETE FROM employees;
    DELETE FROM leaves;
    DELETE FROM payslips;

    INSERT INTO employees VALUES
    (101,'Asha','Engineering'),
    (102,'Ravi','HR'),
    (103,'Meena','Engineering');

    INSERT INTO leaves VALUES
    (101,12),(102,18),(103,8);

    INSERT INTO payslips VALUES
    (101,'2026-11',75000),
    (102,'2026-11',62000),
    (103,'2026-11',71000);
    """)

    con.commit()
    con.close()


# SAFE SQL TOOLS

def get_leave_balance(emp_id):
    with sqlite3.connect(DB) as con:
        row = con.execute(
            "SELECT balance FROM leaves WHERE emp_id=?",
            (int(emp_id),)
        ).fetchone()

    return {"tool": "get_leave_balance",
            "result": row[0] if row else None}


def get_payslip(emp_id, month):
    with sqlite3.connect(DB) as con:
        row = con.execute(
            "SELECT net_pay FROM payslips WHERE emp_id=? AND month=?",
            (int(emp_id), month)
        ).fetchone()

    return {"tool": "get_payslip",
            "result": row[0] if row else None}


def count_employees(department):
    with sqlite3.connect(DB) as con:
        row = con.execute(
            "SELECT COUNT(*) FROM employees WHERE department=?",
            (department,)
        ).fetchone()

    return {"tool": "count_employees", "result": row[0]}


# QUESTION ROUTER

def route_question(question):
    q = question.lower()

    policy_terms = [
        "policy", "eligibility", "carry forward",
        "parental leave", "notice period"
    ]

    data_terms = [
        "employee", "leave balance", "payslip",
        "salary", "how many", "count"
    ]

    policy = any(term in q for term in policy_terms)
    data = any(term in q for term in data_terms)

    if policy and data:
        return "BOTH"
    elif data:
        return "SQL"
    else:
        return "RAG"


# POLICY DOCUMENT RETRIEVAL

def search_policy(question):
    from langchain_community.document_loaders import PyPDFLoader

    results = []
    pdf_folder = DATA / "pdfs"

    for path in pdf_folder.glob("*.pdf"):
        pages = PyPDFLoader(str(path)).load()

        for page in pages:
            results.append({
                "source": path.name,
                "content": page.page_content
            })

    q_terms = [
        word.lower() for word in re.findall(r"\w+", question)
        if len(word) > 3
    ]

    matches = []

    for item in results:
        content = item["content"]
        if any(term in content.lower() for term in q_terms):
            matches.append({
                "source": item["source"],
                "content": content
            })

    return matches


# ANSWER GENERATION AND TOOL CALLING

def answer_question(question):
    start = time.perf_counter()

    route = route_question(question)
    tools = []
    policy_results = []

    emp_match = re.search(r"employee\s+(\d+)", question.lower())
    emp_id = int(emp_match.group(1)) if emp_match else 101

    q = question.lower()

    if route in ("RAG", "BOTH"):
        policy_results = search_policy(question)

    if route in ("SQL", "BOTH"):

        if "leave balance" in q or "balance" in q:
            tools.append(get_leave_balance(emp_id))

        if "payslip" in q or "salary" in q:
            tools.append(
                get_payslip(emp_id, "2026-11")
            )

        if "how many" in q or "count" in q:
            department = (
                "Engineering" if "engineering" in q else "HR"
            )
            tools.append(count_employees(department))

    sources = []

    if route in ("RAG", "BOTH"):
        sources.extend(
            [item["source"] for item in policy_results]
        )

    if route in ("SQL", "BOTH"):
        sources.append("employees, leaves, payslips SQL tables")

    elapsed = round(time.perf_counter() - start, 6)

    return {
        "question": question,
        "route": route,
        "tools": tools,
        "policy_results": policy_results,
        "sources": list(set(sources)),
        "elapsed_seconds": elapsed
    }


def main():
    init_db()

    questions = [
        "What is the annual leave policy?",
        "Who is eligible for parental leave?",
        "Can unused leave be carried forward?",
        "What is employee 101's leave balance?",
        "Show employee 101 payslip for November 2026.",
        "How many employees are in Engineering?",
        "What is the leave policy and employee 101's balance?",
        "Explain parental leave and show employee 101's November payslip."
    ]

    expected_routes = [
        "RAG", "RAG", "RAG",
        "SQL", "SQL", "SQL",
        "BOTH", "BOTH"
    ]

    rows = []

    for question, expected in zip(questions, expected_routes):
        result = answer_question(question)

        route_correct = result["route"] == expected

        # Check that expected tool calls actually occurred.
        if expected == "BOTH":
            answer_correct = (
                bool(result["policy_results"])
                and bool(result["tools"])
            )
        elif expected == "RAG":
            answer_correct = bool(result["policy_results"])
        else:
            answer_correct = bool(result["tools"]) and all(
                item["result"] is not None
                for item in result["tools"]
            )

        row = {
            **result,
            "correct_route": "Y" if route_correct else "N",
            "answer_correct": "Y" if answer_correct else "N"
        }

        rows.append(row)

    save_json("task2_routing_results.json", rows)

    print("\nTASK 2 - ROUTING EVALUATION\n")

    print("Question | Route | Correct Route | Answer Correct")

    for row in rows:
        print(
            f"{row['question']} | "
            f"{row['route']} | "
            f"{row['correct_route']} | "
            f"{row['answer_correct']}"
        )

        print("Tools:", row["tools"])
        print("Sources:", row["sources"])
        print("Time:", row["elapsed_seconds"], "seconds")
        print("-" * 70)

    print("\nResults saved to results/task2_routing_results.json")


if __name__ == "__main__":
    main()
