import json
import yaml
import pytest

from langchain_core.documents import Document

from src import task1, task2, task3, task4, task5, task6, task7


# -------------------------
# TASK 1: FILE HASHING
# -------------------------

def test_file_hash_is_consistent(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Enterprise RAG", encoding="utf-8")

    first_hash = task1.file_hash(file)
    second_hash = task1.file_hash(file)

    assert first_hash == second_hash


def test_file_hash_changes_when_content_changes(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("First version", encoding="utf-8")
    first_hash = task1.file_hash(file)

    file.write_text("Second version", encoding="utf-8")
    second_hash = task1.file_hash(file)

    assert first_hash != second_hash


# -------------------------
# TASK 2: SQL AND ROUTING
# -------------------------

def test_get_leave_balance():
    result = task2.get_leave_balance(101)

    assert result["tool"] == "get_leave_balance"
    assert result["result"] == 12


def test_get_payslip():
    result = task2.get_payslip(101, "2026-11")

    assert result["tool"] == "get_payslip"
    assert result["result"] == 75000


def test_count_employees():
    result = task2.count_employees("Engineering")

    assert result["tool"] == "count_employees"
    assert result["result"] == 2


def test_route_question_to_sql():
    assert task2.route_question("What is my leave balance?") == "SQL"


def test_route_question_to_rag():
    assert task2.route_question("What is the parental leave policy?") == "RAG"


def test_route_question_to_both():
    question = "What is my leave balance and what is the leave policy?"
    assert task2.route_question(question) == "BOTH"


# -------------------------
# TASK 3: BASELINE RETRIEVAL
# -------------------------

def test_tokenize():
    assert task3.tokenize("Annual Leave POLICY 2026!") == [
        "annual", "leave", "policy", "2026"
    ]


def test_source_name():
    doc = Document(
        page_content="Policy content",
        metadata={"file_name": "HR-204_Leave_Policy.pdf"}
    )

    assert task3.source_name(doc) == "HR-204_Leave_Policy.pdf"


def test_evaluate_hit_found():
    doc = Document(
        page_content="Policy content",
        metadata={"file_name": "HR-204_Leave_Policy.pdf"}
    )

    assert task3.evaluate_hit(
        [doc], "HR-204_Leave_Policy.pdf"
    ) is True


def test_evaluate_hit_not_found():
    doc = Document(
        page_content="Policy content",
        metadata={"file_name": "HR-204_Leave_Policy.pdf"}
    )

    assert task3.evaluate_hit(
        [doc], "HR-310_Parental_Leave.pdf"
    ) is False


def test_evaluate_hit_without_expected_source():
    assert task3.evaluate_hit([], None) is None


# -------------------------
# TASK 4: HYBRID RETRIEVAL
# -------------------------

def test_document_key():
    doc = Document(
        page_content="Annual leave policy",
        metadata={
            "file_name": "HR-204_Leave_Policy.pdf",
            "page": 1,
            "row": None
        }
    )

    assert task4.document_key(doc) == (
        "Annual leave policy",
        "HR-204_Leave_Policy.pdf",
        1,
        None
    )


def test_calculate_metrics():
    rows = [
        {"expected_source": "policy.pdf", "hybrid": True},
        {"expected_source": "security.pdf", "hybrid": False},
        {"expected_source": "Not available", "hybrid": False},
    ]

    result = task4.calculate_metrics(rows, "hybrid")

    assert result["hits"] == 1
    assert result["total"] == 2
    assert result["hit_rate"] == 0.5


def test_calculate_metrics_with_no_supported_questions():
    rows = [
        {"expected_source": "Not available", "hybrid": False}
    ]

    result = task4.calculate_metrics(rows, "hybrid")

    assert result == {"hits": 0, "total": 0, "hit_rate": 0}


# -------------------------
# TASK 5: RERANKING
# -------------------------

def test_find_correct_rank():
    documents = [
        Document(page_content="First", metadata={"file_name": "other.pdf"}),
        Document(page_content="Second", metadata={"file_name": "policy.pdf"}),
    ]

    assert task5.find_correct_rank(documents, "policy.pdf") == 2


def test_find_correct_rank_not_found():
    documents = [
        Document(page_content="First", metadata={"file_name": "other.pdf"})
    ]

    assert task5.find_correct_rank(documents, "policy.pdf") is None


def test_find_correct_rank_without_expected_source():
    assert task5.find_correct_rank([], None) is None


# -------------------------
# TASK 6: CONFIGURATION
# -------------------------

def test_load_config():
    config = task6.load_config()

    assert "retrieval" in config
    assert config["retrieval"]["use_bm25"] is True
    assert config["retrieval"]["use_vector"] is True


def test_load_config_rejects_both_retrievers_disabled(tmp_path, monkeypatch):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump({
            "retrieval": {
                "use_bm25": False,
                "use_vector": False
            }
        }),
        encoding="utf-8"
    )

    monkeypatch.setattr(task6, "CONFIG_PATH", config_file)

    with pytest.raises(ValueError, match="At least one retrieval method"):
        task6.load_config()


# -------------------------
# TASK 7: GOLDEN DATASET
# -------------------------

def test_golden_dataset_validation():
    records = task7.validate_dataset()

    assert len(records) == 30
    assert all(
        {"question", "ground_truth", "source", "page"}.issubset(record)
        for record in records
    )


def test_golden_dataset_questions_are_unique():
    records = task7.validate_dataset()
    questions = [record["question"] for record in records]

    assert len(questions) == len(set(questions))
