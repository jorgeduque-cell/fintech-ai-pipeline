"""Shared helpers for run.py. The queries carry no labels: grading happens elsewhere."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_queries(path):
    """Load the evaluation queries and check the IDs and queries are unique and nonempty."""
    queries = json.loads(Path(path).read_text())
    ids = [q["id"] for q in queries]
    texts = [q["query"].strip().casefold() for q in queries]
    if len(set(ids)) != len(ids) or len(set(texts)) != len(texts) or not all(texts):
        raise ValueError("Query IDs and nonempty queries must be unique")
    return queries


def case_hash(case):
    """SHA-256 of a query's id and text, so the grader can tell if either was edited."""
    public = {"id": case["id"], "query": case["query"]}
    return hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
