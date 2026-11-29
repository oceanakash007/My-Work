"""HTTP load test with Locust: `pip install 'docrag[loadtest]'` then
`locust -f locustfile.py --host http://localhost:8000`.

The in-process benchmark (`dr loadtest`) measures the pipeline; this measures
the deployed service -- serialisation, the web server, auth and rate limiting
included. Both numbers matter and they are not the same number.
"""

from __future__ import annotations

import os
import random

from locust import HttpUser, between, task

TOKEN = os.environ.get("DOCRAG_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}

SINGLE = [
    "What is the monthly fee?",
    "How many days' notice is required to terminate for breach?",
    "Which state's law governs the agreement?",
    "What availability does the vendor commit to?",
    "How long must confidentiality obligations survive?",
]
FILTERED = [
    ("What happens to customer data on termination?", {"doc_types": ["contract"]}),
    ("How often is the policy reviewed?", {"doc_types": ["policy"]}),
]
COMPARATIVE = [
    ("Compare the termination notice periods across all vendor contracts", {"year_from": 2025}),
    ("Which contracts allow termination for convenience?", {"departments": ["Security"]}),
]


class Reader(HttpUser):
    wait_time = between(0.2, 1.0)

    @task(6)
    def single(self) -> None:
        self.client.post("/query", json={"question": random.choice(SINGLE)}, headers=HEADERS, name="/query single")

    @task(3)
    def filtered(self) -> None:
        q, f = random.choice(FILTERED)
        self.client.post("/query", json={"question": q, "filter": f}, headers=HEADERS, name="/query filtered")

    @task(1)
    def comparative(self) -> None:
        q, f = random.choice(COMPARATIVE)
        self.client.post("/query", json={"question": q, "filter": f}, headers=HEADERS, name="/query comparative")

    @task(1)
    def health(self) -> None:
        self.client.get("/health", name="/health")
