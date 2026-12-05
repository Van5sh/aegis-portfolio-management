"""Load test for the Aegis API.

    uvicorn src.api.main:app --port 8000 &
    locust -f scripts/locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 60s
"""
import random

from locust import HttpUser, between, task

CLIENTS = [f"C{i:03d}" for i in range(1, 51)]
ASSETS = ["US_LARGE", "GOV_BOND", "CORP_BOND", "GOLD", "CRYPTO", "TECH"]


class AegisUser(HttpUser):
    wait_time = between(0.05, 0.3)

    @task(4)
    def client_detail(self):
        self.client.get(f"/clients/{random.choice(CLIENTS)}", name="/clients/[id]")

    @task(2)
    def snapshots(self):
        self.client.get(f"/clients/{random.choice(CLIENTS)}/snapshots?every=5", name="/clients/[id]/snapshots")

    @task(3)
    def evaluate_proposal(self):
        body = {"client_id": random.choice(CLIENTS),
                "orders": [{"asset": random.choice(ASSETS), "side": random.choice(["BUY", "SELL"]),
                            "quantity": random.uniform(1, 500)}]}
        self.client.post("/proposals/evaluate", json=body, name="/proposals/evaluate")

    @task(1)
    def invariants(self):
        self.client.get("/invariants")
