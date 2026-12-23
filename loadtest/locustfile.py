"""Locust load test for the OIP server.

Traffic mix (weights): single-row inference 10, 32-row batch 2, model metadata 1,
readiness 1. Every response is validated, so a wrong answer counts as a failure.

Load profile is selected with LOAD_SHAPE:
  * unset  - constant number of users given by -u/-r/-t on the command line;
  * "step" - staircase: +STEP_USERS users every STEP_SECONDS up to MAX_USERS,
             used to find the saturation point.

See loadtest/run.sh for the exact commands used in the report.
"""

import os
import random

from locust import FastHttpUser, LoadTestShape, constant, task

MODEL = os.environ.get("MODEL_NAME", "calories")
INFER = f"/v2/models/{MODEL}/infer"


def random_row() -> list[float]:
    return [
        float(random.randint(0, 1)),  # Gender
        round(random.uniform(20, 79), 1),  # Age
        round(random.uniform(150, 200), 1),  # Height
        round(random.uniform(50, 110), 1),  # Weight
        round(random.uniform(1, 30), 1),  # Duration
        round(random.uniform(70, 128), 1),  # Heart_Rate
        round(random.uniform(37.5, 41.0), 1),  # Body_Temp
    ]


def infer_payload(batch: int) -> dict:
    data = [v for _ in range(batch) for v in random_row()]
    return {"inputs": [{"name": "features", "shape": [batch, 7], "datatype": "FP32", "data": data}]}


class OIPUser(FastHttpUser):
    # Closed loop without think time: each user sends the next request as soon as
    # the previous one is answered, so the number of users = concurrency.
    wait_time = constant(0)

    def _infer(self, batch: int, name: str) -> None:
        with self.client.post(
            INFER, json=infer_payload(batch), name=name, catch_response=True
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
                return
            out = resp.json()["outputs"][0]
            if out["shape"] != [batch, 1] or len(out["data"]) != batch:
                resp.failure(f"unexpected output shape {out['shape']}")

    @task(10)
    def infer_single(self) -> None:
        self._infer(1, "POST infer [batch=1]")

    @task(2)
    def infer_batch(self) -> None:
        self._infer(32, "POST infer [batch=32]")

    @task(1)
    def metadata(self) -> None:
        self.client.get(f"/v2/models/{MODEL}", name="GET model metadata")

    @task(1)
    def ready(self) -> None:
        self.client.get("/v2/health/ready", name="GET health/ready")


if os.environ.get("LOAD_SHAPE") == "step":

    class StepLoad(LoadTestShape):
        """Staircase load: find the knee of the latency/throughput curve."""

        step_users = int(os.environ.get("STEP_USERS", "16"))
        step_seconds = int(os.environ.get("STEP_SECONDS", "30"))
        max_users = int(os.environ.get("MAX_USERS", "256"))

        def tick(self):
            run_time = self.get_run_time()
            n_steps = self.max_users // self.step_users
            if run_time >= n_steps * self.step_seconds:
                return None
            users = self.step_users * (int(run_time // self.step_seconds) + 1)
            return users, self.step_users
