"""Feature store lookups, tested against a tiny in-process RESP server."""

import json
import socket
import socketserver
import threading
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.config import Settings
from app.main import create_app

from .conftest import EXPECTED_A, MODEL_PATH, ROW_A, ROW_B, make_request

INFER = "/v2/models/calories/infer"
PASSWORD = "s3cret with spaces\r\n"
PROFILE_A = {"Gender": 1, "Age": 28, "Height": 175, "Weight": 72}


class FakeRedis(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, data):
        super().__init__(("127.0.0.1", 0), Handler)
        self.data = data
        self.commands = []


class Handler(socketserver.StreamRequestHandler):
    def read_command(self):
        head = self.rfile.readline()
        if not head:
            return None
        args = []
        for _ in range(int(head[1:])):
            size = int(self.rfile.readline()[1:])
            args.append(self.rfile.read(size + 2)[:-2].decode())
        return args

    def handle(self):
        authenticated = False
        while command := self.read_command():
            self.server.commands.append(command[0])
            if command[0] == "AUTH":
                authenticated = command[1] == PASSWORD
                reply = b"+OK\r\n" if authenticated else b"-WRONGPASS invalid password\r\n"
            elif not authenticated:
                reply = b"-NOAUTH Authentication required.\r\n"
            else:
                value = self.server.data.get(command[1])
                reply = b"$-1\r\n" if value is None else b"$%d\r\n%s\r\n" % (len(value), value)
            self.wfile.write(reply)


@pytest.fixture
def redis():
    with FakeRedis({"features:user-1": json.dumps(PROFILE_A).encode()}) as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield server
        server.shutdown()


@contextmanager
def client_for(port, password=PASSWORD):
    settings = Settings(
        model_path=MODEL_PATH,
        feature_db_host="127.0.0.1",
        feature_db_port=port,
        feature_db_password=password,
    )
    with TestClient(create_app(settings), raise_server_exceptions=False) as c:
        yield c


def infer(client, user_id, data=ROW_A):
    return client.post(INFER, json={**make_request(data), "parameters": {"user_id": user_id}})


def test_stored_features_replace_request_columns(redis):
    # Same workout, someone else's profile in the request: the stored one must win.
    request_row = [0, 60, 150, 100, *ROW_A[4:]]
    with client_for(redis.server_address[1]) as client:
        r = infer(client, "user-1", request_row)
        without_store = client.post(INFER, json=make_request(request_row))
    assert r.status_code == 200, r.text
    assert r.json()["outputs"][0]["data"] == pytest.approx([EXPECTED_A], abs=0.01)
    assert without_store.json()["outputs"][0]["data"] != r.json()["outputs"][0]["data"]


def test_changed_feature_changes_prediction(redis):
    with client_for(redis.server_address[1]) as client:
        before = infer(client, "user-1").json()["outputs"]
        redis.data["features:user-1"] = json.dumps({**PROFILE_A, "Age": 60}).encode()
        after = infer(client, "user-1").json()["outputs"]
    assert before != after


def test_stored_features_apply_to_every_row(redis):
    row_b_with_profile = [*PROFILE_A.values(), *ROW_B[4:]]
    with client_for(redis.server_address[1]) as client:
        got = infer(client, "user-1", ROW_A + ROW_B).json()["outputs"]
        expected = client.post(INFER, json=make_request(ROW_A + row_b_with_profile)).json()
    assert got == expected["outputs"]


def test_request_without_user_id_does_not_touch_the_store(redis):
    with client_for(redis.server_address[1]) as client:
        r = client.post(INFER, json={**make_request(ROW_A), "parameters": {"other": 1}})
    assert r.status_code == 200
    assert redis.commands == []


def test_unknown_user_is_404(redis):
    with client_for(redis.server_address[1]) as client:
        r = infer(client, "nobody")
    assert r.status_code == 404 and "nobody" in r.json()["error"]


@pytest.mark.parametrize("user_id", ["", "a" * 65, "a b", "a\r\nDEL x", "юзер", 1, True, 1.5])
def test_invalid_user_id_is_400(redis, user_id):
    with client_for(redis.server_address[1]) as client:
        r = infer(client, user_id)
    assert r.status_code == 400 and "user_id" in r.json()["error"]
    assert redis.commands == []


def test_user_id_without_configured_store_is_400(client):
    r = infer(client, "user-1")
    assert r.status_code == 400 and "not configured" in r.json()["error"]


@pytest.mark.parametrize("password", ["wrong", None])
def test_bad_credentials_are_503_and_do_not_leak(redis, password):
    with client_for(redis.server_address[1], password) as client:
        r = infer(client, "user-1")
    assert r.status_code == 503
    assert PASSWORD not in r.text and "wrong" not in r.text


def test_unreachable_store_is_503_but_the_server_stays_ready():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        closed_port = s.getsockname()[1]
    with client_for(closed_port) as client:
        assert infer(client, "user-1").status_code == 503
        assert client.get("/v2/health/ready").status_code == 200
        assert client.post(INFER, json=make_request(ROW_A)).status_code == 200


def test_silent_store_times_out_as_503():
    with (
        socket.create_server(("127.0.0.1", 0)) as silent,
        client_for(silent.getsockname()[1]) as client,
    ):
        r = infer(client, "user-1")
    assert r.status_code == 503 and "timed out" in r.json()["error"]


@pytest.mark.parametrize(
    "value",
    [
        b"not json",
        b"\xff\xfe",
        b"[1, 2]",
        b"{}",
        b'{"Unknown": 1}',
        b'{"Age": "28"}',
        b'{"Age": true}',
        b'{"Age": NaN}',
        b'{"Age": 1e39}',
        b'{"Age": -Infinity}',
        b'{"Age": 1' + b"0" * 400 + b"}",
        b"[" * 60_000,
        b"1" * 70_000,
    ],
)
def test_malformed_stored_value_is_503(redis, value):
    redis.data["features:user-1"] = value
    with client_for(redis.server_address[1]) as client:
        assert infer(client, "user-1").status_code == 503


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("FEATURE_DB_HOST", "db")
    monkeypatch.setenv("FEATURE_DB_PASSWORD", PASSWORD)
    settings = Settings.from_env()
    assert (settings.feature_db_host, settings.feature_db_port) == ("db", 6379)
    assert settings.feature_db_password == PASSWORD
    assert "s3cret" not in repr(settings)


def test_model_metadata_reports_server_version(client):
    parameters = client.get("/v2/models/calories").json()["parameters"]
    assert parameters["server_version"] == __version__
