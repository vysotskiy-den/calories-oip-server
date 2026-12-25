"""Open Inference Protocol v2 REST contract."""

import pytest

from .conftest import EXPECTED_A, EXPECTED_B, ROW_A, ROW_B, make_request

INFER = "/v2/models/calories/infer"
INFER_V1 = "/v2/models/calories/versions/1/infer"


# ------------------------------------------------------------------ health/metadata


def test_server_live(client):
    r = client.get("/v2/health/live")
    assert r.status_code == 200 and r.json() == {"live": True}


def test_server_ready(client):
    r = client.get("/v2/health/ready")
    assert r.status_code == 200 and r.json() == {"ready": True}


@pytest.mark.parametrize(
    "url", ["/v2/models/calories/ready", "/v2/models/calories/versions/1/ready"]
)
def test_model_ready(client, url):
    r = client.get(url)
    assert r.status_code == 200 and r.json() == {"name": "calories", "ready": True}


def test_server_metadata(client):
    body = client.get("/v2").json()
    assert body["name"] == "calories-oip-server"
    assert isinstance(body["version"], str) and body["extensions"] == []


@pytest.mark.parametrize("url", ["/v2/models/calories", "/v2/models/calories/versions/1"])
def test_model_metadata(client, url):
    r = client.get(url)
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "calories"
    assert body["versions"] == ["1"]
    assert body["platform"] == "onnx"
    assert body["inputs"] == [{"name": "features", "datatype": "FP32", "shape": [-1, 7]}]
    assert body["outputs"] == [{"name": "calories", "datatype": "FP32", "shape": [-1, 1]}]


@pytest.mark.parametrize(
    "url",
    [
        "/v2/models/unknown",
        "/v2/models/unknown/ready",
        "/v2/models/calories/versions/2",
        "/v2/models/calories/versions/2/ready",
        "/v2/models/unknown/versions/1",
    ],
)
def test_unknown_model_or_version_is_404(client, url):
    r = client.get(url)
    assert r.status_code == 404
    assert "error" in r.json()


# ------------------------------------------------------------------ inference


@pytest.mark.parametrize("url", [INFER, INFER_V1])
def test_infer_flat(client, url):
    payload = make_request(ROW_A + ROW_B)
    payload["id"] = "req-42"
    r = client.post(url, json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_name"] == "calories"
    assert body["model_version"] == "1"
    assert body["id"] == "req-42"
    (out,) = body["outputs"]
    assert out["name"] == "calories" and out["datatype"] == "FP32" and out["shape"] == [2, 1]
    assert out["data"] == pytest.approx([EXPECTED_A, EXPECTED_B], abs=0.01)


def test_infer_nested_equals_flat(client):
    flat = client.post(INFER, json=make_request(ROW_A + ROW_B)).json()
    nested = client.post(INFER, json=make_request([ROW_A, ROW_B], shape=[2, 7])).json()
    assert flat["outputs"] == nested["outputs"]


def test_infer_without_id_omits_it(client):
    body = client.post(INFER, json=make_request(ROW_A)).json()
    assert "id" not in body


def test_infer_requested_output(client):
    payload = make_request(ROW_A)
    payload["outputs"] = [{"name": "calories"}, {"name": "calories"}]
    r = client.post(INFER, json=payload)
    assert r.status_code == 200
    assert [o["name"] for o in r.json()["outputs"]] == ["calories"]


def test_infer_parameters_accepted(client):
    payload = make_request(ROW_A)
    payload["parameters"] = {"a": 1, "b": "x", "c": True, "d": 1.5}
    payload["inputs"][0]["parameters"] = {"content_type": "np"}
    assert client.post(INFER, json=payload).status_code == 200


def test_infer_max_batch(client, settings):
    n = settings.max_batch_size
    r = client.post(INFER, json=make_request(ROW_A * n))
    assert r.status_code == 200
    assert r.json()["outputs"][0]["shape"] == [n, 1]


def test_infer_extreme_but_valid_values(client):
    r = client.post(INFER, json=make_request([3.4e38] * 7 + [-3.4e38] * 7))
    assert r.status_code == 200
    assert len(r.json()["outputs"][0]["data"]) == 2


def tensor(**fields):
    base = {"name": "features", "shape": [1, 7], "datatype": "FP32", "data": ROW_A}
    base.update(fields)
    return {"inputs": [base]}


BAD_REQUESTS = {
    "empty object": {},
    "inputs not a list": {"inputs": {"name": "features"}},
    "no inputs": {"inputs": []},
    "two inputs": {"inputs": tensor()["inputs"] * 2},
    "missing data": {"inputs": [{"name": "features", "shape": [1, 7], "datatype": "FP32"}]},
    "missing shape": {"inputs": [{"name": "features", "datatype": "FP32", "data": ROW_A}]},
    "wrong name": tensor(name="x"),
    "wrong datatype": tensor(datatype="FP64"),
    "lowercase datatype": tensor(datatype="fp32"),
    "too few values": tensor(data=ROW_A[:6]),
    "too many values": tensor(data=[*ROW_A, 1]),
    "shape/data mismatch": tensor(shape=[2, 7]),
    "nested rows mismatch": tensor(data=[ROW_A, ROW_B]),
    "ragged nested": tensor(shape=[2, 7], data=[ROW_A, ROW_B[:6]]),
    "mixed flat/nested": tensor(data=[ROW_A, *ROW_B[:6]]),
    "wrong width": tensor(shape=[1, 8], data=[*ROW_A, 1]),
    "rank 1 shape": tensor(shape=[7]),
    "rank 3 shape": tensor(shape=[1, 7, 1]),
    "zero batch": tensor(shape=[0, 7], data=[]),
    "negative batch": tensor(shape=[-1, 7]),
    "batch too large": tensor(shape=[1025, 7], data=ROW_A * 1025),
    "float shape": tensor(shape=[1.5, 7]),
    "string shape": tensor(shape=["1", "7"]),
    "bool shape": tensor(shape=[True, 7]),
    "string values": tensor(data=[str(v) for v in ROW_A]),
    "bool values": tensor(data=[True] * 7),
    "null values": tensor(data=[None] * 7),
    "object values": tensor(data=[{}] * 7),
    "value above fp32": tensor(data=[1e39, *ROW_A[1:]]),
    "id not string": {**tensor(), "id": 5},
    "unknown output": {**tensor(), "outputs": [{"name": "nope"}]},
    "parameters not object": {**tensor(), "parameters": [1, 2]},
    "parameter value object": {**tensor(), "parameters": {"a": {"b": 1}}},
}


@pytest.mark.parametrize("payload", BAD_REQUESTS.values(), ids=BAD_REQUESTS.keys())
def test_invalid_request_is_400(client, payload):
    r = client.post(INFER, json=payload)
    assert r.status_code == 400, r.text
    assert r.headers["content-type"] == "application/json"
    assert isinstance(r.json()["error"], str) and r.json()["error"]


RAW_BODIES = {
    "nan": b'{"inputs":[{"name":"features","shape":[1,7],"datatype":"FP32",'
    b'"data":[NaN,1,1,1,1,1,1]}]}',
    "infinity": b'{"inputs":[{"name":"features","shape":[1,7],"datatype":"FP32",'
    b'"data":[Infinity,1,1,1,1,1,1]}]}',
    "truncated json": b'{"inputs": [',
    "not json": b"hello",
    "invalid utf-8": b"\xff\xfe\xfd",
    "deep nesting": b"[" * 100_000,
    "huge integer": b'{"id": 1' + b"0" * 5000 + b"}",
    "json null": b"null",
    "json array": b"[]",
    "json string": b'"s"',
    "empty body": b"",
}


@pytest.mark.parametrize("body", RAW_BODIES.values(), ids=RAW_BODIES.keys())
def test_malformed_body_is_400(client, body):
    r = client.post(INFER, content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400, r.text
    assert "error" in r.json()


def test_wrong_content_type_is_400(client):
    r = client.post(INFER, content=b"a,b,c", headers={"content-type": "text/csv"})
    assert r.status_code == 400


def test_body_too_large_is_413(client, settings):
    big = b" " * (settings.max_body_bytes + 1)
    r = client.post(INFER, content=big, headers={"content-type": "application/json"})
    assert r.status_code == 413
    assert "error" in r.json()


def test_chunked_body_too_large_is_413(client, settings):
    chunk = b" " * 65536

    def chunks():
        for _ in range(settings.max_body_bytes // len(chunk) + 2):
            yield chunk

    r = client.post(INFER, content=chunks(), headers={"content-type": "application/json"})
    assert r.status_code == 413
    assert "error" in r.json()


@pytest.mark.parametrize(
    "url",
    ["/v2/models/unknown/infer", "/v2/models/calories/versions/2/infer"],
)
def test_infer_unknown_model_is_404(client, url):
    r = client.post(url, json=make_request(ROW_A))
    assert r.status_code == 404
    assert "error" in r.json()


def test_unknown_route_is_404_json(client):
    r = client.get("/nope")
    assert r.status_code == 404 and "error" in r.json()


def test_wrong_method_is_405_json(client):
    r = client.get(INFER)
    assert r.status_code == 405
    assert "POST" in r.headers["allow"]
    assert "error" in r.json()


# ------------------------------------------------------------------ OpenAPI


def test_openapi_describes_exact_signature(client):
    spec = client.get("/openapi.json").json()
    schemas = spec["components"]["schemas"]
    assert "HTTPValidationError" not in schemas
    tensor_schema = schemas["InferenceRequestInput"]
    assert tensor_schema["properties"]["name"]["const"] == "features"
    assert tensor_schema["properties"]["datatype"]["const"] == "FP32"
    assert tensor_schema["properties"]["shape"]["prefixItems"][1]["const"] == 7
    post = spec["paths"]["/v2/models/{model_name}/infer"]["post"]
    assert set(post["responses"]) == {"200", "400", "404", "413", "503"}
    (param,) = post["parameters"]
    assert param["schema"]["enum"] == ["calories"]


def test_openapi_example_is_valid(client):
    spec = client.get("/openapi.json").json()
    (example,) = spec["components"]["schemas"]["InferenceRequest"]["examples"]
    assert client.post(INFER, json=example).status_code == 200
