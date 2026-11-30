import pytest

VALID = {"tenure_months": 12, "monthly_charges_usd": 70}
JSON_HEADERS = {"Content-Type": "application/json"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_ready_and_model_info(client):
    assert client.get("/ready").json()["status"] == "ready"
    info = client.get("/model-info").json()
    assert info["model_version"] and info["features"] == ["tenure_months", "monthly_charges_usd"]


def test_predict_success(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["prediction"] in (0, 1)
    assert body["risk_level"] in ("low", "medium", "high")
    assert "x-request-id" in r.headers


@pytest.mark.parametrize("payload", [
    {"tenure_months": 0, "monthly_charges_usd": 0},
    {"tenure_months": 120, "monthly_charges_usd": 500},
    {"tenure_months": 12, "monthly_charges_usd": 70.5},
])
def test_boundary_and_float_charges_accepted(client, payload):
    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize("payload", [
    {"tenure_months": -1, "monthly_charges_usd": 70},
    {"tenure_months": 121, "monthly_charges_usd": 70},
    {"tenure_months": 12, "monthly_charges_usd": -0.01},
    {"tenure_months": 12, "monthly_charges_usd": 500.01},
])
def test_out_of_range_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


@pytest.mark.parametrize("payload", [
    {"monthly_charges_usd": 70},                                      # missing key
    {"tenure_months": 12},                                            # missing key
    {},                                                               # empty object
    {**VALID, "unexpected": 1},                                       # extra key
    {"tenure_months": "12", "monthly_charges_usd": 70},               # string
    {"tenure_months": 12, "monthly_charges_usd": "70"},               # string
    {"tenure_months": 12.5, "monthly_charges_usd": 70},               # float tenure
    {"tenure_months": True, "monthly_charges_usd": 70},               # bool
    {"tenure_months": None, "monthly_charges_usd": 70},               # null
    [1, 2],                                                           # wrong JSON type
])
def test_invalid_payloads_rejected(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert r.json()["detail"] == "Invalid request payload"


@pytest.mark.parametrize("raw", [
    '{"tenure_months":12,"monthly_charges_usd":Infinity}',
    '{"tenure_months":12,"monthly_charges_usd":-Infinity}',
    '{"tenure_months":12,"monthly_charges_usd":NaN}',
    '{"tenure_months":12,',                                            # malformed JSON
])
def test_infinity_nan_and_malformed_json_rejected(client, raw):
    r = client.post("/predict", content=raw, headers=JSON_HEADERS)
    assert r.status_code == 422


def test_error_response_does_not_echo_input(client):
    secret = "SECRET-VALUE-123"
    r = client.post("/predict", json={"tenure_months": secret, "monthly_charges_usd": 70})
    assert r.status_code == 422
    assert secret not in r.text


def test_oversized_body_rejected(client):
    r = client.post("/predict", content="x" * 5000, headers=JSON_HEADERS)
    assert r.status_code == 413


def test_wrong_method_is_405(client):
    assert client.get("/predict").status_code == 405


def test_503_when_model_not_loaded(client, monkeypatch):
    monkeypatch.setattr(client.app.state, "model", None)
    assert client.get("/health").status_code == 200       # liveness unaffected
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json=VALID).status_code == 503


def test_unexpected_error_returns_clean_500(lenient_client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("internal details must not leak")

    monkeypatch.setattr(lenient_client.app.state.model, "predict", boom)
    r = lenient_client.post("/predict", json=VALID)
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal server error"}
