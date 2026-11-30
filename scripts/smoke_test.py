"""Smoke-test a running API (local or your public URL). Standard library only.

    python scripts/smoke_test.py http://localhost:8000
    python scripts/smoke_test.py https://your-app.onrender.com
"""
import json
import sys
import urllib.error
import urllib.request

base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")


def call(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


checks = [
    ("GET /health", call("GET", "/health"), 200),
    ("GET /ready", call("GET", "/ready"), 200),
    ("POST /predict (valid)", call("POST", "/predict", {"tenure_months": 12, "monthly_charges_usd": 70}), 200),
    ("POST /predict (string)", call("POST", "/predict", {"tenure_months": "12", "monthly_charges_usd": 70}), 422),
    ("POST /predict (extra key)", call("POST", "/predict", {"tenure_months": 12, "monthly_charges_usd": 70, "x": 1}), 422),
    ("POST /predict (out of range)", call("POST", "/predict", {"tenure_months": 999, "monthly_charges_usd": 70}), 422),
]
failed = 0
for name, (status, body), expected in checks:
    ok = status == expected
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: HTTP {status} (expected {expected})")
sys.exit(1 if failed else 0)
