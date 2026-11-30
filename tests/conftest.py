import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


@pytest.fixture(scope="session", autouse=True)
def ensure_model_artifact():
    """Train the model if the artifact is missing (e.g. fresh CI checkout)."""
    s = get_settings()
    if not (s.model_path.exists() and s.metadata_path.exists()):
        from scripts.train_model import main
        main()


@pytest.fixture()
def client():
    with TestClient(app) as c:  # `with` runs the lifespan, which loads the model
        yield c


@pytest.fixture()
def lenient_client():
    """Returns 500 responses instead of re-raising server exceptions."""
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
