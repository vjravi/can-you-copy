import io
import math
import struct
import time
import wave

import pytest
from fastapi.testclient import TestClient

from cyc.config import REPO, Settings
from cyc.main import create_app


def wav_bytes(seconds: float = 4.0, rate: int = 22050, pitch: float = 220.0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = int(seconds * rate)
        samples = (int(8000 * math.sin(2 * math.pi * pitch * i / rate)) for i in range(frames))
        w.writeframes(struct.pack(f"<{frames}h", *samples))
    return buffer.getvalue()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        web_dir=REPO / "web",
        worker_dir=REPO / "worker",
        sentences_dir=REPO / "sentences",
        allowed_hosts=("localhost", "127.0.0.1", "[::1]", "testserver"),
        accel="cpu",
        threads=2,
        fake_models=True,
        hf_token=None,
    )


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client


class Api:
    """Shortcuts for the steps most tests need."""

    def __init__(self, client: TestClient):
        self.client = client

    def character(self, consent: bool = True, name: str = "Me") -> dict:
        response = self.client.post("/api/characters", json={"name": name, "consent": consent})
        assert response.status_code == 201, response.text
        return response.json()

    def add_clip(self, set_id: str, position: int, transcript: str, data: bytes | None = None):
        return self.client.post(
            f"/api/sets/{set_id}/clips",
            files={"audio": ("../../evil name.wav", data or wav_bytes(), "audio/wav")},
            data={"transcript": transcript, "position": str(position)},
        )

    def set(
        self, sentences: list[str], language: str = "de", consent: bool = True, character=None
    ) -> dict:
        character = character or self.character(consent)
        body = {"character_id": character["id"], "language": language, "source": "record"}
        created = self.client.post("/api/sets", json=body).json()
        for i, sentence in enumerate(sentences):
            response = self.add_clip(created["id"], i, sentence)
            assert response.status_code == 201, response.text
        return self.client.get(f"/api/sets/{created['id']}").json()

    def start(self, set_id: str, model_ids: list[str], **extra):
        return self.client.post(
            "/api/runs", json={"set_id": set_id, "model_ids": model_ids, **extra}
        )

    def wait(self, run_id: str, timeout: float = 90) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            run = self.client.get(f"/api/runs/{run_id}").json()
            if run["status"] not in ("queued", "running"):
                return run
            time.sleep(0.1)
        raise AssertionError("run did not finish")


@pytest.fixture
def api(client) -> Api:
    return Api(client)
