"""启动时应预加载默认变体，避免首个请求承担 322M 模型的加载时间。"""
from argon2 import PasswordHasher

from server import main as main_module
from server.config import Settings


def _settings(model_dir, tmp_path):
    return Settings("admin", PasswordHasher().hash("correct horse battery"),
                    tmp_path / "db.sqlite3", 1, model_dir, None, tmp_path / "frontend")


def test_startup_preloads_default_model(client_factory, tiny_model_dir, tmp_path, monkeypatch):
    calls = []

    class FakePredictor:
        def __init__(self, model_dir, device):
            calls.append(str(model_dir))

        def served_ids(self):
            return ["auto"]

        def predict(self, *args, **kwargs):
            raise NotImplementedError

    monkeypatch.setattr(main_module, "AdClassifierPredictor", FakePredictor)
    app = main_module.create_app(_settings(tiny_model_dir, tmp_path))
    client_factory(app)  # 进入 TestClient 触发 lifespan
    assert len(calls) == 1
