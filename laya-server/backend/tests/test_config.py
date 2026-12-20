import pytest
from argon2 import PasswordHasher

from server.config import Settings


@pytest.fixture
def admin_env(monkeypatch):
    for name in ("USERNAME", "PASSWORD", "PASSWORD_HASH"):
        monkeypatch.delenv(f"LAYA_ADMIN_{name}", raising=False)
    monkeypatch.delenv("LAYA_JEV_ADAPTER_DIR", raising=False)
    return monkeypatch


@pytest.mark.parametrize("username,password,digest", [
    ("", "test-only-password", ""),
    ("admin", "", ""),
    ("admin", "test-only-password", "test-only-digest"),
    ("admin", "123456789", ""),
])
def test_admin_configuration_fails_closed(admin_env, username, password, digest):
    admin_env.setenv("LAYA_ADMIN_USERNAME", username)
    admin_env.setenv("LAYA_ADMIN_PASSWORD", password)
    admin_env.setenv("LAYA_ADMIN_PASSWORD_HASH", digest)
    with pytest.raises(RuntimeError, match="LAYA_ADMIN_") as caught:
        Settings.from_env()
    assert all(secret not in str(caught.value) for secret in (password, digest) if secret)


def test_admin_password_minimum_and_prehashed_alternative(admin_env):
    admin_env.setenv("LAYA_ADMIN_USERNAME", "admin")
    admin_env.setenv("LAYA_ADMIN_PASSWORD", "1234567890")
    digest = Settings.from_env().admin_password_hash
    assert PasswordHasher().verify(digest, "1234567890")
    admin_env.delenv("LAYA_ADMIN_PASSWORD")
    admin_env.setenv("LAYA_ADMIN_PASSWORD_HASH", digest)
    assert Settings.from_env().admin_password_hash == digest
