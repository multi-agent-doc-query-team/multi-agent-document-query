from unittest.mock import MagicMock, patch
import asyncio
import pytest
from app.llm_failover import CredentialPool, FailoverModel


class Unavailable(Exception):
    status_code = 429


def test_failover_and_shared_structured_pool():
    pool = CredentialPool(["first", "second", "second", ""])
    first, second = MagicMock(), MagicMock()
    first.invoke.side_effect = Unavailable("quota")
    second.invoke.return_value = "answer"
    second.with_structured_output.return_value.invoke.return_value = {"answer": "ok"}
    model = FailoverModel(pool, lambda key: first if key == "first" else second)
    assert model.invoke("question") == "answer"
    assert model.with_structured_output({}).invoke("question") == {"answer": "ok"}
    assert pool.available() == [1]
    assert first.invoke.call_count == 1


def test_schema_error_does_not_rotate_credentials():
    pool = CredentialPool(["first", "second"])
    client = MagicMock()
    client.invoke.side_effect = ValueError("bad schema")
    with pytest.raises(ValueError):
        FailoverModel(pool, lambda key: client).invoke("q")
    assert client.invoke.call_count == 1
    assert pool.available() == [0, 1]


def test_all_exhausted_is_bounded_and_secret_free():
    pool = CredentialPool(["secret-first", "secret-second"])
    client = MagicMock()
    client.invoke.side_effect = Unavailable("secret-first")
    model = FailoverModel(pool, lambda key: client)
    with pytest.raises(RuntimeError, match="All configured cloud credentials") as failure:
        model.invoke("q")
    assert "secret" not in str(failure.value)
    assert client.invoke.call_count == 2
    with pytest.raises(RuntimeError):
        model.invoke("q")
    assert client.invoke.call_count == 2


def test_async_failover():
    pool = CredentialPool(["first", "second"])
    class Client:
        def __init__(self, key):
            self.key = key
        async def ainvoke(self, value):
            if self.key == "first":
                raise Unavailable("quota")
            return value
    assert asyncio.run(FailoverModel(pool, Client).ainvoke("answer")) == "answer"


def test_diagnostic_logs_redact_keys(caplog):
    pool = CredentialPool(["private-key-one", "private-key-two"])
    error = Unavailable("unused")
    error.body = {"error": {"message": "tokens per day private-key-one private-key-two"}}
    pool.disable(0, error)
    assert "tokens per day" in caplog.text
    assert "HTTP 429" in caplog.text
    assert "private-key" not in caplog.text


def test_minute_limit_recovers_after_cooldown():
    pool = CredentialPool(["first"])
    error = Unavailable("quota")
    error.body = {"message": "input tokens per minute (ITPM). Please try again in 900ms."}
    with patch("app.llm_failover.time.monotonic", return_value=100):
        pool.disable(0, error)
        assert pool.available() == []
        assert pool.disabled == set()
    with patch("app.llm_failover.time.monotonic", return_value=103):
        assert pool.available() == [0]
