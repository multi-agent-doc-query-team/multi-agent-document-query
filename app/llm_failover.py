"""Bounded failover across operator-configured, authorized Groq credentials.

No model switching; no secret values in logs. Unavailable credentials are
disabled for the lifetime of this process. Restart after capacity replenishes.
"""
import logging
import re
import time
from threading import Lock

logger = logging.getLogger(__name__)


class CredentialPool:
    def __init__(self, keys):
        self.keys = tuple(dict.fromkeys(key.strip() for key in keys if key.strip()))
        self.disabled = set()
        self.cooldowns = {}
        self.lock = Lock()

    def available(self):
        with self.lock:
            return [index for index in range(len(self.keys)) if index not in self.disabled
                    and self.cooldowns.get(index, 0) <= time.monotonic()]

    def disable(self, index, error=None):
        body = getattr(error, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else {}
        detail = detail if isinstance(detail, dict) else {}
        message = str(detail.get("message", type(error).__name__))
        temporary = getattr(error, "status_code", None) == 429 and any(
            term in message.casefold() for term in ("per minute", "(itpm)", "(tpm)", "(rpm)")
        )
        with self.lock:
            if temporary:
                match = re.search(r"try again in ([\d.]+)(ms|s)", message, re.IGNORECASE)
                delay = float(match[1]) / (1000 if match[2].lower() == "ms" else 1) if match else 60
                self.cooldowns[index] = time.monotonic() + max(1, delay) + 1
            else:
                self.disabled.add(index)
        for key in self.keys:
            message = message.replace(key, "[REDACTED]")
        logger.warning(
            "Cloud credential slot %d unavailable: HTTP %s; %s. Trying remaining configured capacity.",
            index + 1, getattr(error, "status_code", None), message[:1000],
        )


class FailoverModel:
    def __init__(self, pool, factory, transforms=()):
        self.pool, self.factory, self.transforms = pool, factory, transforms

    def with_structured_output(self, *args, **kwargs):
        return FailoverModel(self.pool, self.factory, self.transforms + ((args, kwargs),))

    def _model(self, index):
        model = self.factory(self.pool.keys[index])
        for args, kwargs in self.transforms:
            model = model.with_structured_output(*args, **kwargs)
        return model

    @staticmethod
    def _unavailable(error):
        return getattr(error, "status_code", None) in {401, 403, 429, 500, 502, 503, 504}

    def invoke(self, *args, **kwargs):
        # Retry the individual generation, not the entire multi-call metric.
        # Otherwise a rate limit late in a metric repeatedly discards its progress.
        for attempt in range(4):
            for index in self._available_after_cooldown():
                try:
                    return self._model(index).invoke(*args, **kwargs)
                except Exception as error:
                    if not self._unavailable(error):
                        raise
                    self.pool.disable(index, error)
            with self.pool.lock:
                cooling = any(index not in self.pool.disabled for index in self.pool.cooldowns)
            if not cooling:
                break
        self._raise_unavailable()

    def _raise_unavailable(self):
        with self.pool.lock:
            cooling = any(index not in self.pool.disabled for index in self.pool.cooldowns)
        if cooling:
            raise RuntimeError("429 rate_limit_exceeded: temporary per-minute cooldown; retry later.")
        raise RuntimeError("All configured cloud credentials are unavailable; restore capacity before resuming.")

    def _available_after_cooldown(self):
        available = self.pool.available()
        if not available:
            with self.pool.lock:
                waits = [deadline - time.monotonic() for index, deadline in self.pool.cooldowns.items()
                         if index not in self.pool.disabled]
            if waits and 0 < min(waits) <= 60:
                time.sleep(min(waits) + 0.1)
                available = self.pool.available()
        return available

    async def ainvoke(self, *args, **kwargs):
        import asyncio
        for attempt in range(4):
            available = await asyncio.to_thread(self._available_after_cooldown)
            for index in available:
                try:
                    return await self._model(index).ainvoke(*args, **kwargs)
                except Exception as error:
                    if not self._unavailable(error):
                        raise
                    self.pool.disable(index, error)
            with self.pool.lock:
                cooling = any(index not in self.pool.disabled for index in self.pool.cooldowns)
            if not cooling:
                break
        self._raise_unavailable()
