"""NDIF remote execution (`nnsight >= 0.8.1`), directly with a key or through an egress proxy.

Two accommodations:
  1. With `NDIF_API_KEY` in the environment, the key is sent via the `ndif-api-key` header.
     Without one (proxy environment), we leave `self.api_key = ""` so nnsight omits the header
     and the egress proxy can inject it cleanly.
  2. Non-blocking HTTP mode (`blocking=False`): submits over plain HTTPS (`POST /request`) and
     polls `GET /response/{job_id}` without requiring WebSocket upgrades.

Usage (the trace block must be in a real source file; nnsight captures its source):
    model = make_ndif_model("Qwen/Qwen2.5-32B")
    backend = ProxyAuthBackend(model.to_model_key())
    with model.trace(prompt, backend=backend) as tracer:
        o = model.model.layers[14].output
        h = (o if isinstance(o, torch.Tensor) else o[0])[0, -1].save()
    res = backend.wait(tracer)     # polls until the saved values are populated
"""
from __future__ import annotations

import os
import time
import httpx
from nnsight.intervention.backends.remote import RemoteBackend


def make_ndif_model(repo_id: str, *, task: str = "text-generation", **kwargs):
    """Construct a zero-weight remote meta model compatible with `nnsight >= 0.8.1` NDIF servers.

    Uses `TransformersModel(repo_id, task=task, dispatch=False)` (the non-deprecated 0.8+ API
    required to address `HOT`/`WARM` text-generation deployments including multimodal-wrapped
    checkpoints such as `google/gemma-3-27b-it` and `google/gemma-4-31B-it`), falling back to
    `LanguageModel` only if an older nnsight is installed.
    """
    import nnsight

    kwargs.setdefault("dispatch", False)
    if hasattr(nnsight, "TransformersModel"):
        return nnsight.TransformersModel(repo_id, task=task, **kwargs)
    return nnsight.LanguageModel(repo_id, **kwargs)


class ProxyAuthBackend(RemoteBackend):
    """Non-blocking HTTP RemoteBackend (`nnsight >= 0.8.1`) with optional proxy-header omission."""

    def __init__(self, model_key: str, **kw):
        key = (os.environ.get("NDIF_API_KEY") or "").strip()
        self._via_proxy = not key
        super().__init__(model_key, blocking=False, api_key=key or None, **kw)
        if self._via_proxy:
            # Ensure RemoteBackend._post / poll omit `ndif-api-key` so a credential-injecting
            # proxy can supply it (overrides any empty/stale CONFIG.API.APIKEY).
            self.api_key = ""

    def wait(self, tracer, poll: float = 1.5, timeout: float = 420.0, retries: int = 6):
        """Poll until complete. Transient transport errors are retried with backoff; a job that has not
        completed after `timeout` seconds raises TimeoutError so `retry_job` can resubmit it."""
        t0 = time.time()
        errs = 0
        while True:
            if time.time() - t0 > timeout:
                # a closed trace cannot be re-serialized, so hung jobs must be retried by the CALLER
                # (re-run the whole trace); see retry_job below.
                raise TimeoutError(f"NDIF job {self.job_id} not complete after {timeout}s")
            try:
                result = self(tracer)
                errs = 0
            except (httpx.TransportError, ConnectionError, OSError):
                errs += 1
                if errs > retries:
                    raise
                time.sleep(min(2 ** errs, 60))
                continue
            if result is not None:
                self.result = result       # dict keyed by the .save()'d variable names
                return result
            time.sleep(poll)


def retry_job(fn, attempts: int = 3, wait_s: float = 5.0):
    """Run fn() (which builds a trace, submits, and waits); re-run it on hung jobs or transport errors."""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except (TimeoutError, httpx.TransportError, ConnectionError, OSError) as e:
            last = e
            time.sleep(wait_s * (i + 1))
    raise last
