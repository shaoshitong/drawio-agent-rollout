"""HTTP for the two configured, node-local tensor-parallel servers."""

from contextlib import contextmanager
from urllib.parse import urlsplit
import requests
from meanflow_runtime import endpoint, ports


class Loopback(requests.Session):
    def __init__(self):
        super().__init__()
        self.trust_env = False
        self.allowed = {endpoint(p) for p in ports()}

    def request(self, method, url, **kwargs):
        target = urlsplit(url)
        if f"{target.scheme}://{target.netloc}" not in self.allowed or kwargs.get("proxies"):
            raise ValueError("Only the configured local engines are allowed")
        kwargs["allow_redirects"] = False
        response = super().request(method, url, **kwargs)
        if 300 <= response.status_code < 400:
            response.close()
            raise RuntimeError("Engine redirects are disabled")
        return response


@contextmanager
def generate(url, payload, timeout):
    with Loopback() as session:
        with session.post(url + "/generate", json=payload, stream=True, timeout=timeout) as response:
            yield response


def version(url, timeout=20):
    with Loopback() as session:
        with session.get(url + "/model_info", timeout=timeout) as reply:
            reply.raise_for_status()
            return reply.json()["weight_version"]
