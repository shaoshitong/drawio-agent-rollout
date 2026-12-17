"""Stream ready CUDA weights to the colocated rollout tensor-parallel group."""

import datetime, json, socket
from pathlib import Path
import torch
import torch.distributed as dist


def weight_spec(folder):
    spec = {}
    folder = Path(folder)
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    for name in sorted(set(index.values())):
        with open(folder / name, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        header.pop("__metadata__", None)
        for k, v in header.items():
            assert k not in spec and index[k] == name
            spec[k] = (tuple(v["shape"]), v["dtype"])
    assert set(spec) == set(index)
    return spec


def actor_spec(folder):
    return {
        k: v
        for k, v in weight_spec(folder).items()
        if ".ngram_embedding.shard_" not in k
        and ".rotary_emb." not in k
        and k.rsplit(".", 1)[-1]
        not in {"layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"}
    }


def loopback_store(world_size):
    # Own the port before the engine receives it. Avoid a bind-close-bind race
    # and collisions with Gloo listeners on other local interfaces.
    timeout = datetime.timedelta(seconds=150)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        store = dist.TCPStore(
            "127.0.0.1",
            port,
            world_size,
            True,
            timeout=timeout,
            wait_for_workers=False,
            master_listen_fd=sock.detach(),
            use_libuv=False,
        )
    assert store.port == port
    return store


def create_group(store, name, world_size):
    # Match the engine's TCPStore and prefix without importing its inference environment.
    from torch.distributed.distributed_c10d import _new_process_group_helper, _world, PrefixStore, Backend

    timeout = datetime.timedelta(seconds=150)
    rank, size = 0, world_size
    store.set_timeout(timeout)
    pg, _ = _new_process_group_helper(
        size,
        rank,
        [],
        Backend("nccl"),
        PrefixStore(name, store),
        group_name=name,
        backend_options=None,
        timeout=timeout,
        device_id=None,
    )
    _world.pg_group_ranks[pg] = {i: i for i in range(size)}
    return pg


class Transfer:
    def post(self, method, body):
        r = self.http.post(self.url + "/" + method, json=body, timeout=(6, 210))
        if not r.ok or not r.json().get("success"):
            raise RuntimeError(f"{method} {r.status_code}")
        return r.json()

    def begin(self):
        self.post("begin_weight_update", dict(selector="target"))

    def send(self, items, version=None):
        assert all(x.is_cuda and x.is_contiguous() for k, x in items)
        meta = dict(
            names=[k for k, x in items],
            dtypes=[str(x.dtype).split(".")[-1] for k, x in items],
            shapes=[list(x.shape) for k, x in items],
            group_name=self.name,
            selector="target",
            flush_cache=version is not None,
            weight_version=version,
        )
        result = self.pool.submit(self.post, "update_weights_from_distributed", meta)
        pending = [dist.broadcast(x, src=0, group=self.group, async_op=True) for k, x in items]
        for handle in pending:
            handle.wait()
        result.result()

    def commit(self, version):
        self.post("end_weight_update", {})
        r = self.http.get(self.url + "/model_info", timeout=30)
        r.raise_for_status()
        if r.json()["weight_version"] != version:
            raise RuntimeError("Rollout version mismatch. No sampling is allowed.")


def buckets(spec, limit=2048 << 20):
    import math

    chunk = []
    size = 0
    for name in sorted(spec):
        shape, dtype = spec[name]
        assert dtype == "BF16", (name, dtype)
        n = math.prod(shape) * 2
        if chunk and size + n > limit:
            yield chunk
            size = 0
            chunk = []
        chunk.append(name)
        size += n
    if chunk:
        yield chunk


def validate_actor(model, spec, ep_size):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if set(params) != set(spec):
        raise ValueError(
            ("key mismatch", sorted(set(params) - set(spec))[:25], sorted(set(spec) - set(params))[:25])
        )
    for k, p in params.items():
        shape = list(p.shape)
        if k.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            shape[0] *= ep_size
        assert (tuple(shape), "BF16") == spec[k] and p.dtype == torch.bfloat16, (k, p.dtype, shape, spec[k])
    return params


from meanflow_pack import plan


def build_plan(params, spec, ep_size):
    return plan(params, spec, list(buckets(spec)), ep_size)
