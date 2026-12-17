"""Offline, CPU-only B12#20 optimizer redistribution for the EP4 × DP8 actor.

All twelve source files and the original HF publication remain immutable.  The
output is a disposable, rank-local import cache, never a new training archive.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import stat

import torch

OLD, NEW, EP = 12, 32, 4
from meanflow_runtime import run_name, pin, load_config

RUN = run_name("parent")
PIN = pin("parent_manifest")
POLICY = pin("parent_policy")
SIGNATURE = pin("parent_signature")
QUEUE = pin("parent_queue")
PARAMS, EXPERTS, MOMENTS = 1304, 80, 1274
SLOTS = ("master", "exp_avg", "exp_avg_sq")
EXPERT_SUFFIXES = (".experts.gate_up_proj", ".experts.down_proj")
SCHEMA = "meanflow.b12.step20.master32.dp3-to-dp8.ep4.v1"


def _require(ok, *detail):
    if not ok:
        raise ValueError(detail)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False).encode()


def source_signature(keys):
    # Byte-identical to B12 restart_signature and A13 source_signature.
    text = (
        pin("parent_release")
        + pin("baseline")
        + load_config()["score"]["train_sha256"]
        + pin("parent_images")
        + str(list(keys))
        + "ep4.dp3.48x4.gdpo.v5.master32.mask.t08.p95.nativefull248320.mmcache.v17."
        "slot_sum.bounded.nested.efficient.length025.loop05.exactgeo.is08to12.tp4."
        "v31.c6.seq98304.xml.compile_bytes.token.profile.v31_c6.lr2e-06.obj0.6."
        + pin("parent_critic")
        + pin("parent_graph")
    )
    return _sha(text.encode())


def _name(rank):
    return f"rank-{rank:02d}.pt"


def _rank(rank):
    _require(type(rank) is int and 0 <= rank < NEW, "destination rank", rank)


def _folder(p):
    p = Path(p).absolute()
    _require(p.resolve(strict=True) == p and p.is_dir(), "non-canonical directory", str(p))
    return p


def _stamp(path):
    st = path.lstat()
    _require(stat.S_ISREG(st.st_mode) and path.resolve(strict=True) == path, "unsafe file", str(path))
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _bytes(path):
    before = _stamp(path)
    data = path.read_bytes()
    _require(before == _stamp(path) and before[2] == len(data), "file changed", str(path))
    return data


def _file(path, expected=None):
    before = _stamp(path)
    if expected is not None:
        _require(before[2] == expected[0], "wrong file size", str(path))
    with path.open("rb") as f:
        result = [before[2], hashlib.file_digest(f, "sha256").hexdigest()]
    _require(_stamp(path) == before and (expected is None or result == expected), "wrong SHA", str(path))
    return result


def _archive(source):
    source = _folder(source)
    raw = _bytes(source / "COMMITTED.json")
    _require(source.name == "step-00020" and _sha(raw) == PIN, "wrong parent")
    for marker in ["VERIFIED"] + [f"verified-{i:02d}" for i in range(OLD)]:
        _require(_bytes(source / marker) == b"yes", "missing verification", marker)
    meta = json.loads(raw)
    files = meta.pop("files")
    _require(
        meta == dict(run=RUN, step=20, cursor=960, world=OLD, signature=SIGNATURE, policy_checksum=POLICY),
        "wrong parent fields",
    )
    ranks = {_name(i) for i in range(OLD)}
    hf = set(files) - ranks
    _require(
        len(files) == 54
        and len(hf) == 42
        and "hf/model.safetensors.index.json" in hf
        and all(k == "hf/" + Path(k).name for k in hf),
        "wrong archive inventory",
    )
    _require(
        {p.name for p in _folder(source / "hf").iterdir()} == {Path(k).name for k in hf},
        "unexpected HF contents",
    )
    _require({p.name for p in source.glob("rank-*.pt")} == ranks, "wrong source rank files")
    return files


def _enumerate(hf, spec):
    # Construct the native class without materialising BF16 parameters.
    from transformers import AutoConfig, AutoModelForImageTextToText
    from accelerate import init_empty_weights

    cfg = AutoConfig.from_pretrained(str(hf), local_files_only=True, trust_remote_code=False)
    # Buffers can be read by the model constructor, so leave them on CPU.
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=False
        )
    params = {k: p for k, p in model.named_parameters() if k in spec}
    _require(set(params) == set(spec), "meta key mismatch", sorted(set(spec) - set(params))[:4])
    keys = []
    for k, p in params.items():
        _require(p.device.type == "meta" and tuple(p.shape) == tuple(spec[k][0]), "meta shape", k)
        if k.endswith(EXPERT_SUFFIXES):
            # MeanFlowEPExperts registers gate_up_proj before down_proj.
            prefix = k.rsplit(".", 1)[0]
            a, b = prefix + ".gate_up_proj", prefix + ".down_proj"
            _require(a in params and b in params, "missing EP partner", k)
            if not keys or keys[-1] != b:
                keys.extend((a, b))
        else:
            keys.append(k)
    return keys


class _Plan:
    def __init__(self, keys, spec):
        from meanflow_pack import layout

        self.keys = list(keys)
        _require(
            len(self.keys) == len(spec) == PARAMS
            and set(self.keys) == set(spec)
            and source_signature(self.keys) == SIGNATURE,
            "B12 parameter order does not authenticate",
        )
        self.old = layout(spec, self.keys, OLD, EP)[0]
        self.new = layout(spec, self.keys, NEW, EP)[0]
        _require(sum(f.groups == EP for f in self.old) == EXPERTS, "wrong EP parameter count")
        _require(all(f.rows > 0 and math.prod(f.shape) > 0 for f in self.old), "zero-size global shape")
        self.identity = _sha(
            _encode(
                [
                    (f.key, f.shape, f.groups, f.stride, g.stride)
                    for f, g in zip(self.old, self.new, strict=True)
                ]
            )
        )

    def validate_live(self, trainable, rank):
        if hasattr(trainable, "items"):
            from meanflow_pack import local_view

            for f in self.new:
                local_view(trainable[f.key], f, rank)


def _rng_source(rank):
    # The original trainer seeds all ranks alike. Preserve the original twelve
    # streams. For DP3..DP7 mirror DP2 at the same EP index. No GPU RNG is touched.
    _rank(rank)
    return rank if rank < OLD else OLD - EP + rank % EP


def _u8(x):
    _require(
        isinstance(x, torch.Tensor)
        and x.device.type == "cpu"
        and x.dtype == torch.uint8
        and x.ndim == 1
        and x.numel()
        and x.is_contiguous(),
        "invalid byte tensor",
    )
    return memoryview(x.numpy())


def _fingerprint(snap):
    r = random.Random(0)
    r.setstate(snap["rng"])
    torch.Generator(device="cpu").set_state(snap["torch_rng"])
    return dict(
        python=_sha(_encode(snap["rng"])),
        torch=_sha(_u8(snap["torch_rng"])),
        cuda=_sha(_u8(snap["cuda_rng"])),
    )


def _pending(p):
    header = {k: v for k, v in p.items() if k != "payload"}
    _require(
        _sha(_encode(header)) == QUEUE
        and p["run"] == RUN
        and p["signature"] == SIGNATURE
        and p["cursor"] == 960
        and p["step"] == 21
        and p["behavior"] == 19
        and sorted(p["order"]) == list(range(48))
        and p["actions"] >= p["tokens"] > 0,
        "untrusted parent pending header",
    )
    raw = _u8(p["payload"])
    _require(len(raw) == p["size"] and _sha(raw) == p["sha"], "parent pending checksum")


def _validate(snap, rank, world, fields):
    keys = {
        "format",
        "state",
        "param_groups",
        "rank",
        "step",
        "cursor",
        "signature",
        "run",
        "rng",
        "torch_rng",
        "cuda_rng",
        "world",
    }
    if rank == 0:
        keys.add("lookahead")
    _require(
        set(snap) == keys
        and snap["format"] == "master32.v1"
        and snap["run"] == RUN
        and snap["signature"] == SIGNATURE
        and snap["world"] == world
        and snap["rank"] == rank
        and snap["step"] == 20
        and snap["cursor"] == 960,
        "bad rank metadata",
        rank,
    )
    if rank == 0:
        _pending(snap["lookahead"])
    groups = snap["param_groups"]
    _require(
        len(groups) == 1
        and groups[0]["params"] == list(range(PARAMS))
        and groups[0]["lr"] == 1e-6
        and tuple(groups[0]["betas"]) == (0.9, 0.95)
        and groups[0]["weight_decay"] == 0.01
        and groups[0]["eps"] == 1e-8
        and groups[0]["fused"] is True,
        "bad AdamW group",
        rank,
    )
    state = snap["state"]
    _require(set(state) == set(range(PARAMS)), "state index mismatch", rank)
    moments = []
    for i, f in enumerate(fields):
        slots = state[i]
        _require(set(slots) in ({"master"}, {*SLOTS, "step"}), "slot set", rank, i)
        for k, pair in slots.items():
            _require(type(pair) is tuple and len(pair) == 2 and pair[0] is False, "slot wrapper", rank, i, k)
            t = pair[1]
            _require(
                isinstance(t, torch.Tensor)
                and t.device.type == "cpu"
                and t.dtype == torch.float32
                and not t.requires_grad
                and t.layout == torch.strided,
                "slot dtype",
                rank,
                i,
                k,
            )
            if k == "step":
                _require(t.shape == () and t.item() == 20, "wrong AdamW counter", rank, i)
                moments.append(i)
            else:
                _require(
                    tuple(t.shape) == (f.count(rank), *f.shape[1:]),
                    "slot shape",
                    rank,
                    f.key,
                    k,
                    tuple(t.shape),
                    f.count(rank),
                )
    _require(len(moments) == MOMENTS, "wrong AdamW count", rank, len(moments))
    return moments, _fingerprint(snap)


def _parent(snapshots, plan):
    _require(len(snapshots) == OLD, "missing old rank")
    rng = []
    for rank, snap in enumerate(snapshots):
        m, fp = _validate(snap, rank, OLD, plan.old)
        if rank == 0:
            moments = m
        _require(
            m == moments and snap["param_groups"] == snapshots[0]["param_groups"],
            "optimizer schema differs across ranks",
            rank,
        )
        rng.append(fp)
    return dict(
        moments=moments,
        groups_sha=_sha(_encode(snapshots[0]["param_groups"])),
        rng=rng,
        rng_unique={k: len({d[k] for d in rng}) for k in rng[0]},
    )


def _redistribute(snapshots, plan, rank):
    _rank(rank)
    snap = {k: v for k, v in snapshots[_rng_source(rank)].items() if k != "state"}
    snap.update(rank=rank, world=NEW, state={})
    for i, (src, dst) in enumerate(zip(plan.old, plan.new, strict=True)):
        size = dst.count(rank)
        offset = (rank // dst.groups) * dst.stride
        schema = snapshots[0]["state"][i]
        slots = snap["state"][i] = {}
        if "step" in schema:
            slots["step"] = (False, schema["step"][1].clone())
        for k in SLOTS:
            if k not in schema:
                continue
            target = torch.empty((size, *dst.shape[1:]), dtype=torch.float32, device="cpu")
            done = 0
            for old in range(rank % src.groups, OLD, src.groups):
                first = (old // src.groups) * src.stride
                lo, hi = max(offset, first), min(offset + size, first + src.count(old))
                if lo < hi:
                    _require(lo == offset + done, "gap or overlap", i, k, rank, old)
                    target[done : done + hi - lo].copy_(
                        snapshots[old]["state"][i][k][1][lo - first : hi - first]
                    )
                    done += hi - lo
            _require(done == size, "incomplete shard", rank, i, k)
            slots[k] = (False, target)
    return snap


def _intervals(f, world):
    # Independent check: torch.chunk on zero-storage rows, including empty tails.
    groups = EP if f.key.endswith(EXPERT_SUFFIXES) else 1
    rows = f.shape[0] // groups
    pieces = torch.empty((rows, 0), device="cpu").chunk(world // groups, dim=0)
    spans = [None] * world
    for e in range(groups):
        pos = e * rows
        for lane in range(world // groups):
            n = len(pieces[lane]) if lane < len(pieces) else 0
            spans[lane * groups + e] = (pos, pos + n)
            pos += n
        _require(pos == (e + 1) * rows, "invalid logical intervals", f.key)
    return spans


def _verify(snap, rank, snapshots, plan, parent, published):
    moments, fp = _validate(snap, rank, NEW, plan.new)
    _require(
        moments == parent["moments"]
        and fp == parent["rng"][_rng_source(rank)]
        and snap["param_groups"] == snapshots[0]["param_groups"],
        "metadata drift",
        rank,
    )
    tally = dict(master=0, exp_avg=0, exp_avg_sq=0, step=0, bf16=0)
    for i, f in enumerate(plan.new):
        lo, hi = _intervals(f, NEW)[rank]
        slots = snap["state"][i]
        _require(hi - lo == len(slots["master"][1]), "target chunk shape", rank, f.key)
        if "step" in slots:
            _require(
                torch.equal(slots["step"][1], snapshots[0]["state"][i]["step"][1]), "changed step", rank, i
            )
            tally["step"] += 1
        done = 0
        for old, (a, b) in enumerate(_intervals(f, OLD)):
            start, end = max(a, lo), min(b, hi)
            if end <= start:
                continue
            _require(old % f.groups == rank % f.groups, "expert crossed EP", rank, old, f.key)
            other = snapshots[old]["state"][i]
            for k in SLOTS:
                if k not in slots:
                    continue
                left = slots[k][1][start - lo : end - lo]
                right = other[k][1][start - a : end - a]
                # Integer views compare exact IEEE-754 bit patterns, including signed zeros.
                _require(
                    torch.equal(left.contiguous().view(torch.int32), right.contiguous().view(torch.int32)),
                    "FP32 mismatch",
                    rank,
                    old,
                    f.key,
                    k,
                )
                tally[k] += left.numel()
            done += end - start
        _require(done == hi - lo, "unverified interval", rank, f.key)
        if done:
            gold = published(f.key, lo, hi)
            master = slots["master"][1]
            _require(
                gold.dtype == torch.bfloat16
                and tuple(gold.shape) == tuple(master.shape)
                and torch.equal(master.bfloat16().view(torch.int16), gold.contiguous().view(torch.int16)),
                "rounded master != HF",
                rank,
                f.key,
            )
            tally["bf16"] += gold.numel()
    _require(
        tally["master"] == tally["bf16"]
        and tally["step"] == MOMENTS
        and tally["exp_avg"] == tally["exp_avg_sq"],
        "incomplete comparison",
        rank,
    )
    return tally


def _load(p):
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def _check_sources(source, keys=None, spec=None):
    from meanflow_bus_v18 import actor_spec

    source = _folder(source)
    files = _archive(source)
    stamps = {n: _stamp(source / n) for n in files}
    hf = source / "hf"
    for n in ("hf/config.json", "hf/model.safetensors.index.json"):
        _file(source / n, files[n])
    index = json.loads(_bytes(hf / "model.safetensors.index.json"))["weight_map"]
    _require(
        {"hf/" + v for v in index.values()} == {n for n in files if n.endswith(".safetensors")},
        "HF index differs from parent archive",
    )
    original = actor_spec(hf)
    _require(spec is None or spec == original, "trainable spec differs from parent")
    if keys is None:
        keys = _enumerate(hf, original)
    plan = _Plan(keys, original)
    print("ORDER_VERIFIED", SIGNATURE, plan.identity, flush=True)

    def check(n):
        _file(source / n, files[n])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, sorted(files, key=lambda n: -files[n][0])))
    snaps = [_load(source / _name(r)) for r in range(OLD)]
    parent = _parent(snaps, plan)
    _unchanged(source, stamps)
    return plan, snaps, parent, stamps, index


def _unchanged(source, stamps):
    _require(
        set(_archive(source)) == set(stamps) and all(_stamp(source / n) == st for n, st in stamps.items()),
        "parent changed during conversion",
    )


def _published(source, index):
    from safetensors import safe_open

    def read(key, lo, hi):
        with safe_open(source / "hf" / index[key], framework="pt", device="cpu") as handle:
            return handle.get_slice(key)[lo:hi]

    return read


def convert_rank(source, rank, trainable, spec):
    """Direct CPU path. This authenticates the full parent on every invocation."""
    _rank(rank)
    source = _folder(source)
    plan, snapshots, parent, stamps, index = _check_sources(source, list(trainable), spec)
    plan.validate_live(trainable, rank)
    snap = _redistribute(snapshots, plan, rank)
    _verify(snap, rank, snapshots, plan, parent, _published(source, index))
    _unchanged(source, stamps)
    return snap


def _sync(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fresh(p):
    if p.exists() or p.is_symlink():
        raise FileExistsError(str(p))


def _atomic(p, write):
    _fresh(p)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("xb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    _fresh(p)
    os.replace(tmp, p)
    _sync(p.parent)


def _ranks(node):
    _require(type(node) is int and node in (0, 1, 2, 3), "node", node)
    return list(range(8 * node, 8 * node + 8))


def _base(plan, node):
    ranks = _ranks(node)
    return dict(
        format=SCHEMA,
        source_manifest_sha=PIN,
        source_signature=SIGNATURE,
        policy_checksum=POLICY,
        run=RUN,
        step=20,
        cursor=960,
        source_world=OLD,
        world=NEW,
        ep=EP,
        node=node,
        ranks=ranks,
        params=PARAMS,
        experts=EXPERTS,
        moments_count=MOMENTS,
        layout_sha=plan.identity,
        pending_header_sha=QUEUE,
        rng_sources=[_rng_source(r) for r in ranks],
    )


def _write(source, output, node, checked):
    plan, snapshots, parent, stamps, index = checked
    manifest = _base(plan, node)
    ranks = manifest["ranks"]
    cache = output.with_name(output.name + ".tmp")
    _fresh(output)
    _fresh(cache)
    _require(output == source.parent / "meanflow_split", "output must be step-00020 sibling")
    moments = set(parent["moments"])
    needed = sum(
        f.count(r) * math.prod(f.shape[1:]) * 4 * (3 if i in moments else 1)
        for i, f in enumerate(plan.new)
        for r in ranks
    )
    if node == 0:
        needed += snapshots[0]["lookahead"]["size"]
    _require(
        shutil.disk_usage(output.parent).free > needed + (4 << 30), "insufficient split capacity", needed
    )
    cache.mkdir(mode=0o700)
    manifest.update(parent=parent, files={}, compared={})
    published = _published(source, index)
    for r in ranks:
        name = _name(r)
        dest = cache / name
        snap = _redistribute(snapshots, plan, r)
        _atomic(dest, lambda f, snap=snap: torch.save(snap, f))
        del snap
        stamp = _stamp(dest)
        actual = _load(dest)
        tally = _verify(actual, r, snapshots, plan, parent, published)
        del actual
        manifest["compared"][name] = tally
        manifest["files"][name] = _file(dest)
        _require(stamp == _stamp(dest), "destination changed while verifying", r)
        print("PARTITION_RANK_OK", r, manifest["files"][name], tally, flush=True)
    _unchanged(source, stamps)
    raw = _encode(manifest)
    _atomic(cache / "PARTITION.json", lambda f: f.write(raw))
    _require(_bytes(cache / "PARTITION.json") == raw, "partition metadata changed")
    _fresh(output)
    os.replace(cache, output)
    _sync(output.parent)
    return _sha(raw)


def load_rank(output, rank, trainable, spec, *, manifest_sha=None):
    """Return the CPU snapshot for restore_optimizer(opt, snap, rank, SIGNATURE, verify=True)."""
    _rank(rank)
    output = _folder(output)
    _require(output.name == "meanflow_split", "wrong import directory")
    _archive(output.parent / "step-00020")
    plan = _Plan(list(trainable), spec)
    plan.validate_live(trainable, rank)
    base = _base(plan, rank // 8)
    raw = _bytes(output / "PARTITION.json")
    if manifest_sha is not None:
        _require(_sha(raw) == manifest_sha, "untrusted partition manifest")
    meta = json.loads(raw)
    _require(
        _encode(meta) == raw
        and set(meta) == set(base) | {"files", "parent", "compared"}
        and all(meta[k] == v for k, v in base.items()),
        "invalid partition metadata",
    )
    files = {_name(i) for i in base["ranks"]}
    _require(
        set(meta["files"]) == files == set(meta["compared"])
        and {p.name for p in output.iterdir()} == files | {"PARTITION.json"},
        "invalid split inventory",
    )
    name = _name(rank)
    path = output / name
    before = _stamp(path)
    _file(path, meta["files"][name])
    snap = _load(path)
    moments, fp = _validate(snap, rank, NEW, plan.new)
    parent = meta["parent"]
    _require(
        _stamp(path) == before
        and moments == parent["moments"]
        and fp == parent["rng"][_rng_source(rank)]
        and _sha(_encode(snap["param_groups"])) == parent["groups_sha"],
        "rank proof mismatch",
        rank,
    )
    n = sum(v["master"][1].numel() for v in snap["state"].values())
    m = sum(snap["state"][i]["exp_avg"][1].numel() for i in moments)
    _require(
        meta["compared"][name] == dict(master=n, bf16=n, exp_avg=m, exp_avg_sq=m, step=MOMENTS),
        "rank comparison incomplete",
        rank,
    )
    return snap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--node", choices=(0, 1, 2, 3), type=int)
    parser.add_argument("--keys", type=Path, help="optional JSON array from list(trainable)")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    _require(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "set CUDA_VISIBLE_DEVICES='' on CPU")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    source = _folder(args.source)
    output = args.output.absolute() if args.output else source.parent / "meanflow_split"
    if not args.check_only:
        _ranks(args.node)
        _require(output == source.parent / "meanflow_split", "invalid split path")
        _fresh(output)
        _fresh(output.with_name(output.name + ".tmp"))
    keys = None
    if args.keys:
        keys = json.loads(_bytes(args.keys.absolute()))
        _require(isinstance(keys, list) and all(type(k) is str for k in keys), "expected ordered keys")
    checked = _check_sources(source, keys)
    print("PARTITION_CHECK_OK", PIN, checked[0].identity, checked[2]["rng_unique"], flush=True)
    if not args.check_only:
        digest = _write(source, output, args.node, checked)
        print("PARTITION_OK", args.node, digest, flush=True)


if __name__ == "__main__":
    main()
