"""A14 EP4 x DP8 learner. Synchronous sampling and clipped token importance weights."""

import os, time, math, json, datetime, random, hashlib
from pathlib import Path
import torch, torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.device_mesh import init_device_mesh
import meanflow_core_v10 as core
from meanflow_replay_v76 import action_seed
from meanflow_objective_v59 import prepare
from meanflow_bus_v18 import build_plan, actor_spec, validate_actor
from meanflow_master_v17 import MasterAdam, freeze_optimizer, restore_optimizer
from meanflow_commit_v76 import stream_snapshot, verify_archive, Checkpoints
from meanflow_pipeline_v66 import pipeline
from meanflow_batch_v11 import URL, write_json
from torch.distributed.fsdp._fully_shard._fsdp_collectives import _get_gradient_divide_factors
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).parent.resolve()
import meanflow_component as component
import meanflow_pdd_score as scoring
from meanflow_runtime import (
    checked_root,
    directory,
    run_name,
    pin,
    workers,
    ports,
    endpoint,
    train as config_training,
    source_record,
    digest as file_digest,
    load_config,
    score_path,
    load_data,
)

RUNTIME = checked_root()
SFT = directory("baseline")
DATA = score_path("pairs_root") / "meanflow_pairs.jsonl"
from meanflow_trace_v76 import LIMIT
from meanflow_budget_v15 import offload
import meanflow_query_v11 as meanflow_query

assert "MEANFLOW_LEGACY" not in os.environ

RUN = run_name()
import re

assert os.environ["MEANFLOW_RUN"] == RUN
LOCAL = RUNTIME / RUN
META = directory("logs_root") / RUN
ARCHIVE = directory("archive_root") / RUN
BASELINE = pin("baseline")
RESUME = os.environ["MEANFLOW_RESUME"]
assert Path(RESUME) == directory("resume") and Path(os.environ["MEANFLOW_LOGS"]) == directory("logs_root")
STEP_COUNT = 1000
BATCH_SHAPE = {
    "num_prompts": 256,
    "group_size": 5,
    "response_count": 1280,
    "accumulation_steps": 160,
    "seed_mode": "base6_first5",
}
from meanflow_replay_v76 import validate_parent_pending, cursor_after, SHAPE, SAMPLING, A14_RUN, B12_RUN

assert SHAPE == BATCH_SHAPE and SAMPLING == {
    "temperature": 1.0,
    "top_p": 0.95,
    "kl_coef": 0.0,
    "start_cursor": 960,
}
EVAL_STAGES = (0, 10, 20, *range(50, 1001, 50))
END = int(os.environ.get("MEANFLOW_END", "1000"))
assert END == STEP_COUNT
assert os.environ["MEANFLOW_OVERLAP"] == "0"
ASYNC = False
LOSS_MODE = os.environ["MEANFLOW_LOSS"]
assert LOSS_MODE == "token" and not ASYNC and END == 1000
LR = float(os.environ["MEANFLOW_LR"])
assert LR == 1e-6
PROFILE = os.environ["MEANFLOW_PROFILE"]
LAMBDA = float(os.environ["MEANFLOW_OBJECT"])
THINKING = 0.2
reference = component.costs.reference
LR_SCHEDULE = reference.rates(PROFILE, LR)


def lr_at(step):
    return reference.rate_at(LR_SCHEDULE, step)


assert PROFILE in component.PROFILES and LAMBDA == component.PROFILES[PROFILE][0]
from meanflow_replay_v76 import header
from rl import critic, graph_critic as graph

CRITIC = file_digest(Path(critic.__file__))
GRAPH = file_digest(Path(graph.__file__))
from meanflow_judge_v76 import run as evaluate32
from meanflow_markup63 import guard as detect_stage2_ir_loop
import meanflow_judge_v76 as semantic
from meanflow_trace_v76 import version

core.detect_stage2_ir_loop = detect_stage2_ir_loop
from meanflow_stream_v35 import stream_generate_once

core.rollout_one = semantic.generate
core.meanflow_distill_critic_fn = semantic.judge
core.stream_generate_once = stream_generate_once
EXPECTED_TRAIN = load_config()["score"]["train_sha256"]
EXPECTED_IMAGES = pin("images")
EXPECTED_EVAL = load_config()["score"]["fixed_sha256"]
import meanflow_d5_online as d5

assert PROFILE == d5.PROFILE and LAMBDA == d5.LAMBDA == 0.6

WORLD = 32
DP = 8
EP = 4
LEADERS = (0, 8, 16, 24)
DP_ROOTS = tuple(range(0, WORLD, EP))
N = 1280
MICROS = 160
assert DP * EP == WORLD and N == DP * MICROS


def _check_modules(hand):
    modules = hand["modules"]
    verified = source_record()
    assert modules == verified["modules"] and hand["public_source"] == verified["code"]
    assert all(re.fullmatch("[0-9a-f]{64}", d) for d in modules.values())
    assert set(hand["partition_sha"]) == {"0", "1", "2", "3"}
    assert all(re.fullmatch("[0-9a-f]{64}", d) for d in hand["partition_sha"].values())
    assert len(set(hand["partition_sha"].values())) == len(LEADERS) == 4


def _verify_parent_files(path, rank):
    # All four nodes stage ALL 12 original shards and all 42 HF members. Each
    # original rank's portion is verified once on each node, before loading HF.
    assert type(rank) is int and 0 <= rank < WORLD
    checked = [verify_archive(path, j, 12, PARENT_SIG) for j in range(rank % 8, 12, 8)]
    assert checked and all(v == checked[0] for v in checked)
    return checked[0]


def _read_split(path, rank, trainable, spec, hand):
    from meanflow_pdd_v49_partition import load_rank

    node = rank // 8
    assert node in range(4)
    snap = load_rank(
        path.parent / "meanflow_split", rank, trainable, spec, manifest_sha=hand["partition_sha"][str(node)]
    )
    assert snap["world"] == WORLD and snap["rank"] == rank and snap["format"] == "master32.v1"
    assert snap["run"] == B12_RUN and snap["signature"] == PARENT_SIG
    assert snap["step"] == 20 and snap["cursor"] == 960 and ("lookahead" in snap) == (rank == 0)
    return snap


def _policy_proof(rank, ctrl, step, value):
    assert type(step) is int and 20 <= step <= END and 0 <= rank < WORLD
    stamps = [None] * WORLD
    dist.all_gather_object(stamps, (RUN, step, value), group=ctrl)
    assert all(q == (RUN, step, value) for q in stamps)
    assert isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
    if step == 20:
        assert value == PARENT_POLICY
    elif rank == 0:
        assert version(URL) == f"{RUN}-{step}"
    return value


def _check_batch(batch, step, cursor, rows):
    assert batch.run == RUN and batch.update == step and batch.cursor == cursor == cursor_after(step - 1)
    assert batch.behavior == step - 1 and batch.version == (
        run_name("original") + "-20" if step == 21 else f"{RUN}-{step - 1}"
    )
    assert not batch.consumed and not batch.restored_prefetch and batch.receipt is None
    assert batch.finished is not None and batch.started is not None and batch.finished >= batch.started
    assert len(batch.available) == len(rows) == 256 and len(batch.records) == N
    assert [r["episode_id"] for r in batch.rows] == [r["episode_id"] for r in rows]
    assert set(batch.records) == set(range(N))
    assert all(
        r["slot"] == i
        and r["group_idx"] == i // 5
        and r["episode_id"] == rows[i // 5]["episode_id"]
        and r["policy"] == batch.version
        and r["seed"] == action_seed(cursor + i // 5, i % 5)
        for i, r in batch.records.items()
    )


def _ledger(reports, step, total_tokens):
    assert len(reports) == WORLD and all(q[3] == lr_at(step) for q in reports)
    assert all(len(reports[j][0]) == MICROS for j in DP_ROOTS)
    assert all(r[0] % DP == j // EP for j in DP_ROOTS for r in reports[j][0])
    rows = sorted(r for j in DP_ROOTS for r in reports[j][0])
    assert [x[0] for x in rows] == list(range(N))
    assert sum(x[2] for x in rows) == total_tokens
    assert all(reports[j][0] == reports[(j // EP) * EP][0] for j in range(WORLD))
    return rows


def _prepare_metrics(sums, denom):
    # The pre-division count is exact. 1280 is not a power of two: multiplying
    # a floating point average by 1280 is not an exact coverage check.
    assert len(sums) == 11 and math.isfinite(denom) and denom > 0
    assert all(math.isfinite(x) for x in sums)
    assert sums[2] >= EP * N and sums[2] % (EP) == 0
    aggregate = sums[2] / EP
    values = [v / (EP * N) for v in sums]
    return aggregate, values


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_eval(step):
    folder = META / f"meanflow_eval_{step:05d}"
    target = f"{RUN}-{step}"
    status = json.loads((folder / "summary.json").read_bytes())
    inputs = json.loads((folder / "inputs.json").read_bytes())
    checks = json.loads((folder / "comparison.json").read_bytes())
    assert status["version"] == inputs["version"] == checks["version"] == target
    assert checks["reward_version"] == scoring.VERSION and checks["reward_commit"] == scoring.COMMIT
    assert (
        inputs["dataset_sha"] == EXPECTED_EVAL and inputs["max_new_tokens"] == 131072 and inputs["thinking"]
    )
    assert (
        len(inputs["examples"]) == status["n"] == checks["n"] == 32
        and len(list(folder.glob("case-*.json"))) == 32
    )
    assert status["abort"] + status["eos"] + status["length"] == 32
    assert version(URL) == target
    info(
        "EVAL_CHECKED",
        step,
        status["compiled"],
        status["eos"],
        checks["matched_objects"],
        checks["target_objects"],
        checks["matched_correct"],
    )


def external_gate(path, action_key, step, sig):
    # Bind the operator's release or stop decision to this exact run.
    while not path.is_file():
        time.sleep(4)
    d = json.loads(path.read_bytes())
    assert d["run"] == RUN and d["step"] == step and d["signature"] == sig and d["version"] == f"{RUN}-{step}"
    if (step, path.name) in ((20, "meanflow_decision_20.json"), (50, "meanflow_decision.json")):
        assert d["summary_sha"] == sha(META / f"meanflow_eval_{step:05d}/summary.json")
    return d[action_key]


def info(*s):
    print(time.strftime("%F %T"), *s, flush=True)


PARENT_READY = pin("parent_ready")
PARENT_HAND = pin("parent_hand")
PARENT_SIG = pin("parent_signature")
PARENT_RELEASE = pin("parent_release")
PARENT_POLICY = pin("parent_policy")
PARENT_PIN = pin("parent_manifest")
PARENT_QUEUE = pin("parent_queue")
PARENT_IMAGES = pin("parent_images")
PARENT_SHAPE = {
    "num_prompts": 48,
    "group_size": 4,
    "response_count": 192,
    "accumulation_steps": 64,
    "seed_mode": "base6_first4",
}
PARENT_RATES = [[1, 10, 2e-06], [11, 30, 1e-06], [31, 1000, 5e-07]]


def authenticate_parent(hand, from_checkpoint):
    def h(b):
        return hashlib.sha256(b).hexdigest()

    def encoded(o):
        return json.dumps(o, sort_keys=True, allow_nan=False).encode()

    assert __debug__ and RUN == A14_RUN == hand["destination"] and hand["source"] == B12_RUN
    assert hand["step"] == 20 and hand["mode"] == "restore" and not hand["replay"]
    assert from_checkpoint.name == "step-00020" and from_checkpoint.resolve() == from_checkpoint
    assert from_checkpoint == directory("resume") and from_checkpoint.is_relative_to(RUNTIME)
    pinned = directory("parent_archive")
    shared = directory("parent_logs")
    assert pinned != from_checkpoint and pinned.name == from_checkpoint.name
    assert pinned.resolve() == pinned and shared.resolve() == shared
    assert (
        sha(pinned / "COMMITTED.json")
        == sha(from_checkpoint / "COMMITTED.json")
        == hand["source_manifest_sha"]
        == PARENT_PIN
    )
    assert all(
        (pinned / name).read_bytes() == (from_checkpoint / name).read_bytes() == b"yes"
        for name in ["VERIFIED"] + [f"verified-{i:02d}" for i in range(12)]
    )
    assert sha(shared / "ready.json") == PARENT_READY and sha(shared / "handoff.json") == PARENT_HAND
    ready = json.loads((shared / "ready.json").read_bytes())
    old = json.loads((shared / "handoff.json").read_bytes())
    ck = json.loads((pinned / "COMMITTED.json").read_bytes())
    assert ready["run"] == old["destination"] == ck["run"] == B12_RUN
    assert ck["signature"] == ready["signature"] == hand["source_signature"] == PARENT_SIG
    assert ready["release"] == h(encoded(old["modules"])) == hand["source_release"] == PARENT_RELEASE
    assert ready["handoff_sha"] == PARENT_HAND and ready["temperature"] == 0.8 and ready["top_p"] == 0.95
    assert ready["lr"] == old["lr"] == 2e-6 and old["lr_schedule"] == ready["lr_schedule"] == PARENT_RATES
    assert PARENT_SHAPE.items() <= old.items() and PARENT_SHAPE.items() <= ready.items()
    assert old["images"] == ready["image_sha"] == PARENT_IMAGES
    assert ck["step"] == 20 and ck["cursor"] == 960 and ck["world"] == 12 and len(ck["files"]) == 54
    assert ck["policy_checksum"] == hand["start_policy"] == PARENT_POLICY
    assert old["step"] == 0 and old["source"] == config_training()["base_label"] and old["mode"] == "cold"
    prev = old["modules"]
    new = hand["modules"]
    _check_modules(hand)
    assert old["actor_code"] == prev["meanflow_train_v76.py"]
    changed = sorted(k for k in prev.keys() | new.keys() if prev.get(k) != new.get(k))
    assert changed == hand["resume_delta"]
    # The private parent and the portable build have different byte hashes.
    # Require the pinned parent and compare all algorithm / data fields.
    assert old["critic"] == pin("parent_critic") and old["graph"] == pin("parent_graph")
    assert old["local_credit"]["measurement_sha"] == prev["meanflow_pdd_measure.py"]
    assert hand["local_credit"]["measurement_sha"] == new["meanflow_pdd_measure.py"]

    def credit(c):
        return {k: v for k, v in c["local_credit"].items() if k != "measurement_sha"}

    assert credit(old) == credit(hand)
    mutable = set(BATCH_SHAPE) | {
        "step",
        "mode",
        "source",
        "destination",
        "start_policy",
        "source_manifest_sha",
        "weight_version",
        "previous_checksum",
        "actor_code",
        "modules",
        "lr",
        "lr_schedule",
        "images",
        "workers",
        "execution_nodes",
        "engine_build",
        "concurrency",
        "critic",
        "graph",
        "judge",
        "reward_commit",
        "local_credit",
    }
    assert old["concurrency"] == 48 and hand["concurrency"] == 96
    assert hand["workers"] == hand["execution_nodes"] == workers()
    assert isinstance(hand["engine_build"], dict) and hand["engine_build"]
    for k in old.keys() - mutable:
        assert encoded(hand[k]) == encoded(old[k]), k
    assert (
        set(hand["discarded_pending"]) == {"21"}
        and h(encoded(hand["discarded_pending"]["21"])) == PARENT_QUEUE
    )
    return ready, pinned, changed


def verify_averaging(world, dp, ep, device, rank):
    for mesh in (world, dp):
        assert (
            _get_gradient_divide_factors(mesh.get_group(), None, torch.float32, "cuda")[2]
            == dist.ReduceOp.AVG
        )
    # Test the same FSDP2 averaging and the four-copy routing used by the model.
    for group, size, copies in [(world, WORLD, 1), (dp, DP, EP)]:
        linear = torch.nn.Linear(1, WORLD, bias=False, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            linear.weight.fill_(1)
        fully_shard(
            linear,
            mesh=group,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        )
        loss = (
            linear(torch.full((copies, 1), float(rank // 4 + 1), device=device, dtype=torch.bfloat16))
            .float()
            .sum()
        )
        loss.backward()
        grad = linear.weight.grad.to_local().float() / copies
        assert torch.equal(grad, torch.full_like(grad, (DP + 1) / 2)), grad
        del loss, linear
    dist.barrier()
    if not rank:
        info("FSDP_AVG_PASS dense=4.5 expert=4.5")


def assert_moments(opt, rank, step, cursor, sig):
    # One isolated roundtrip. The file has no directory entry and cannot be mistaken for a checkpoint.
    import tempfile

    opt.wait_for_snapshot()
    with tempfile.TemporaryFile(dir=RUNTIME, mode="w+b") as tmp:
        snap = freeze_optimizer(opt, rank, step, cursor, RUN, sig)
        src = torch.cuda.current_stream()
        stream_snapshot(tmp, snap, src.device, src.record_event())
        del snap
        live = torch.load(
            "/proc/self/fd/" + str(tmp.fileno()), map_location="cpu", weights_only=True, mmap=True
        )
        assert live["param_groups"][0]["lr"] == lr_at(step)
        assert restore_optimizer(opt, live, rank, sig, verify=True) == (step, cursor)
        assert all(p.grad is None for g in opt.param_groups for p in g["params"])
        assert len(live["state"]) == 1304 and len(opt.inner.state) == 1274
        info("OPTIMIZER_ROUND_TRIP_PASS", rank, len(live["state"]), step, cursor)
        del live


def train():
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    os.umask(0o077)
    assert int(os.environ["WORLD_SIZE"]) == WORLD and rank in range(WORLD) and local == rank % 8
    assert torch.cuda.device_count() == 8 and os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
    assert hashlib.sha256((SFT / "meanflow_checksums.json").read_bytes()).hexdigest() == BASELINE
    assert DATA.is_file() and META.is_dir()
    assert RUN.startswith("meanflow_") and Path(RUN).name == RUN and not (META / "meanflow_go").exists()
    assert not any(META.glob("metrics-*.json")) and not any(META.glob("coverage-*.json"))
    assert sha(META / "handoff.json") == os.environ["MEANFLOW_HANDOFF_SHA"]
    manifest = json.loads((META / "handoff.json").read_bytes())
    assert manifest["public_source"] == scoring.COMMIT
    assert (
        sha(critic.__file__) == manifest["critic"] == CRITIC
        and sha(graph.__file__) == manifest["graph"] == GRAPH
    )
    assert manifest["judge"] == sha(semantic.__file__)
    scoring.validate(manifest, PROFILE)
    assert manifest["lr_schedule"] == LR_SCHEDULE
    assert graph.reward.VERSION == "V1" and scoring.VERSION == "V3.1"
    assert Path(graph.reward.__file__).resolve() == ROOT.parent / "meanflow_reward.py"
    assert manifest["profile"] == PROFILE and manifest["credit_config"] == list(component.PROFILES[PROFILE])
    assert (
        manifest["thought_scale"] == THINKING
        and manifest["object_strength"] == LAMBDA
        and manifest["concurrency"] == 96
    )
    assert BATCH_SHAPE.items() <= manifest.items() and SAMPLING.items() <= manifest.items()
    _check_modules(manifest)
    assert manifest["destination"] == RUN and manifest["lr"] == LR and manifest["actor_code"] == sha(__file__)
    assert all(sha(ROOT / k) == v for k, v in manifest["modules"].items())
    assert LIMIT == 98304 and not ASYNC and LOSS_MODE == "token"
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.cuda.set_per_process_memory_fraction(0.90, local)
    assert abs(torch.cuda.get_per_process_memory_fraction(local) - 0.90) < 1e-5
    meanflow_query.install()
    import meanflow_recompute

    meanflow_recompute.install()
    import meanflow_experts_v16

    meanflow_experts_v16.install()
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=75))
    assert dist.group.WORLD.bound_device_id is None
    mesh = init_device_mesh("cuda", (DP, EP), mesh_dim_names=("dp", "ep"))
    full = init_device_mesh("cuda", (WORLD,), mesh_dim_names=("world",))
    ctrl = dist.new_group(backend="gloo", timeout=datetime.timedelta(minutes=75))
    # The eight TP4 engines use a separate, long-lived host control group.
    sampling_ctrl = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=48))
    ep = mesh["ep"].get_group()
    # Mesh process groups are constructed separately from the default group.
    # Preserve the parent 75 minute watchdog for the existing DP/EP layout.
    mesh_timeout = datetime.timedelta(minutes=75)
    for pg_name, pg, pg_size in (
        ("dp", mesh["dp"].get_group(), DP),
        ("ep", ep, EP),
        ("world", full.get_group(), WORLD),
    ):
        assert dist.get_world_size(pg) == pg_size and dist.get_backend(pg) == "nccl"
        dist.set_timeout(mesh_timeout, pg)
        info("MESH_TIMEOUT", rank, pg_name, pg_size, int(mesh_timeout.total_seconds()))
    main = rank == 0
    data_executor = ThreadPoolExecutor(1)
    if rank in LEADERS:
        dataset = data_executor.submit(load_data)
    verify_averaging(full, mesh["dp"], ep, device, rank)
    random.seed(42)
    torch.manual_seed(42)
    spec = actor_spec(SFT)
    from_checkpoint = Path(RESUME)
    assert not (META / "ready.json").exists()
    parent_ready, pinned, changed = authenticate_parent(manifest, from_checkpoint)
    meta = _verify_parent_files(from_checkpoint, rank)
    dist.barrier(group=ctrl)
    source = from_checkpoint / "hf"
    assert actor_spec(source) == spec
    proc = core.AutoProcessor.from_pretrained(source, trust_remote_code=True, local_files_only=True)
    eid = proc.tokenizer.encode("</think>", add_special_tokens=False)[-1]
    info("LOAD_BEGIN", rank, eid)
    before = time.monotonic()
    model, head, mods, expert_ids = core.setup_ep_fsdp2_model(
        str(source), mesh["dp"], full, ep, rank % 4, 4, device
    )
    trainable = validate_actor(model, spec, 4)
    not_sharded = [k for k, p in trainable.items() if not isinstance(p, DTensor)]
    assert not not_sharded, not_sharded
    assert len(expert_ids) == 80
    plans = build_plan(trainable, spec, 4)
    params = list(trainable.values())
    opt = MasterAdam(params, lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    info("LOAD_OK", rank, len(params), len(expert_ids), time.monotonic() - before)
    catalogs = [None] * WORLD
    node_data = None
    if rank in LEADERS:
        pool, digest, image_digest, paths = dataset.result()
        info("DATA_READY", len(pool), digest, image_digest)
        node_data = (digest, image_digest, paths)
    dist.all_gather_object(catalogs, node_data, group=ctrl)
    assert all(catalogs[0][:2] == catalogs[j][:2] for j in LEADERS), (
        "Actor nodes disagree on images or dataset"
    )
    digest, image_digest, paths = catalogs[8 * (rank // 8)]
    release = hashlib.sha256(json.dumps(manifest["modules"], sort_keys=True).encode()).hexdigest()
    from meanflow_pdd_v49_partition import source_signature

    def restart_signature(release):
        return hashlib.sha256(
            (
                release
                + BASELINE
                + digest
                + image_digest
                + str(list(trainable.keys()))
                + "ep4.dp8.256x5.gdpo.v5.master32.mask.t10.p95.nativefull248320.mmcache.v17.slot_sum.bounded.nested.efficient.length025.loop05.exactgeo.is08to12.tp4.v31.c6.seq98304.xml.compile_bytes."
                + LOSS_MODE
                + ".profile."
                + PROFILE
                + f".lr{LR:.9g}.obj{LAMBDA:.9g}."
                + CRITIC
                + GRAPH
            ).encode()
        ).hexdigest()

    sig = restart_signature(release)
    src = manifest["source"]
    replay = {}
    assert Path(src).name == src == B12_RUN
    original = manifest["source_release"]
    old_sig = source_signature(trainable.keys())
    assert original == PARENT_RELEASE and release != original and old_sig == PARENT_SIG and sig != old_sig
    assert (
        src == B12_RUN and meta["run"] == src and meta["signature"] == manifest["source_signature"] == old_sig
    )
    assert sha(from_checkpoint / "COMMITTED.json") == manifest["source_manifest_sha"] == PARENT_PIN
    archive = pinned
    sr = parent_ready
    assert sr["dataset_sha"] == digest and sr["image_sha"] == PARENT_IMAGES and sr["source_model"] == BASELINE
    info("PARENT_VERIFIED", rank, src, original, changed)
    assert (
        sr["loss_mode"] == LOSS_MODE
        and sr["master_precision"] == "fp32"
        and sr["overlap"]
        and sr["step_count"] == END
    )
    assert meta["policy_checksum"] == manifest["start_policy"] and all(
        (archive / f"verified-{j:02d}").is_file() for j in range(12)
    )
    assert PARENT_SHAPE.items() <= sr.items()
    assert sr["profile"] == PROFILE and sr["lr_schedule"] == PARENT_RATES
    assert sr["thought_scale"] == THINKING and sr["object_strength"] == LAMBDA
    assert sr["critic"] == pin("parent_critic") and sr["graph"] == pin("parent_graph")
    assert digest == EXPECTED_TRAIN and image_digest == EXPECTED_IMAGES
    del catalogs, node_data
    if rank in LEADERS:
        del dataset
    data_executor.shutdown()

    snap = _read_split(from_checkpoint, rank, trainable, spec, manifest)
    assert meta["signature"] == old_sig == snap["signature"] and all(
        g["lr"] == lr_at(meta["step"]) for g in snap["param_groups"]
    )
    assert len(snap["state"]) == 1304 and snap["run"] == src and snap["rank"] == rank
    last, cursor = restore_optimizer(opt, snap, rank, old_sig, verify=True)
    assert (
        last == 20
        and 0 < last <= END
        and last == meta["step"]
        and cursor == meta["cursor"]
        and snap["run"] == meta["run"]
    )
    info("STATE_RESTORED", rank, last, cursor, len(opt.inner.state), snap["run"], old_sig, sig)
    assert len(opt.inner.state) == 1274
    if main:
        sealed = snap["lookahead"]
        validate_parent_pending(sealed, last, cursor, src, old_sig)
        discarded = header(sealed)
        assert last == 20 and cursor == 960 and manifest["discarded_pending"] == {"21": discarded}
        assert not replay and not manifest["replay"]
        info("DISCARDED_PENDING", last + 1, discarded["behavior"], cursor, discarded["sha"])
        del sealed
    first = last + 1
    del snap
    assert all(x["lr"] == lr_at(first - 1) for x in opt.param_groups)
    start_spec = (
        sig,
        release,
        os.environ["MEANFLOW_HANDOFF_SHA"],
        first,
        cursor,
        LR,
        LR_SCHEDULE,
        lr_at(first - 1),
        tuple(trainable.keys()),
    )
    peers = [None] * WORLD
    dist.all_gather_object(peers, start_spec, group=ctrl)
    assert all(peer == start_spec for peer in peers)
    assert len(trainable) == 1304 and eid == 248069
    assert first - 1 == manifest["step"] and cursor == cursor_after(first - 1) == 960
    assert manifest["source"] == meta["run"] and manifest["mode"] == "restore"
    assert all(
        x["lr"] == lr_at(first - 1) and x["betas"] == (0.9, 0.95) and x["weight_decay"] == 0.01
        for x in opt.inner.param_groups
    )
    info("AGREED", rank, sig, first, cursor, LR, release)
    info("RATES", rank, LR_SCHEDULE, "current", lr_at(first - 1))
    guard = Checkpoints(rank, SFT, LOCAL, ARCHIVE, RUN, sig)
    import meanflow_phase_v76 as phase

    hand = manifest
    assert hand["destination"] == RUN and hand["lr"] == LR and hand["source"] == B12_RUN
    assert hand["start_policy"] == meta["policy_checksum"] == PARENT_POLICY
    assert hand["actor_code"] == sha(__file__) and hand["data"] == digest and hand["images"] == image_digest
    assert hand["model"] == BASELINE and hand["eval"] == EXPECTED_EVAL and hand["context"] == 139264
    assert hand["old_engine_clients"] == 0 and hand["previous_checksum"] == PARENT_POLICY
    assert hand["weight_version"] == f"{RUN}-20"
    assert sha(META / "handoff.json") == os.environ["MEANFLOW_HANDOFF_SHA"]
    assert URL == endpoint(ports()[0])
    # Prove the original 20 policy, all eight resident lanes and a byte-exact
    # full actor/Adam round trip before making the operator gate available.
    assert hand["engine_build"]["resident_engines"] is True
    assert hand["engine_build"]["weight_transport"] == "cpu_staged_nccl"
    opt.zero_grad(set_to_none=True)
    started = time.monotonic()
    got = _policy_proof(
        rank, sampling_ctrl, 20, phase.initial(rank, hand, sampling_ctrl, opt, trainable, plans)
    )
    elapsed = time.monotonic() - started
    assemble_s = phase.ACTIVE["initial_export_s"]
    send_s = phase.ACTIVE["initial_start_s"]
    assert assemble_s > 0 and send_s > 0 and elapsed >= assemble_s + send_s
    if main:
        info("INITIAL_FOUR_CHECKED", first, cursor, got)
        write_json(
            META / f"policy-{first - 1:05d}.json", dict(run=RUN, step=first - 1, signature=sig, checksum=got)
        )
        assert sha(META / "handoff.json") == os.environ["MEANFLOW_HANDOFF_SHA"]
    dist.barrier(group=ctrl)
    if main:
        info("READY_FOR_WORK", RUN, first, cursor, LOSS_MODE)
        write_json(
            META / "ready.json",
            dict(
                run=RUN,
                signature=sig,
                start=first,
                cursor=cursor,
                loss_mode=LOSS_MODE,
                policy=got,
                release=release,
                handoff_sha=sha(META / "handoff.json"),
                full_sync=elapsed,
                assemble=assemble_s,
                send=send_s,
                dataset_sha=digest,
                image_sha=image_digest,
                source_signature=old_sig,
                source_manifest=manifest["source_manifest_sha"],
                source_release=original,
                replay={key: header(receipt) for key, receipt in replay.items()},
                object_strength=LAMBDA,
                thought_scale=THINKING,
                critic=CRITIC,
                graph=GRAPH,
                lookahead_checkpoint=False,
                world=WORLD,
                dp=DP,
                ep=EP,
                policy_delivery="eight_tp4_synchronous",
                initial_proof_s=elapsed,
                resident_engines=True,
                weight_transport="cpu_staged_nccl",
                transfer_sha256=phase.ACTIVE["transfer"],
                thinking_guard="native+exact-period5+drift24",
                top_k=248320,
                support_cap=248320,
                engine_build=manifest["engine_build"],
                step_count=END,
                master_precision="fp32",
                overlap=ASYNC,
                sampling_mask=True,
                staleness_limit=int(ASYNC),
                is_clip=[0.8, 1.2],
                **SAMPLING,
                concurrency=96,
                **BATCH_SHAPE,
                max_seq_len=LIMIT,
                truncation_cost=0.25,
                attention="efficient_sdpa",
                training_budget="98304 - expanded prompt - forced tokens",
                eval_max_new_tokens=131072,
                context=139264,
                resumed_from=meta["run"],
                source_model=BASELINE,
                profile=PROFILE,
                credit_config=component.PROFILES[PROFILE],
                **scoring.details(PROFILE),
                loss_definition=(
                    "V3.1 Z(G)+0.6*Z(q), floors .01/1, pure surplus -e/(1+E+R), B4 syntax/length plus thought tail, slope=0.75, node_iou_beta=0.0, "
                    if PROFILE in component.costs.reference.CREDIT
                    else "conditional GDPO + per-gold credit, "
                )
                + "think=0.2, answer=1; denominator="
                + ("trajectory M" if component.PROFILES[PROFILE][3] else "batch tokens"),
                loop_cost=0.5,
                answer_guard="mxcell.geometry.periods1-4.document.v65",
                expert_sum="native_slot_order",
                pinned_page_mib=512,
                optimizer_checkpoint="stream-to-local-disk",
                eval_stages=list(EVAL_STAGES),
                train_pairs=5344,
                pair_archive=pin("pair_archive"),
                output_format="xml",
                gold_format="native_xml_5344",
                compiler="compile_bytes",
                judge=sha(semantic.__file__),
                learner_support="original top-p support at temperature 1.0, full log-softmax gradient",
                legacy_diagnostic_weights=[2.0, 1.4, 1.0, 0.8, 0.6],
                weights=[1.0, 0.6],
                lr=LR,
                lr_schedule=LR_SCHEDULE,
                initial_optimizer_lr=lr_at(first - 1),
                betas=[0.9, 0.95],
                weight_decay=0.01,
                clip_norm=1.0,
                thinking=True,
            ),
        )
    assert external_gate(META / "meanflow_go", "action", first - 1, sig) == "start"
    dist.barrier(group=ctrl)
    assert first == 21 and first - 1 == 20 and not replay
    for step in range(first, END + 1):
        phase.local(rank, sampling_ctrl, ("checkpoint_status", step), guard.check)
        t0 = time.monotonic()
        writer_wait = 0.0
        if step > 21:
            phase.local(rank, sampling_ctrl, ("writer", step - 1), opt.wait_for_snapshot)
            writer_wait = time.monotonic() - t0
        assert opt.local_writer is None
        torch.cuda.reset_peak_memory_stats()
        selected = pool[cursor : cursor + 256] if rank in LEADERS else None
        current = phase.batch(rank, hand, sampling_ctrl, step, cursor, selected, core, proc, eid, LOCAL)
        assert (current is not None) == main
        dist.barrier(group=sampling_ctrl)
        model.train()
        opt.zero_grad(set_to_none=True)
        if main:
            _check_batch(current, step, cursor, selected)
            info("BATCH_READY", step, "behavior", current.behavior, "cursor", cursor)
            blocks = list(pipeline(current.arrivals(t0), DP))
            assert BATCH_SHAPE["num_prompts"] == 256 and BATCH_SHAPE["group_size"] == 5
            assert (
                BATCH_SHAPE["accumulation_steps"] == len(blocks) == MICROS
                and BATCH_SHAPE["response_count"] == N
            )
            records = [r for (items, _) in blocks for r, a in items]
            component.plan(records, PROFILE, proc.tokenizer)
            render_stats = d5.plan(records, current.window)
            info("V31_SCORED", step, render_stats)
            scale = blocks[-1][1]["denominator"]
            assert scale > 0 and math.isfinite(scale)
            action_digest = current.wait()
            assert re.fullmatch("[a-f0-9]{64}", action_digest)
            eager_reduce = max(r["prompt_tokens"] + len(r["ids"]) for r in current.records.values()) > 24576
            info("STEP_BEGIN", step, "cursor", cursor, "behavior", current.behavior, "future", False)
        cursor += 256
        assert cursor == cursor_after(step)
        logs = []
        values = []
        tensor_stats = []
        batch_meta = None
        compute_s = 0.0
        first_start = None
        for i in range(MICROS):
            signal = [(blocks[i], eager_reduce, scale) if main else None]
            dist.broadcast_object_list(signal, src=0, group=sampling_ctrl if i == 0 else ctrl)
            (items, stats), eager_reduce, scale = signal[0]
            if main:
                values.extend(r for r, a in items)
            if stats is not None:
                batch_meta = stats
            owner = rank // EP
            assert len(items) == DP and (stats is not None) == (i == MICROS - 1)
            rec, adv = items[owner]
            assert rec["slot"] % DP == owner
            if first_start is None:
                first_start = time.monotonic() - t0
            t = time.monotonic()
            rec = {**rec, "image_path": paths[rec["episode_id"]]}
            sample = prepare(rec, adv, proc, eid, LIMIT)
            d5.apply(sample, rec, scale)
            ids_cpu = sample["input_ids"]
            full = ids_cpu.shape[1]
            nt = int(sample["loss_mask"].sum())
            assert (
                LIMIT >= full >= nt > 0
                and nt == rec["completion_tokens"]
                and full == nt + rec["forced_n"] + rec["prompt_tokens"]
            )
            logs.append([rec["slot"], full, nt, rec["completion_tokens"], rec["stop_reason"]])
            # Accumulate unsharded when safe. Long contexts use immediate FSDP reduction.
            # Every rank uses the same schedule, including for unequal lengths.
            sync_now = (
                i == MICROS - 1
                or eager_reduce
                or max(r["completion_tokens"] + r["prompt_tokens"] + r["forced_n"] for r, a in items) > 24576
            )
            for fm in mods:
                fm.set_requires_gradient_sync(sync_now)
            spans = sample.pop("spans")
            x = {k: v.to(device, non_blocking=True) for k, v in sample.items()}
            mask = x.pop("loss_mask")
            token_adv = x.pop("token_adv")
            mu, ri, choices = x.pop("mu"), x.pop("rows"), x.pop("support")
            if "pixel_values" in x:
                x["pixel_values"] = x["pixel_values"].to(dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with offload(full):
                    hidden = model.model(**x, use_cache=False).last_hidden_state
                loss, entropy, observed, correction = head(
                    hidden, x["input_ids"], token_adv, mask, mu, ri, choices, spans
                )
            # Keep the same gradient magnitude on average during a long-context backward.
            # The temporary 8192 scale cancels exactly after all 1280 response lengths are known.
            loss = loss * (observed / 8192.0)
            # Eight DP replicas average per-rank gradients. Each owns 160
            # unique slots. EP expert duplication is removed once by core.
            (loss * (DP / N)).backward()
            tensor_stats.append(
                torch.cat(
                    [torch.stack([loss.detach(), entropy.detach(), observed.detach()]), correction.detach()]
                )
            )
            del x, hidden, loss, entropy, mask, token_adv, observed, sample
            del correction, mu, ri, choices, spans, ids_cpu, rec, adv, items, signal
            compute_s += time.monotonic() - t
        input_finished = time.monotonic() - t0
        assert batch_meta is not None
        denom = batch_meta["denominator"]
        assert denom == scale
        if main:
            assert len(values) == N and {r["slot"] for r in values} == set(range(N))
            del blocks, records
        assert len(logs) == len(tensor_stats) == MICROS
        metrics = torch.stack(tensor_stats).sum(dim=0, dtype=torch.float64)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        total_tokens, means = _prepare_metrics(metrics.tolist(), denom)
        del metrics, tensor_stats
        loss, ent, trained, count, dl, adl, clipped, rs, r2, cs, c2 = means
        if (
            not all(math.isfinite(t) for t in (count, dl, adl, clipped, rs, r2, cs, c2))
            or count <= 0
            or r2 <= 0
        ):
            raise FloatingPointError("IS stats")
        assert abs(trained - count) < 0.05
        if not all(math.isfinite(x) for x in (loss, ent, trained)) or trained < 1:
            raise FloatingPointError("metrics")
        norm_factor = (8192.0 / trained) / denom
        gnorm = core.scale_and_clip_grads(
            params, expert_ids, DP, WORLD, 1.0, device, normalization=norm_factor
        )
        if not math.isfinite(gnorm):
            raise FloatingPointError(gnorm)
        # All optimizer state changes are complete. Only this step's action
        # archive and full native EP4/DP8 reconstruction can enter the next phase.
        assert opt.local_writer is None
        effective_lr = reference.configure_update(opt, LR_SCHEDULE, step)
        opt.step()
        assert all(g["lr"] == effective_lr for g in opt.inner.param_groups)
        opt.zero_grad(set_to_none=True)
        update_s = time.monotonic() - t0
        if main:
            batch_meta.update(current.stats())
            batch_meta.update(
                action_digest=action_digest,
                forced=sum(r["forced_n"] for r in values),
                is_clip_fraction=clipped / count,
                is_ratio=rs / count,
                is_ess=rs * rs / (r2 * count),
                bounded_ess=cs * cs / (c2 * count),
                mean_log_ratio=dl / count,
                mean_abs_log_ratio=adl / count,
                next_roll_s=0.0,
                next_replay_s=0.0,
                current_wait_s=batch_meta["rollout_s"],
                update_s=update_s,
                next_ready_s=None,
                next_overlap_s=0.0,
            )
        del current, selected
        if step == first:
            # Retain the one-time native post-update optimizer round trip.
            assert_moments(opt, rank, step, cursor, sig)
            dist.barrier(group=ctrl)
            if main:
                info("FULL_STATE_TEST_PASSED", step)
        dist.barrier(group=sampling_ctrl)
        pre_sync = time.monotonic() - t0
        # Stage exactly once. The four checkpoint leaders borrow the very
        # same CPU tensors as the resident weight senders on archive steps.
        keep = True
        started = time.monotonic()
        staged, transfer = phase.stage(rank, hand, sampling_ctrl, step, trainable, plans)
        assemble_s = time.monotonic() - started
        hot = None
        if keep:
            hot = guard.export(step, cursor, staged, transfer, sampling_ctrl)
            assert hot["step"] == step and hot["run"] == RUN and hot["signature"] == sig
            assert (
                hot["cursor"] == cursor
                and hot["world"] == WORLD
                and re.fullmatch("[0-9a-f]{64}", hot["sha256"])
            )
            assert hot["path"] == str(LOCAL / f"step-{step:05d}") and hot["transfer_sha256"] == transfer
            frozen, _ = phase.local(
                rank,
                sampling_ctrl,
                ("freeze", step),
                lambda: freeze_optimizer(opt, rank, step, cursor, RUN, sig),
            )
        started = time.monotonic()
        policy = phase.start(rank, hand, sampling_ctrl, step, staged, transfer, opt, trainable)
        del staged
        send_s = time.monotonic() - started
        assert assemble_s > 0 and send_s > 0
        sync_s = assemble_s + send_s
        checked = time.monotonic()
        chk = _policy_proof(rank, sampling_ctrl, step, policy)
        assert chk != got, ("unchanged served weights", step)
        got = chk
        if main:
            if keep:
                write_json(
                    META / f"policy-{step:05d}.json", dict(run=RUN, step=step, signature=sig, checksum=got)
                )
            info("POLICY_CHECKED", step, chk, transfer, hot["sha256"] if keep else None)
        dist.barrier(group=sampling_ctrl)
        checksum_s = time.monotonic() - checked
        if keep:
            phase.checkpoint(rank, sampling_ctrl, step, cursor, hot, guard, opt, got, frozen)
            del frozen
            if main:
                batch_meta["pending"] = None
        duration = time.monotonic() - t0
        reports = [None] * WORLD if main else None
        dist.gather_object(
            (logs, torch.cuda.max_memory_allocated() / 2**30, compute_s, effective_lr),
            reports,
            dst=0,
            group=ctrl,
        )
        if main:
            ledger = _ledger(reports, step, total_tokens)
            if effective_lr != lr_at(step - 1):
                info("RATE_CHANGED", step, lr_at(step - 1), effective_lr, "all_ranks", len(reports))
            busy_until = batch_meta["current_wait_s"]
            batch_meta["rollout_s"] = batch_meta["source_rollout_s"]
            batch_meta.update(
                policy_checksum=got,
                hot_sha256=hot["sha256"] if keep else None,
                resident_engines=True,
                weight_transport="cpu_staged_nccl",
                policy_delivery="eight_tp4_synchronous",
                transfer_sha256=transfer,
                phase_export_s=assemble_s,
                phase_start_s=send_s,
            )
            row = dict(
                batch_meta,
                **BATCH_SHAPE,
                **SAMPLING,
                step=step,
                lr=effective_lr,
                lr_schedule=LR_SCHEDULE,
                lr_ranks=len(reports),
                timestamp=time.strftime("%F %T"),
                actor_loss=loss * norm_factor,
                loss_mode=LOSS_MODE,
                entropy=ent,
                grad_norm=gnorm,
                avg_train_tokens=trained,
                max_train_seq=max(r[1] for r in ledger),
                truncated=0,
                over_old_cap=sum(r[1] > 16384 for r in ledger),
                old_cap_dropped=sum(max(0, r[1] - 16384) for r in ledger),
                step_s=duration,
                sync_s=sync_s,
                first_train_s=first_start,
                train_s=compute_s,
                post_roll_s=max(0.0, update_s - busy_until),
                drain_s=max(0.0, pre_sync - update_s),
                host_input_wait_s=input_finished - compute_s,
                finalize_s=update_s - input_finished,
                assemble_s=assemble_s,
                transfer_s=send_s,
                checkpoint_stage_s=duration - pre_sync - sync_s,
                checksum_s=checksum_s,
                writer_wait_s=writer_wait,
                rollout_idle_s=max(0.0, duration - busy_until),
                train_response_tokens=sum(r[2] for r in ledger),
                generated_tokens=sum(r[3] for r in ledger),
                peak_gib=max(x[1] for x in reports),
                checkpoint=keep,
                version=f"{RUN}-{step}",
                cursor=cursor,
            )
            lengths = sorted(x[1] for x in ledger)
            assert row["generated_tokens"] == row["train_response_tokens"] and lengths[-1] <= LIMIT
            row.update(
                median_seq=(lengths[639] + lengths[640]) / 2,
                p95_seq=lengths[1215],
                max_seq_len=LIMIT,
                hits_at_limit=lengths.count(LIMIT),
                early_reduce=eager_reduce,
                no_close_room=sum(r["stop_detail"] == "no_room_for_think_close" for r in values),
            )
            row["max_support"] = max(int(r["lengths"].max()) for r in values)
            # Store only scalars and episode identities, after the measured step.
            # Action IDs and behavior probabilities remain in the local packed archive.
            from meanflow_pipeline_v66 import effective

            ordered = sorted(values, key=lambda r: r["slot"])
            checked_adv, _ = effective(ordered, 5)
            details = []
            for r, v in zip(ordered, checked_adv, strict=True):
                x = {
                    k: r[k]
                    for k in (
                        "slot",
                        "group_idx",
                        "episode_id",
                        "policy",
                        "seed",
                        "prompt_tokens",
                        "completion_tokens",
                        "first_n",
                        "forced_n",
                        "stop_reason",
                        "stop_detail",
                        "global_reward",
                        "think_detail",
                        "cut",
                        "object_spans",
                        "canonical_pred",
                        "canonical_target",
                        "canonical_match",
                        "canonical_strict",
                        "canonical_gold",
                        "canonical_status",
                        "finish_reason",
                        "critic_reward",
                        "budget_penalty",
                        "r_compile",
                        "r_recall",
                        "r_box",
                        "r_label",
                        "r_style",
                    )
                }
                close = (r["ids"] == eid).nonzero()[0]
                x.update({k: r[k] for k in ("r_picture", "picture", "picture_targets", "native_graph")})
                x.update(
                    ignored_images=r["ignored_images"],
                    advantage=v,
                    multiple=int((r["lengths"] > 1).sum()),
                    think_tokens=min(int(close[0]) + 1, r["first_n"])
                    if len(close)
                    else r["completion_tokens"],
                )
                x.update(
                    {
                        k: r[k]
                        for k in (
                            "gold_index",
                            "repair",
                            "component_delta",
                            "coverage_delta",
                            "syntax_relief",
                            "weighted_length",
                            "length_scale",
                            "extra_penalty",
                            "peer_count",
                            "peer_median",
                            "length_target",
                            "length_cost",
                            "header_mark",
                        )
                    }
                )
                if PROFILE in component.costs.reference.CREDIT:
                    x.update({name: r[name] for name in component.costs.reference.FIELDS})
                delta, v = d5.feedback(x, r, v)
                at = r["header_mark"]
                x["header_delta"] = float(delta[at["token"]]) if at else 0.0
                x.update(
                    object_count=len(x["object_spans"]),
                    credit_tokens=int((delta != 0.0).sum()),
                    credit_flips=component.count_flips(delta, v, x["think_tokens"]),
                    zero_to_negative=int((delta < 0.0).sum()) if v == 0.0 else 0,
                    zero_to_positive=int((delta > 0.0).sum()) if v == 0.0 else 0,
                    object_residual_sum=math.fsum(float(delta[a]) for a, b, q in x["object_spans"]),
                    token_residual_sum=float(delta.sum(dtype="float64")),
                    credit_abs=float(abs(delta).sum(dtype="float64")),
                )
                details.append(x)
            if PROFILE in component.costs.reference.CREDIT:
                row["reference"] = component.costs.reference.metrics(details)
            sampled = [t["picture"] for t in details if t["picture"] is not None]
            row["pictures"] = {
                k: sum(p[k] for p in sampled)
                for k in ("targets", "predicted", "paired", "correct", "positive", "missed", "extra")
            }
            row["pictures"]["valid"] = len(sampled)
            row["pictures"]["reward_sum"] = math.fsum(p["reward"] for p in sampled)
            row["object_strength"] = LAMBDA
            for name in (
                "credit_tokens",
                "credit_flips",
                "zero_to_negative",
                "zero_to_positive",
                "object_residual_sum",
                "token_residual_sum",
                "credit_abs",
                "object_count",
            ):
                row[name] = sum(t[name] for t in details)
            row.update(
                profile=PROFILE,
                credit_config=component.PROFILES[PROFILE],
                **scoring.details(PROFILE),
                loss_reduction="trajectory_M" if component.PROFILES[PROFILE][3] else "batch_tokens",
                syntax_relief_n=sum(t["syntax_relief"] > 0 for t in details),
                component_tokens=sum(
                    hi - lo
                    for t in details
                    for (lo, hi, _), v in zip(t["object_spans"], t["component_delta"], strict=True)
                    if v
                ),
                coverage_n=sum(t["coverage_delta"] != 0 for t in details),
            )
            d5.metrics(row, details, render_stats)
            assert not row["restored_prefetch"] and not row["replayed"]
            assert row["behavior"] == step - 1 and row["staleness"] == 0 and row["rollout_s"] is not None
            source_policy = run_name("original") + "-20" if step == 21 else f"{RUN}-{step - 1}"
            assert len(details) == N and all(t["policy"] == source_policy for t in details)
            assert row["source_policy"] == source_policy
            assert row["max_support"] < 248320
            write_json(
                META / f"feedback-{step:05d}.json",
                dict(
                    samples=details,
                    step=step,
                    reward_version="V3.1",
                    action_digest=action_digest,
                    advantage_error=row["advantage_error"],
                ),
            )
            write_json(META / f"metrics-{step:05d}.json", row)
            write_json(META / f"coverage-{step:05d}.json", ledger)
            info("STEP_COMMITTED", json.dumps(row, allow_nan=False))
            del values, ordered, details, checked_adv, r, x, delta, sampled
        if step in EVAL_STAGES:
            if main:
                info("EVAL_BEGIN", step)
                evaluate32(META / f"meanflow_eval_{step:05d}", proc, eid, f"{RUN}-{step}")
                verify_eval(step)
                assert core.detect_stage2_ir_loop is detect_stage2_ir_loop
                assert sha(META / "handoff.json") == os.environ["MEANFLOW_HANDOFF_SHA"]
        # The complete evaluation belongs to the current, still-loaded policy.
        # Do not begin another rollout (or release the final policy) ahead of it.
        dist.barrier(group=sampling_ctrl)
    phase.local(rank, sampling_ctrl, ("writer", step), opt.wait_for_snapshot)
    phase.finish(rank, hand, sampling_ctrl, step)
    dist.barrier(group=sampling_ctrl)
    guard.check(finish=True)
    dist.barrier(group=ctrl)
    dist.destroy_process_group()
    info("RUN_FINISHED", RUN, step, rank, cursor)


if __name__ == "__main__":
    train()
