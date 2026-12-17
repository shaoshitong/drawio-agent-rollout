"""Synchronous A14 loopback engines. Each invocation owns only the two declared lanes of its host."""

from pathlib import Path as P
import hashlib, os, re, time, stat, subprocess, socket, tempfile, json
from urllib import request
from concurrent.futures import ThreadPoolExecutor

ROOT = P(__file__).resolve().parent
from meanflow_runtime import (
    checked_root,
    run_name,
    directory,
    config_env,
    pin,
    workers,
    ports,
    command_digest,
    resident_digest,
)

RT = checked_root()
RUN = run_name()
LOCAL = RT / RUN
SOURCE = directory("resume")
POLICY0 = pin("parent_policy")
KEY = directory("auth_file")
EXE = directory("engine_python")
ACT = directory("actor_python")


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def regular(f):
    f = P(f)
    assert f.resolve(strict=True) == f and f.is_file(), f
    return f


def load(f):
    return json.loads(regular(f).read_bytes())


def absent(f):
    return not os.path.lexists(f) and f.resolve() == f


def sync(d):
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write(f, doc):
    f = P(f)
    assert f.resolve() == f and (f.is_relative_to(LOCAL) or f.is_relative_to(SOURCE.parent)) and absent(f), f
    f.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    data = encode(doc)
    with tempfile.NamedTemporaryFile(prefix="meanflow_", suffix=".tmp", dir=f.parent, delete=False) as h:
        h.write(data)
        h.flush()
        os.fsync(h.fileno())
    assert absent(f)
    os.replace(h.name, f)
    sync(f.parent)
    assert load(f) == doc


def proc(pid, field):
    return P("/proc", str(pid), field)


def args(pid):
    return proc(pid, "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")


def state(pid):
    s = proc(pid, "stat").read_text().rsplit(")", 1)[1].split()
    return [int(s[1]), int(s[19])]


def alive(job):
    try:
        return state(job[0])[1] == job[1]
    except (FileNotFoundError, ProcessLookupError):
        return False


def cards(pid):
    return [
        x.split("=", 1)[1]
        for x in proc(pid, "environ").read_bytes().decode().split("\0")
        if x.startswith("CUDA_VISIBLE_DEVICES=")
    ]


def query(key):
    z = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + key, "--format=csv,noheader,nounits"], text=True, timeout=25
    )
    q = [int(x.strip()) for x in z.splitlines()]
    assert len(q) == 8
    return q


def guard(plan):
    node = plan["node"]
    assert (
        __debug__
        and type(node) is int
        and node in NODES
        and plan["host"] == workers()[node] == socket.gethostname()
    )
    local_mount = directory("runtime_mount")
    remote_mount = directory("archive_mount")
    assert local_mount != remote_mount and os.path.ismount(local_mount) and os.path.ismount(remote_mount)
    assert RT.resolve() == RT and RT.is_relative_to(local_mount) and SOURCE.is_relative_to(RT)
    assert directory("archive_root").resolve() == directory("archive_root") and directory(
        "archive_root"
    ).is_relative_to(remote_mount)
    a = plan["watch"]
    b = plan["hold"]
    assert a > 1 and b > 1 and a != b
    pid1 = proc(1, "cmdline").read_bytes().replace(b"\0", b" ").decode()
    assert pid1 and command_digest(1) == pin("entry_command")
    assert [pid1, state(1), state(a), state(b)] == plan["gp"]
    assert command_digest(a) == pin("watch_command") and command_digest(b) == pin("hold_command")
    assert sha(regular(directory("watch_script")).read_bytes()) == pin("watch_script")
    assert stat.S_IMODE(regular(KEY).stat().st_mode) == 0o600 and len(KEY.read_bytes()) == 48
    assert ACT.is_file() and EXE.is_file()
    return True


def pulse(plan):
    ts = time.monotonic()
    while True:
        assert guard(plan)
        u = query("utilization.gpu")
        if min(u) >= 20:
            return u
        if time.monotonic() - ts > 90:
            raise RuntimeError(("GPU utilization", u))
        time.sleep(1.1)


def redacted(value):
    value = value.replace(KEY.read_text().strip(), "[private]")
    value = re.sub(
        r"(?i)(--(?:admin-)?api-key|--token|--password|--secret|authorization)(?:=|\s+)\S+",
        r"\1 [private]",
        value,
    )
    return re.sub(r"[a-zA-Z0-9+/=_-]{140,}", "[encoded]", value)


def tail(f, limit=3500):
    with regular(f).open("rb") as src:
        src.seek(max(0, f.stat().st_size - limit))
        b = src.read(limit)
    return redacted(b.decode("utf-8", "replace"))


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("Engine redirects are disabled")


def api(lane, route, data=None):
    assert lane["port"] in ports()
    assert (route in ("model_info", "v1/loads", "health") and data is None) or (
        route in ("weights_checker", "resume_memory_occupation", "release_memory_occupation")
        and isinstance(data, dict)
    )
    req = request.Request("http://127.0.0.1:%d/%s" % (lane["port"], route))
    if data is not None:
        req.add_header("Authorization", "Bearer " + KEY.read_text().strip())
        req.add_header("Content-Type", "application/json")
        req.data = encode(data)
    with request.build_opener(request.ProxyHandler({}), _NoRedirect()).open(
        req, timeout=180 if data is not None else 20
    ) as f:
        assert f.status == 200
        return 200 if route == "health" else json.load(f)


def check_job(x):
    pid, born = x["job"]
    assert pid > 1 and pid != os.getpid() and state(pid) == [x["parent"], born]
    argv = args(pid)
    assert argv[:5] == [str(EXE), "-B", str(ROOT / "meanflow_resident" / "meanflow_boot.py"), "serve", "--"]
    assert (
        x["parent"] == 1
        and x["lane"] in (0, 1)
        and x["cards"] == ",".join(str(j + 4 * x["lane"]) for j in range(4))
        and cards(pid) == [x["cards"]]
    )
    assert all(
        argv.count("--" + k) == 1 and argv[argv.index("--" + k) + 1] == v
        for k, v in {
            "host": "127.0.0.1",
            "tp-size": "4",
            "port": str(x["port"]),
            "model-path": x["view"],
            "context-length": "139264",
            "mem-fraction-static": "0.72",
            "sampling-mask-max-tokens": "248320",
            "stream-interval": "48",
            "random-seed": "42",
            "mm-preprocess-cache-size-mb": "2048",
        }.items()
    )
    assert not any(k.split("=", 1)[0] in ("--admin-api-key", "--api-key") for k in argv)
    assert "MEANFLOW_CONFIG=" + config_env()["MEANFLOW_CONFIG"] in proc(
        pid, "environ"
    ).read_bytes().decode().split("\0")
    assert all(
        argv.count(flag) == 1
        for flag in ("--incremental-streaming-output", "--enable-memory-saver", "--enable-weights-cpu-backup")
    )
    assert x["view"] == str(RT / ("meanflow_engine_" + x["name"]))
    assert P(x["view"]).resolve() == P(x["view"])
    if x["log"]:
        assert os.readlink(proc(pid, "fd/1")) == x["log"]
    return pid


def empty(x):
    check_job(x)
    assert api(x, "health") == 200
    v = api(x, "model_info")["weight_version"]
    t = api(x, "v1/loads")
    assert t["num_accelerators"] == 4 and len(t["loads"]) == 1
    q = t["loads"][0]
    assert q["num_running_reqs"] == q["num_waiting_reqs"] == 0, (
        x["port"],
        v,
        q["num_running_reqs"],
        q["num_waiting_reqs"],
    )
    return v


def checksum(x):
    h = api(x, "weights_checker", dict(action="checksum", selector="target"))
    assert h["success"] and re.fullmatch("[a-f0-9]{64}", h["per_engine_checksum"])
    return h["per_engine_checksum"]


def both(fn, lanes):
    assert len(lanes) == 2 and [x["lane"] for x in lanes] == [0, 1]
    with ThreadPoolExecutor(2) as ex:
        return list(ex.map(fn, lanes))


def env():
    out = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            (
                "MEANFLOW_",
                "HF_",
                "HUGGINGFACE_",
                "TRANSFORMERS_",
                "TORCHELASTIC_",
                "NCCL_",
                "TORCH_NCCL_",
                "MASTER_",
                "GLOO_",
                "RANK",
                "WORLD_SIZE",
                "LOCAL_RANK",
                "GROUP_RANK",
                "LOCAL_WORLD_SIZE",
                "ROLE_RANK",
                "PYTORCH_CUDA_ALLOC_CONF",
                "PYTORCH_ALLOC_CONF",
            )
        )
        and k not in ("CUDA_VISIBLE_DEVICES", "PYTHONPATH", "PYTHONHOME", "LD_PRELOAD")
    }
    hub = str(RT / "meanflow_cache/hub")
    out.update(
        HF_HOME=str(RT / "meanflow_cache"),
        HF_HUB_CACHE=hub,
        HUGGINGFACE_HUB_CACHE=hub,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    out.update(config_env())
    return out


START = 20
ORIGINAL = run_name("original")
ORIGINAL_VERSION = ORIGINAL + "-20"
ARCHIVE = directory("original_rollout")
PARENT_PIN = pin("parent_manifest")
PROCESSOR = pin("processor")
# Each digest covers the complete original receipt, including the corresponding
# payload SHA-256, original policy, ordered IDs, generation settings and times.
FIRST_PINS = (pin("first_0"), pin("first_1"))
NODES = (0, 1, 2, 3)
HOME = directory("resident_state")
GATE = LOCAL / "meanflow_first/meanflow_gate.json"


def verify_first(docs):
    assert type(docs) is list and len(docs) == 2
    for i, d in enumerate(docs):
        raw = json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        assert sha(raw) == FIRST_PINS[i]
        assert d["run"] == ORIGINAL and d["weight_version"] == ORIGINAL_VERSION
        assert (d["node"], d["step"], d["policy"], d["cursor"], d["count"]) == (i, 21, 20, 960, 640)
        assert d["source_manifest_sha"] == PARENT_PIN and d["processor_sha"] == PROCESSOR
        assert d["actions"] == d["tokens"] + d["forced"] and d["group_size"] == 5
    assert docs[0]["ids_sha"] == docs[1]["ids_sha"] and docs[0]["half_ids_sha"] != docs[1]["half_ids_sha"]
    return True


def archived(i, docs):
    # The previous run may never be a destination. Verify its receipt and file
    # identity before reading, then recheck the hash in the restricted decoder.
    assert i in (0, 1) and verify_first(docs)
    assert ARCHIVE.is_dir() and ARCHIVE.resolve(strict=True) == ARCHIVE
    d = docs[i]
    q = regular(ARCHIVE / f"half-{i}.json")
    z = regular(ARCHIVE / f"half-{i}.pkl")
    assert load(q) == d
    for p in (q, z):
        st = p.stat()
        assert st.st_nlink == 1 and stat.S_IMODE(st.st_mode) == 0o600 and st.st_uid == os.getuid()
    assert z.stat().st_size == d["bytes"]
    return z


def verify_first_files(docs):
    for i in (0, 1):
        z = archived(i, docs)
        with z.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == docs[i]["sha256"]
    return True


def workdir(policy):
    assert type(policy) is int and START <= policy <= 1000
    return LOCAL / "meanflow_first" if policy == START else LOCAL / "meanflow_phase" / f"step-{policy:05d}"


def batchdir(step):
    assert type(step) is int and START + 1 < step <= 1000
    return LOCAL / "meanflow_batch" / f"step-{step:05d}"


def verify_half(doc, step, node, code):
    assert type(step) is int and 22 <= step <= 1000 and type(node) is int and node in NODES
    assert (
        doc["run"] == RUN
        and doc["step"] == step
        and doc["policy"] == step - 1
        and doc["cursor"] == 960 + (step - 21) * 256
    )
    assert doc["node"] == node and doc["code"] == code and doc["weight_version"] == RUN + "-" + str(step - 1)
    assert (
        doc["count"] == 320 and doc["protocol"] == 5 and doc["num_prompts"] == 256 and doc["group_size"] == 5
    )
    assert (
        0 < doc["tokens"] <= doc["actions"] <= 98304 * 320 and doc["actions"] == doc["tokens"] + doc["forced"]
    )
    assert 0 < doc["elapsed"] < 86400 and 0 < doc["bytes"] < 128 * (1 << 30)
    for k in (
        "sha256",
        "ids_sha",
        "half_ids_sha",
        "dataset_sha",
        "processor_sha",
        "image_sha",
        "code",
        "release",
    ):
        assert re.fullmatch("[a-f0-9]{64}", doc[k])
    assert doc["source_manifest_sha"] == PARENT_PIN and doc["processor_sha"] == PROCESSOR
    return doc


def verify_pair(docs, step, code):
    assert len(docs) == len(NODES)
    for i, d in enumerate(docs):
        verify_half(d, step, i, code)
    for k in ("ids_sha", "dataset_sha", "image_sha", "release", "processor_sha", "weight_version", "cursor"):
        assert all(d[k] == docs[0][k] for d in docs)
    for k in ("half_ids_sha", "sha256"):
        assert len({d[k] for d in docs}) == len(docs)
    return True


def verify_local(step, node, code):
    folder = batchdir(step)
    q = folder / f"half-{node}.json"
    z = folder / f"half-{node}.pkl"
    assert (
        folder.is_dir()
        and folder.resolve() == folder
        and folder.stat().st_uid == os.getuid()
        and stat.S_IMODE(folder.stat().st_mode) == 0o700
    )
    for f in (q, z):
        st = regular(f).stat()
        assert st.st_nlink == 1 and stat.S_IMODE(st.st_mode) == 0o600 and st.st_uid == os.getuid()
    d = verify_half(load(q), step, node, code)
    assert z.stat().st_size == d["bytes"]
    with z.open("rb") as h:
        assert hashlib.file_digest(h, "sha256").hexdigest() == d["sha256"]
    return d


def ownership(plan, lanes, policy):
    assert guard(plan) and type(policy) is int and 20 <= policy <= 1000
    assert HOME.resolve() == HOME and HOME.is_dir()
    assert len(lanes) == 2 and [x["lane"] for x in lanes] == [0, 1]
    for x in lanes:
        n = x["lane"]
        assert x == load(HOME / f"meanflow_lane_{n}.json") and x["name"] == f"{RUN}_resident_p{n}"
        assert x["log"] == str(HOME / f"meanflow_tp4_{n}.log") and x["port"] == ports()[n]
        assert x["parent"] == 1 and check_job(x) not in (1, plan["watch"], plan["hold"])
    return True


def serving(plan, lanes, policy, digest=None):
    assert ownership(plan, lanes, policy)
    versions = both(empty, lanes)
    assert versions == [RUN + "-" + str(policy)] * 2, versions
    cs = both(checksum, lanes)
    assert cs[0] == cs[1] and (digest is None or cs[0] == digest), (cs, digest)
    assert both(empty, lanes) == versions
    return cs[0]


def mem_action(x, mode):
    assert mode in ("release", "resume") and check_job(x) > 1
    r = api(x, mode + "_memory_occupation", {})
    if r is not None:
        assert r.get("success") is True, (mode, str(r)[:150])
    assert check_job(x) > 1
    return True


def switch(plan, lanes, policy, digest, mode):
    assert ownership(plan, lanes, policy) and re.fullmatch("[0-9a-f]{64}", digest)
    assert mode in ("release", "resume")
    version = RUN + "-" + str(policy)
    if mode == "release":
        assert serving(plan, lanes, policy, digest) == digest
    before = query("memory.free")
    then = time.monotonic()
    assert both(lambda x: mem_action(x, mode), lanes) == [True, True]
    elapsed = time.monotonic() - then
    assert ownership(plan, lanes, policy)
    if mode == "resume":
        assert serving(plan, lanes, policy, digest) == digest
    after = query("memory.free")
    delta = [(a - b) * (1 if mode == "release" else -1) for a, b in zip(after, before)]
    assert min(delta) > 65000, (mode, before, after)
    result = dict(
        run=RUN,
        mode=mode,
        policy=policy,
        version=version,
        checksum=digest,
        node=plan["node"],
        jobs=[x["job"] for x in lanes],
        before=before,
        free=after,
        delta=delta,
        seconds=elapsed,
        stamp=time.time(),
        util=pulse(plan),
    )
    print(
        "ENGINE_MEMORY",
        mode,
        plan["node"],
        policy,
        min(delta),
        min(after),
        round(elapsed, 3),
        result["jobs"],
        flush=True,
    )
    return result


def announce(plan, lanes, policy, digest, transfer):
    assert 21 <= policy <= 1000 and ownership(plan, lanes, policy)
    vs = both(empty, lanes)
    assert vs == [RUN + "-" + str(policy)] * 2 and re.fullmatch("[a-f0-9]{64}", transfer)
    pub = dict(
        run=RUN,
        policy=policy,
        checksum=digest,
        versions=vs,
        transfer_sha256=transfer,
        jobs=[x["job"] for x in lanes],
        util=pulse(plan),
        time=time.time(),
    )
    write(workdir(policy) / "meanflow_published.json", pub)
    return pub


def collect(plan, lanes, policy, code):
    assert ownership(plan, lanes, policy) and START < policy < 1000
    assert both(empty, lanes) == [RUN + "-" + str(policy)] * 2
    node = plan["node"]
    folder = batchdir(policy + 1)
    d = workdir(policy)
    assert absent(folder) and regular(ROOT / "meanflow_collect_v76.py")
    cmd = [
        str(ACT),
        "-B",
        "-u",
        str(ROOT / "meanflow_collect_v76.py"),
        "--node",
        str(node),
        "--urls",
        *[f"http://127.0.0.1:{x['port']}" for x in lanes],
        "--cursor",
        str(960 + (policy - 20) * 256),
        "--policy",
        str(policy),
        "--folder",
        str(folder),
        "--model",
        str(SOURCE / "hf"),
    ]
    e = env()
    e.update(CUDA_VISIBLE_DEVICES="", MEANFLOW_RUN=RUN)
    log = d / "meanflow_collect.log"
    with log.open("xb") as out:
        os.fchmod(out.fileno(), 0o600)
        p = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=e,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        write(d / "meanflow_job.json", dict(job=[p.pid, state(p.pid)[1]], start=time.time(), cmd=cmd))
        rc = p.wait()
    if rc != 0 or "A14_COLLECT_PASS " not in tail(log):
        raise RuntimeError(("collector", node, policy, rc))
    return verify_local(policy + 1, node, code)


def devices(plan, lanes, require_sleep):
    """Account for the guard, eight TP workers and optional server CUDA contexts by PCI device."""
    assert isinstance(require_sleep, bool)
    assert ownership(plan, lanes, 20)

    def rows(keys):
        vals = subprocess.check_output(
            ["nvidia-smi", keys, "--format=csv,noheader,nounits"], text=True, timeout=25
        ).splitlines()
        return [[s.strip() for s in r.split(",")] for r in vals if r.strip()]

    cards0 = rows("--query-gpu=index,uuid,memory.free")
    assert len(cards0) == 8 and sorted(int(n) for n, u, f in cards0) == list(range(8))
    if require_sleep:
        assert min(int(f) for n, u, f in cards0) > 110000, cards0
    ids = {u: int(n) for n, u, f in cards0}
    assert len(ids) == 8 and all(u.startswith("GPU-") for u in ids)
    holders = rows("--query-compute-apps=gpu_uuid,pid")
    assert len(holders) == len(set(tuple(t) for t in holders))
    assert {u for u, p in holders if int(p) == plan["watch"]} == set(ids)
    parents = {}
    proof = []
    for uid, value in holders:
        pid = int(value)
        card = ids[uid]
        lane = lanes[card // 4]
        if pid == plan["watch"]:
            continue
        assert pid > 1 and pid != os.getpid() and card // 4 == lane["lane"]
        if pid == lane["job"][0]:
            assert check_job(lane) == pid and card // 4 == lane["lane"] and pid not in parents
            parents[pid] = card
            continue
        who = args(pid)[0].rstrip(" ")
        assert re.fullmatch(r"sglang::scheduler_TP[0-3]", who) and int(who[-1]) == card % 4, who[:45]
        # setproctitle can overwrite a scheduler's initial environ in /proc.
        # Check the actual device UUID and TP index, direct signed launcher,
        # executable, working directory and both original log descriptors.
        parent = lane["job"][0]
        assert state(pid)[0] == parent and check_job(lane) == parent
        assert cards(pid) in ([], [lane["cards"]])
        assert (
            os.readlink(proc(pid, "exe")) == os.readlink(proc(parent, "exe")) == str(EXE.resolve(strict=True))
        )
        assert os.readlink(proc(pid, "cwd")) == os.readlink(proc(parent, "cwd"))
        for s in ("fd/1", "fd/2"):
            assert os.readlink(proc(pid, s)) == os.readlink(proc(parent, s)) == lane["log"]
        ancestry = []
        p = pid
        while p != lane["job"][0]:
            assert p > 1 and p not in ancestry and len(ancestry) < 6, (card, p, ancestry)
            ancestry.append(p)
            p = state(p)[0]
        assert check_job(lane) == p and state(pid)[1] >= lane["job"][1]
        proof.append(dict(gpu=card, uid=uid, pid=pid, who=who, birth=state(pid)[1], chain=ancestry, server=p))
    assert sorted(t["gpu"] for t in proof) == list(range(8)) and len({t["pid"] for t in proof}) == 8
    for r in proof:
        r["server_device"] = parents.get(r["server"])
    return sorted(proof, key=lambda x: x["gpu"])


def sleeping(plan, lanes):
    return devices(plan, lanes, True)


def gate(cfg, ii):
    """Authenticate all four sleeping TP4 pairs against a single signed gate."""
    assert __debug__ and type(ii) is int and ii in NODES and cfg["resident_engines"] is True
    assert (
        cfg["weight_transport"] == "cpu_staged_nccl" and cfg["ports"] == list(ports()) and cfg["world"] == 32
    )
    assert (
        cfg["layout"] == "tp4" and cfg["port"] == ports()[0] and len(cfg["guards"]) == len(cfg["lanes"]) == 4
    )
    raw = regular(GATE).read_bytes()
    assert sha(raw) == cfg["gate_sha256"]
    doc = json.loads(raw)
    assert doc["run"] == RUN and doc["version"] == RUN + "-" + str(START) and doc["step"] == START
    assert doc["start_policy"] == POLICY0 and doc["mode"] == "resident"
    assert doc["workers"] == workers()
    assert doc["guards"] == cfg["guards"] and doc["lanes"] == cfg["lanes"]
    assert doc["transport"] == cfg["memory_patch"] == resident_digest() == pin("resident")
    assert len(doc["sleep"]) == len(doc["probes"]) == 4
    assert verify_first(doc["first"]["halves"])
    for i in NODES:
        q = cfg["guards"][i]
        lanes = cfg["lanes"][i]
        saved = doc["sleep"][i]
        assert q["node"] == i and q["host"] == doc["workers"][i]
        assert [x["lane"] for x in lanes] == [0, 1] and [x["port"] for x in lanes] == cfg["ports"]
        assert [x["cards"] for x in lanes] == ["0,1,2,3", "4,5,6,7"]
        assert len({x["job"][0] for x in lanes}) == 2
        assert saved["node"] == i and saved["run"] == RUN and saved["version"] == doc["version"]
        assert saved["checksum"] == POLICY0 and saved["policy"] == START and saved["mode"] == "release"
        assert saved["jobs"] == [x["job"] for x in lanes]
        assert len(saved["free"]) == len(saved["delta"]) == len(saved["util"]) == 8
        assert min(saved["free"]) > 110000 and min(saved["delta"]) > 65000 and min(saved["util"]) >= 20
        assert [h["gpu"] for h in saved["holders"]] == list(range(8))
        probes = doc["probes"][i]
        assert len(probes) == 2
        assert all(t["sha"] == POLICY0 and t["api"] == [doc["version"], 0, 0] for t in probes)
    assert load(HOME / "meanflow_sleep.json") == doc["sleep"][ii]
    assert ownership(cfg["guards"][ii], cfg["lanes"][ii], START)
    return doc


def admit(cfg, ii):
    """Verify the original TP4 scheduler PIDs and device UUIDs before actor launch."""
    doc = gate(cfg, ii)
    q = cfg["guards"][ii]
    assert sleeping(q, cfg["lanes"][ii]) == doc["sleep"][ii]["holders"] and min(pulse(q)) >= 20
    return True
