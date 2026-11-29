"""Download the frozen assignment, run 12 Codex lanes, or pack the verified results."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
import os
import re
from pathlib import Path
from shutil import copyfile, copyfileobj
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, hf_hub_download

from meanflow_batch import load_rows
from meanflow_two_stage import CODEX_CHATGPT, codex_chatgpt_available, write_json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPO = "sst12345/png-to-editable-drawio-20261120"
INPUTS = "hkust-arxiv-originals/paper-figures-full-scan-v1"
INPUT_REVISION = "f4ab7c56c98ad5d354ed2e8950e3204cea0156d2"
INPUT_PIN = {"repository": REPO, "revision": INPUT_REVISION, "prefix": INPUTS}
FIRST_SHARD = 678
LAST_SHARD = 912
SHARD_ROWS = 128
LAST_SHARD_ROWS = 48
TARGET = 30_000
LANES = 12


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def encode(record):
    return json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"


def verify_input_pin(work):
    pin = work / "input-revision.json"
    if not pin.is_file() or json.loads(pin.read_text()) != INPUT_PIN:
        raise ValueError("Run download in a work directory assigned to the pinned HKUST inputs")


def prepare_shard(archive, folder, take):
    with tarfile.open(archive) as stream, TemporaryDirectory(dir=folder.parent) as temporary:
        manifest = stream.getmember(f"{folder.name}/manifest.jsonl")
        if not manifest.isfile():
            raise ValueError(f"Invalid input manifest in {archive.name}")
        with stream.extractfile(manifest) as data:
            rows = [json.loads(line) for line in data if line.strip()]
        if len(rows) != SHARD_ROWS:
            raise ValueError(f"Wrong manifest count in {archive.name}")
        extracted = Path(temporary) / folder.name
        pending = []
        selected = []
        for row in rows[:take]:
            case = row["case_id"]
            checksum = row["sha256"]
            relative_path = f"images/{case}.png"
            if (not re.fullmatch(r"[0-9a-f]{64}", checksum)
                    or case != f"hkust-{checksum[:24]}" or row["file"] != relative_path):
                raise ValueError(f"Invalid case path or digest in {archive.name}")
            member_path = f"{folder.name}/{relative_path}"
            target = folder / relative_path
            if not target.is_file() or digest(target) != checksum:
                member = stream.getmember(member_path)
                if not member.isfile():
                    raise ValueError(f"Invalid PNG member: {member_path}")
                path = extracted / relative_path
                path.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as data, path.open("wb") as output:
                    copyfileobj(data, output)
                if digest(path) != checksum:
                    raise ValueError(f"PNG digest mismatch: {member_path}")
                pending.append((path, target))
            selected.append({**row, "source": "hkust-arxiv-full-scan-v1", "image": str(target),
                             "file": member_path, "input_shard": archive.name})
        if folder.is_dir():
            for path, target in pending:
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
        else:
            extracted.rename(folder)
    print(f"Ready {archive.name} ({len(selected)} PNGs)", flush=True)
    return selected


def download(work):
    pin = work / "input-revision.json"
    if pin.is_file():
        verify_input_pin(work)
    else:
        write_json(pin, INPUT_PIN)

    selection = {}
    for shard in range(FIRST_SHARD, LAST_SHARD + 1):
        path = f"{INPUTS}/shard-{shard:05d}.tar"
        selection[path] = LAST_SHARD_ROWS if shard == LAST_SHARD else SHARD_ROWS
    paths = list(selection)
    api = HfApi(token=False)
    metadata = {}
    for offset in range(0, len(paths), 80):
        batch = paths[offset:offset + 80]
        entries = api.get_paths_info(REPO, batch, repo_type="dataset", revision=INPUT_REVISION)
        metadata.update((entry.path, entry) for entry in entries)
    if set(metadata) != set(paths) or any(entry.lfs is None for entry in metadata.values()):
        raise ValueError("Pinned snapshot lacks the expected TAR archives or SHA-256 metadata")

    shards = work / "shards"
    shards.mkdir(exist_ok=True)

    def unpack(path):
        archive = Path(hf_hub_download(REPO, path, repo_type="dataset", revision=INPUT_REVISION,
                                        local_dir=work / "download", token=False))
        entry = metadata[path]
        if archive.stat().st_size != entry.size or digest(archive) != entry.lfs.sha256:
            raise ValueError(f"Input archive differs from the pinned snapshot: {path}")
        return prepare_shard(archive, shards / archive.stem, selection[path])

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for shard in pool.map(unpack, paths) for row in shard]
    if (len(rows) != TARGET or len({row["sha256"] for row in rows}) != TARGET
            or len({row["case_id"] for row in rows}) != TARGET):
        raise ValueError("The frozen assignment is incomplete or has duplicate inputs")
    manifest = work / "inputs.jsonl"
    with TemporaryDirectory(dir=work) as directory:
        temporary = Path(directory) / manifest.name
        temporary.write_text("".join(map(encode, rows)), encoding="utf-8")
        temporary.replace(manifest)


def run(work):
    verify_input_pin(work)
    if not codex_chatgpt_available(os.environ):
        raise RuntimeError("Sign in to the Codex CLI with ChatGPT before running the batch")
    command = [sys.executable, str(HERE / "meanflow_batch.py"), str(work / "inputs.jsonl"),
               "--compiler", str(ROOT), "--out", str(work / "generated"), "--ir-only",
               "--target-complete", str(TARGET), "--codex-chatgpt-jobs", str(LANES)]
    return subprocess.run(command).returncode


def pack(work):
    verify_input_pin(work)
    accepted = work / "generated" / "accepted.jsonl"
    records = load_rows(accepted)
    if len(records) != TARGET or len({row["sha256"] for row in records}) != TARGET:
        raise ValueError("Packing requires exactly 30,000 unique accepted PNGs")
    for row in records:
        report = json.loads(Path(row["report"]).read_text())
        req = report["ir_request"]
        if (req["provider"] != CODEX_CHATGPT or req["model"] != "gpt-6.2-sol"
                or req["reasoning_effort"] != "medium" or req["completed_turns"] != 1
                or report.get("image_sha256") != row["sha256"] or "xml_request" in report
                or req.get("reasoning_required") or req.get("tool_calls") != 0
                or not all(report["compiler_checks"].values())):
            raise ValueError(f"Unexpected request provenance for {row['case_id']}")
    dataset = work / "dataset"
    subprocess.run([sys.executable, str(HERE / "pack_sft.py"), "--ir-only", "--expected", str(TARGET),
                    "--out", str(dataset), str(accepted)], check=True)
    result = work / "result"
    result.mkdir(exist_ok=True)
    for name in ("dataset.json", "episodes.jsonl", "sft.jsonl"):
        copyfile(dataset / name, result / name)
    index = result / "input-index.jsonl"
    with index.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(encode({k: row[k] for k in ("case_id", "sha256", "input_shard", "file")}))
    shards = []
    for offset in range(0, len(records), 512):
        group = records[offset:offset + 512]
        path = result / f"ir-{offset // 512:03d}.tar"
        temporary = path.with_suffix(".tmp")
        with tarfile.open(temporary, "w") as archive:
            for row in group:
                case = row["case_id"]
                folder = Path("episodes") / case
                for name in ("ir.json", "ir.jsonl"):
                    archive.add(dataset / folder / name, arcname=str(folder / name))
                archive.add(row["report"], arcname=str(folder / "report.json"))
        temporary.replace(path)
        shards.append({"file": path.name, "rows": len(group), "sha256": digest(path), "bytes": path.stat().st_size})
    write_json(result / "catalog.json", {"accepted": TARGET, "input_revision": INPUT_REVISION, "input_repo": REPO,
                                         "input_prefix": INPUTS, "ir_shards": shards,
                                         "input_index": index.name, "sft": "sft.jsonl", "episodes": "episodes.jsonl"})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "run", "pack"))
    parser.add_argument("--work", type=Path, required=True, help="Persistent local workspace for inputs and outputs")
    args = parser.parse_args()
    work = args.work.expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    sys.exit({"download": download, "run": run, "pack": pack}[args.command](work) or 0)
