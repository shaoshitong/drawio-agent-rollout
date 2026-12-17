"""A14 samples each update from the immediately preceding policy."""

import hashlib, torch

from meanflow_runtime import run_name

B12_RUN = run_name("parent")
A14_RUN = run_name()
SHAPE = dict(
    num_prompts=256, group_size=5, response_count=1280, accumulation_steps=160, seed_mode="base6_first5"
)
SAMPLING = dict(temperature=1.0, top_p=0.95, kl_coef=0.0, start_cursor=960)


def cursor_after(step):
    assert type(step) is int and 20 <= step <= 1000
    return 960 + 256 * (step - 20)


def action_seed(q, j):
    # q is the zero-based prompt offset from the beginning of the training stream.
    assert type(q) is int and type(j) is int and 960 <= q < cursor_after(1000) and 0 <= j < 5
    return 4352 + 100 * (q // 6) + 16 * (q % 6) + 2 * j


def header(receipt):
    return {k: v for k, v in receipt.items() if k != "payload"}


def body(receipt):
    b = receipt["payload"]
    assert b.dtype == torch.uint8 and b.device.type == "cpu" and b.ndim == 1 and b.is_contiguous()
    view = memoryview(b.numpy())
    assert len(view) == receipt["size"] and hashlib.sha256(view).hexdigest() == receipt["sha"]
    return view


def _validate_b12_pending(value, step, cursor, run, sig):
    assert cursor == step * 48 and 0 < step <= 1000
    if step == 1000:
        assert value is None
        return
    assert value["signature"] == sig and value["run"] == run and value["step"] == step + 1
    assert value["behavior"] == step - 1 and value["cursor"] == cursor == 48 * step
    assert sorted(value["order"]) == list(range(48)) and value["actions"] >= value["tokens"] > 0
    body(value)


def validate_parent_pending(value, step, cursor, run, sig):
    assert run == B12_RUN and step == 20 and cursor == 960
    return _validate_b12_pending(value, step, cursor, run, sig)


def validate_pending(value, step, cursor, run, sig):
    if run != A14_RUN or not 20 < step <= 1000 or cursor != cursor_after(step) or value is not None:
        raise ValueError("A14 cannot restore a pending sample batch")


def pending(batch, step, cursor, run, sig):
    validate_pending(batch, step, cursor, run, sig)
    return None


def source_batch(core, processor, rows, info, receipt):
    raise ValueError("A14 never consumes checkpoint actions")
