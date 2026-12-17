"""Opt-in edits for an externally installed engine. Never writes engine files."""
import ast
from textwrap import dedent

MODULES = {
    "logits_processor": "sglang.srt.layers.logits_processor",
    "batch_result_processor": "sglang.srt.managers.scheduler_components.batch_result_processor",
    "weight_updater": "sglang.srt.managers.scheduler_components.weight_updater",
}


class IncompatibleEngine(RuntimeError):
    """An installed module does not implement the required engine interface."""


def _require(condition, reason):
    if not condition:
        raise IncompatibleEngine(reason)


def _one(items, label):
    values = list(items)
    _require(len(values) == 1, f"expected one {label}, found {len(values)}")
    return values[0]


def _member(body, name, kind=ast.FunctionDef):
    return _one((x for x in body if isinstance(x, kind) and x.name == name), name)


def _code(text):
    return ast.parse(dedent(text)).body


def _index(body, line):
    pattern = ast.dump(_code(line)[0])
    return _one((i for i, node in enumerate(body) if ast.dump(node) == pattern), line)


def _branch(body, condition):
    pattern = ast.dump(ast.parse(condition, mode="eval").body)
    return _one((n for n in body if isinstance(n, ast.If) and ast.dump(n.test) == pattern),
                condition)


def _block(fn, line):
    """Select an assignment inside its enclosing native loop, preserving sibling branches."""
    pattern = ast.dump(_code(line)[0])
    return _one(((seq, i) for node in ast.walk(fn) for _, seq in ast.iter_fields(node)
                 if isinstance(seq, list) for i, item in enumerate(seq)
                 if isinstance(item, ast.Assign) and ast.dump(item) == pattern), line)


def _compact(tree):
    cls = _member(tree.body, "SamplingMaskOutput", ast.ClassDef)
    fn = _member(cls.body, "map_device_tensors")
    seq, i = _block(fn, "self.token_ids = fn(self.token_ids)")
    names = {n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute)}
    names.update(n.id for n in ast.walk(cls) if isinstance(n, ast.Name))
    _require({"num_accept_tokens", "support_logprobs"} <= names, "missing sampling fields")
    # The device buffers remain live until the scheduler consumes the CPU lengths.
    seq[i:i] = _code("""
        if (self.num_accept_tokens is None and self.token_ids.ndim == 2
                and self.token_ids.is_cuda and self.token_ids.shape[1] > 256):
            self._meanflow_full_ids = self.token_ids
            self._meanflow_full_lp = self.support_logprobs
            self.token_ids = self.token_ids[:, :256].contiguous()
            if self.support_logprobs is not None:
                self.support_logprobs = self.support_logprobs[:, :256].contiguous()
    """)


def _materialize(tree):
    cls = _member(tree.body, "SchedulerBatchResultProcessor", ast.ClassDef)
    fn = _member(cls.body, "materialize_sampling_mask_output")
    seq, i = _block(fn, "masks[batch_index] = token_ids[row, :length]")
    support = _branch(seq[i+1:i+2], "returns_support_logprobs")
    _require(_index(support.body, "logprobs[batch_index] = support_logprobs[support_row, :length]") == 0,
             "unsupported logprob row order")
    # Keep the native selected-logprob branch and the full support on exceptional rows.
    ids = _code("""
        if length > token_ids.shape[1]:
            wide = sampling_output._meanflow_full_ids
            if length > wide.shape[1]:
                raise RuntimeError("Incomplete native distribution")
            masks[batch_index] = wide[row, :length].cpu().numpy()
    """)[0]
    scores = _code("""
        if length > support_logprobs.shape[1]:
            logprobs[batch_index] = sampling_output._meanflow_full_lp[support_row, :length].cpu().numpy()
    """)[0]
    ids.orelse = [seq[i]]
    scores.orelse = [support.body[0]]
    seq[i] = ids
    support.body[0] = scores


# MeanFlow additions. The native runner-selection and checksum bodies are read
# from the caller's installed engine at validation time.
_METHODS = """\
def _meanflow_memory_plan(self, tags, operation):
    # No rank may enter a conditional KV/weight collective on its own.
    kinds = (GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS, GPU_MEMORY_TYPE_CUDA_GRAPH)
    plan = sum(1 << i for i, tag in enumerate(kinds) if tag in tags)
    plan |= sum(8 << i for i, tag in enumerate(kinds) if tag in self.offload_tags)
    plan |= 64 * int(self._meanflow_kv_dirty)
    plan |= 128 * int(operation == "resume_memory_occupation")
    error = None
    try:
        if self._session is not None:
            raise RuntimeError("weight update session is open")
        if GPU_MEMORY_TYPE_WEIGHTS in tags:
            # Check before pausing KV or restoring graphs, including partial requests.
            self._assert_weight_cache_inactive(operation)
        if operation == "release_memory_occupation" and GPU_MEMORY_TYPE_KV_CACHE in tags:
            if self._meanflow_kv_dirty:
                raise RuntimeError("finish the pending KV resume first")
            scheduler = self.scheduler
            if scheduler is not None:
                assert_empty(scheduler.request_lists(), PD_KINDS - {ListKind.PD_HELD})
                scheduler.wait_for_launched_forward()
    except Exception:
        error = traceback.format_exc()
    ok, message, plans = self._agree_across_tp_ranks(error=error, count=plan)
    if not ok:
        raise RuntimeError("memory transition rejected: " + message)
    if len(set(plans)) != 1:
        raise RuntimeError("inconsistent TP memory tags")

def _meanflow_flush_live_kv(self):
    # flush_cache clears GPU indices. Their allocations must be mapped
    # throughout both the call and completion of the asynchronous work.
    error = None
    raised = False
    try:
        if not self.flush_cache():
            error = "Cache flush refused while requests were running or queued."
        torch.get_device_module().synchronize()
    except Exception:
        raised = True
        error = traceback.format_exc()
    ok, message, failures = self._agree_across_tp_ranks(error=error, count=int(raised))
    if any(failures):
        raise RuntimeError("KV flush or synchronization failed: " + message)
    if ok:
        torch.distributed.barrier(group=self.tp_cpu_group)
    return ok, message

"""

_DISTRIBUTED = """\
if get_parallel().tp_size > 1:
    # Only TP0 replies. A local refusal cannot authorize a peer to
    # publish the new version. Keep the single-rank path unchanged.
    with self._observe_weight_load("distributed"):
        rank = get_parallel().tp_rank

        def agree(error, flags=0):
            ok, why, plans = self._agree_across_tp_ranks(
                error=None if error is None else f"TP rank {rank}: {error}"[:768],
                count=flags,
            )
            if not ok or len(set(plans)) != 1:
                return UpdateWeightsFromDistributedReqOutput(
                    success=False,
                    message=why if not ok else "Inconsistent TP weight update state",
                )
            return None

        error = None
        flags = 0
        try:
            if self._session is None:
                raise RuntimeError(
                    "update_weights_from_distributed must run between "
                    "begin_weight_update() and end_weight_update()"
                )
            flags = int(self._session.loaded_weights) + 2 * int(bool(recv_req.flush_cache))
            self.scheduler.wait_for_launched_forward()
            target = self.tp_worker.model_runner.weight_updater
        except Exception as exc:
            error = f"Weight update not ready: {exc}"
        refusal = agree(error, flags)
        if refusal is not None:
            return refusal

        try:
            weights = target.receive_weights_from_distributed(
                names=recv_req.names,
                dtypes=recv_req.dtypes,
                shapes=recv_req.shapes,
                group_name=recv_req.group_name,
                load_format=recv_req.load_format,
            )
            success, message = self._load_into_selected_runners(
                weights, recv_req.selector
            )
            if not success:
                error = f"Weight load refused: {message}"
            else:
                session = msgspec.structs.replace(self._session, loaded_weights=True)
        except Exception as exc:
            error = f"Weight receive or load failed: {exc}"
        refusal = agree(error)
        if refusal is not None:
            return refusal

        self._session = session
        if recv_req.flush_cache:
            try:
                success, message = self.flush_cache_after_weight_update(
                    recv_req, success, message
                )
                if not success:
                    error = f"Weight cache flush refused: {message}"
            except Exception as exc:
                error = f"Weight cache flush failed: {exc}"
            refusal = agree(error)
            if refusal is not None:
                return refusal

        try:
            self.record_weight_version_after_update(recv_req.weight_version)
        except Exception as exc:
            error = f"Weight version update failed: {exc}"
        refusal = agree(error)
        if refusal is not None:
            return refusal
        return UpdateWeightsFromDistributedReqOutput(success=True, message=message)

"""

_CHECK = """\
except Exception as exc:
    if tp_size == 1:
        raise
    error = f"TP rank {get_parallel().tp_rank}: weight check failed: {exc}"[:768]

# In particular, never let only successful peers gather a checksum.
# All-None is valid for actions that only check local weights.
if tp_size > 1:
    ok, why, presence = self._agree_across_tp_ranks(
        error=error, count=int(payload is not None)
    )
    if not ok or len(set(presence)) != 1:
        return CheckWeightsReqOutput(
            success=False,
            message=why if not ok else "Inconsistent TP checksum payload presence",
        )
"""



def _release(body):
    split = _index(body, "tags = set(tags) - self.offload_tags")
    kv = _branch(body, "GPU_MEMORY_TYPE_KV_CACHE in tags")
    weight = _branch(body, "GPU_MEMORY_TYPE_WEIGHTS in tags")
    _require(body[split+1:split+3] == [kv, weight], "unexpected release order")
    body[split+1:split+1] = _code('self._meanflow_memory_plan(tags, "release_memory_occupation")')
    sched = _branch(kv.body, "scheduler is not None")
    _require(_index(sched.body, "assert_empty(scheduler.request_lists(), PD_KINDS - {ListKind.PD_HELD})") == 0,
             "unknown scheduler admission gate")
    _require(_index(kv.body, "self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)") == 1
             and _index(kv.body, "self.flush_cache()") == 2
             and _index(kv.body, "self.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)") == 3
             and len(kv.body) == 4, "unexpected KV release order")
    del sched.body[0]  # Moved to the collective preflight, before flushing live KV.
    sched.body.extend(_code("""
        if scheduler.disaggregation_mode in (DisaggregationMode.DECODE, DisaggregationMode.PREFILL):
            torch.get_device_module().synchronize()
            torch.distributed.barrier(group=self.tp_cpu_group)
    """))
    del kv.body[2]
    kv.body[:0] = _code("""
        ok, message = self._meanflow_flush_live_kv()
        if not ok:
            return ReleaseMemoryOccupationReqOutput(success=False, message=message)
    """)
    kv.body.extend(_code("self._meanflow_kv_dirty = True"))
    _require(_index(weight.body, 'self._assert_weight_cache_inactive("release_memory_occupation")') == 0,
             "unexpected weight release guard")
    del weight.body[0]
    i = _index(weight.body, "torch.distributed.barrier(self.tp_cpu_group)")
    _require(_index(weight.body, "self.memory_saver_adapter.pause(GPU_MEMORY_TYPE_WEIGHTS)") == i+1,
             "unexpected weight barrier")
    weight.body[i:i] = _code("torch.get_device_module().synchronize()")


def _resume(body):
    split = _index(body, "tags = self.offload_tags.intersection(tags)")
    graph = _branch(body, "GPU_MEMORY_TYPE_CUDA_GRAPH in tags")
    weight = _branch(body, "GPU_MEMORY_TYPE_WEIGHTS in tags")
    kv = _branch(body, "GPU_MEMORY_TYPE_KV_CACHE in tags")
    _require(body[split+1:-1] == [graph, weight, kv] and
             _index(body, "return ResumeMemoryOccupationReqOutput()") == len(body)-1,
             "unexpected resume order")
    body[split+1:split+1] = _code('self._meanflow_memory_plan(tags, "resume_memory_occupation")')
    _require(_index(weight.body, 'self._assert_weight_cache_inactive("resume_memory_occupation")') == 0
             and _index(weight.body, "self.memory_saver_adapter.resume(GPU_MEMORY_TYPE_WEIGHTS)") == 1,
             "unexpected weight resume guard")
    del weight.body[0]
    _require(_index(kv.body, "self.offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)") == len(kv.body)-1,
             "unexpected KV restore order")
    kv.body.extend(_code("self._meanflow_kv_dirty = True"))
    body[-1:-1] = _code("""
        if tags:
            torch.get_device_module().synchronize()
            torch.distributed.barrier(group=self.tp_cpu_group)
        if self._meanflow_kv_dirty and not self.offload_tags:
            ok, message = self._meanflow_flush_live_kv()
            if not ok:
                raise RuntimeError("KV resume incomplete: " + message)
            self._meanflow_kv_dirty = False
    """)


def _weight_checks(fn):
    block = _one((n for n in fn.body if isinstance(n, ast.Try)), "checksum try block").body
    size = _index(block, "tp_size = torch.distributed.get_world_size(group=self.tp_cpu_group)")
    _require(_index(block, "role_payloads = []") == 0 and size > 1, "unexpected checksum body")
    _branch(block[size+1:size+2], "tp_size > 1 and payload is not None")
    # Wrap the original body. Do not duplicate the engine's role or digest logic.
    safe = _code("error = payload = None\ntry:\n    pass\n" + _CHECK)
    safe[1].body = block[:size]
    block[:size+1] = [block[size], *safe]


def _updater(tree):
    cls = _member(tree.body, "SchedulerWeightUpdaterManager", ast.ClassDef)
    for name in ("_agree_across_tp_ranks", "_observe_weight_load", "_load_into_selected_runners",
                 "flush_cache_after_weight_update", "record_weight_version_after_update",
                 "_assert_weight_cache_inactive", "begin_weight_update", "end_weight_update"):
        _member(cls.body, name)
    field = _index(cls.body, "tp_cpu_group: Any = field(init=False)")
    cls.body[field+1:field+1] = _code(
        "_meanflow_kv_dirty: bool = field(default=False, init=False, repr=False, compare=False)")
    release = _member(cls.body, "release_memory_occupation")
    cls.body[cls.body.index(release):cls.body.index(release)] = _code(_METHODS)
    _release(release.body)
    _resume(_member(cls.body, "resume_memory_occupation").body)
    update = _member(cls.body, "update_weights_from_distributed")
    _require(ast.get_docstring(update) is not None, "missing distributed update boundary")
    _branch(update.body[1:2], "self._session is None")
    update.body[1:1] = _code(_DISTRIBUTED)
    _weight_checks(_member(cls.body, "check_weights"))


def adapt(key, source, origin):
    """Validate the installed interface and return code for these three modules only."""
    _require(key in MODULES, "unknown engine module")
    _require(b"_meanflow_" not in source, f"already adapted source for {key}")
    tree = ast.parse(source, filename=origin)
    {"weight_updater": _updater, "logits_processor": _compact,
     "batch_result_processor": _materialize}[key](tree)
    tree.body.extend(_code("MEANFLOW_TRANSFER = 23"))
    if key == "weight_updater":
        tree.body.extend(_code("MEANFLOW_MEMORY_PATCH = 51"))
    return compile(ast.fix_missing_locations(tree), origin, "exec", dont_inherit=True)
