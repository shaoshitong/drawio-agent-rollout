# Resident inference adapter

Keep the inference process alive across rollout and training. Each tensor-parallel
group checks its memory plan before releasing live KV buffers, synchronizes
restoration, and agrees on weight-load and checksum outcomes. Sampling keeps
the original token order and log probabilities, including rows wider than the
compact 256-entry CPU transfer.

## Requirements

Use the engine Python environment. The adapter needs readable Python sources
for SGLang's `SamplingMaskOutput.map_device_tensors`,
`SchedulerBatchResultProcessor.materialize_sampling_mask_output` and
`SchedulerWeightUpdaterManager`. The latter must support TP agreement, memory
release and resume, distributed updates and weight checks. The engine must
also support sampling masks and CPU backup of weights. A package version
alone does not establish compatibility. Supply a trusted installation and
an engine-compatible model separately.

## Local checks

Run these commands from this directory. The first prints a configuration
fragment for your installation. Review its three SHA-256 digests against
your trusted build before adding the `resident` section to your local JSON.
Keep the local configuration out of version control.

```sh
python -B meanflow_boot.py inspect
test -n "$MEANFLOW_CONFIG"
python -B meanflow_boot.py check
```

`resident.source_sha256` maps `logits_processor`, `batch_result_processor` and
`weight_updater` to lowercase SHA-256 strings. Both commands parse and compile
the three source modules in memory. The check validates their digests and
exercises the loader in a spawned worker without importing the engine.
GPU behavior, model compatibility, and weight transfers still require a live
test with your deployment.

## Explicit launch

Use `python -B meanflow_boot.py serve --` followed by your usual
`sglang.launch_server` arguments. Supply the model, local access controls and
device allocation through your deployment. The training setup used TP size 4,
`--mem-fraction-static 0.72`, `--enable-memory-saver` and
`--enable-weights-cpu-backup`. Keep the context and sampling-mask limits
consistent with the model and training configuration.

Set `train.auth_file` in the same local JSON to the administrator key file.
A relative path starts at the JSON file's directory. Keep the file outside
the checkout and the adapter directory. It must be a regular file owned by
the effective user, mode `0600`, with a single link and no symlinks in the path.
The contents must be exactly 48 lowercase hexadecimal characters without a
trailing newline. Only `serve` reads the key.

Never put a key on the command line. The launcher rejects API-key flags and
passes the admin key to the engine through Python's in-memory argument list.
The engine and its workers can still access this secret. Protect diagnostic
logs and process memory. Python stream filtering does not cover native
logging, separate worker logs or external process managers.

The launcher installs an in-memory loader for exactly three modules. Python
multiprocessing spawn workers re-enter this script before loading their
targets. Forked workers inherit the loader. An independent interpreter must
use this entry point or call `install()` explicitly before importing the engine.
The adapter never writes into the Python installation.

A failed distributed load can leave partially updated weights. Keep inference
paused until the complete policy has been reloaded and its checksum verified.
