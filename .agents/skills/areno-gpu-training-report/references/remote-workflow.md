# Stage data and launch training

## Materialize and verify the dataset

- Use the local machine to download the requested split or open the user-provided data. Keep local files in their original supported format when possible. Stage any media referenced by path and make those references portable.
- Run `.agents/skills/areno-run-training/scripts/inspect_dataset.py` on the local copy with the intended algorithm and loader. For formats beyond the inspector's local JSON, JSONL, and `save_to_disk` paths, load a sample using the same local dataset loading path as `areno train` and check the algorithm contract. Confirm that model input, targets, and reward fields survive staging. Keep the evidence to schema, counts and file digests when raw examples contain private data.
- Upload the materialized files using the supplied access method. For SSH use `rsync` or `scp` through the same alias, identity and jump host. For an authenticated terminal without a working transfer path, look for the provider's file upload or an existing approved transfer channel. Verify byte integrity at the destination using SHA-256 of the uploaded files or archive and check that the staged dataset opens there. Pass that local GPU-host path as `--dataset-path`.

For a ModelScope split, materialize the download locally with the same dataset dependencies as AReno. Supply an empty string when subset or revision is unspecified.

```bash
python - "$dataset_id" "$subset" "$split" "$revision" "$staged_dataset" <<'PY'
import sys

from modelscope.msdatasets import MsDataset

dataset_id, subset, split, revision, destination = sys.argv[1:]
options = {"split": split}
if subset:
    options["subset_name"] = subset
if revision:
    options["version"] = revision
dataset = MsDataset.load(dataset_id, **options)
if callable(convert := getattr(dataset, "to_hf_dataset", None)):
    dataset = convert()
dataset.save_to_disk(destination)
print(f"Staged {len(dataset)} rows in {destination}")
PY
```

## Remote execution

Record the Git revision, Python and AReno environment, and GPU topology with `areno env --json`, `areno check`, and the applicable hardware query such as `nvidia-smi`. Use the chosen remote checkout and runtime. Follow repository deployment guidance if the case requires new Python hooks. Use `--model-hub modelscope` for a model ID. Upload a user-supplied local checkpoint through the same transfer. If the GPU host cannot reach ModelScope, download the requested checkpoint locally and upload it as well.

Use a persistent session or the provider's supervised job launcher. Use a unique absolute `--metrics-log-dir` per attempt, a dedicated log file, and an exit-code record. Keep the executable command as an argument list in the report metadata. Record the remote run directory, PID or provider job ID, and start time so reconnecting can resume monitoring the same training process.

Start the Dashboard with `areno dashboard --start --host 127.0.0.1 --port <remote-port>` in the same environment. If it is already running, verify the reported port and reuse it when it sees the job. Use SSH local forwarding or the provider's port preview for local browser access. Open the forwarded Dashboard with its `job` query parameter set to the verified job ID. Match the job by the unique metrics directory and PID before inspecting charts. For TensorBoardX event filenames without a PID, the Dashboard accepts event files inside a `pid-<pid>/` directory. If needed, add a link there to the event file in the same single-job metrics directory to make the series visible without moving the live writer's file.

Use the actual completed optimizer steps and exit status to report the result. Record the first causal error on failure. Before file transfer back, select the final logs, dataset manifest, environment checks, run config, and metric evidence for this attempt. Leave credentials and unrelated jobs out of the collected evidence.
