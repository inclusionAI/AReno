"""Adversarial SFT evidence for the saved-activation audit. No model or GPU needed."""

import gzip
import json
import sys

import pytest

from examples.activation_compression.audit_sft import audit, main


def write_run(root, seed, adaptive, *, quality=True, edit=None):
    path = root / f"{'candidate' if adaptive else 'reference'}-{seed}"
    path.mkdir(exist_ok=True)
    args = dict(
        seed=seed,
        compression="adaptive" if adaptive else "none",
        error_budget=0.01,
        steps=12,
        split_seed=5,
        val_rows=8 if quality else 0,
        batch_size=4,
        mini_bs=2,
        max_prompt_tokens=64,
        max_new_tokens=32,
        no_activation_checkpointing=False,
        check_interval=10,
    )
    meta = dict(
        areno_commit="a" * 40,
        areno_tree="b" * 40,
        areno_dirty=False,
        model_files_sha256={"weights": "c" * 64},
        dataset_sha256="d" * 64,
        dtype="bfloat16",
        gpu="test",
        torch="2.8",
        cuda="12.8",
        python="3.12",
        transformers="5",
        args=args,
    )
    rows = []
    for step in range(1, 13):
        row = dict(
            kind="train",
            step=step,
            step_train_time_s=100 if step <= 2 else 2,
            train_peak_allocated_bytes=999 if step <= 2 else 100,
            train_peak_reserved_bytes=300,
            optimizer_peak_allocated_bytes=200,
            optimizer_peak_reserved_bytes=250,
            sft_target_tokens=seed * 10,
        )
        if adaptive:
            row.update(
                actc_saved_bytes=100,
                actc_stored_bytes=75,
                actc_packed_bytes=40,
                actc_scale_bytes=10,
                actc_outlier_bytes=5,
                actc_kept_bytes=20,
                actc_workspace_bytes=80,
                actc_plan_misses=0,
            )
            if step in (1, 11):
                row.update(actc_calibration_error=0.009, actc_held_out_error=0.01, actc_uncompressed_fallback=0)
            if step == 11:
                row["actc_check_error"] = 0.02
        rows.append(row)
    if quality:
        rows.append(dict(kind="eval", step=12, val_tokens=80, val_loss=1.02 if adaptive else 1.0))
        rows.append(dict(kind="save", step=12, path=f"{path.name}/step_000012"))
    if edit:
        edit(meta, rows)
    data = "".join(json.dumps(row) + "\n" for row in rows)
    if adaptive:
        (path / "run.json").write_text(json.dumps(meta))
        (path / "metrics.jsonl").write_text(data)
    else:
        manifest = root / "runs.json"
        runs = json.loads(manifest.read_text()) if manifest.exists() else {}
        runs[path.name] = meta
        manifest.write_text(json.dumps(runs))
        with gzip.open(path / "metrics.jsonl.gz", "wt") as stream:
            stream.write(data)
    return path


@pytest.fixture
def runs(tmp_path):
    return ([write_run(tmp_path, s, False) for s in (3, 1, 2)], [write_run(tmp_path, s, True) for s in (1, 2, 3)])


def test_pairs_by_recorded_seed_and_separates_rechecks_from_replacement_plans(runs):
    report = audit(*runs, [])
    assert report["passed"]
    assert report["relative_loss_change"] == pytest.approx(0.02)
    assert report["measured_steps"] == 10
    item = report["seeds"][2]
    assert item["final_probe"] is None
    result = item["adaptive"]
    assert result["target_tokens_s"] == 10
    assert (result["peak_allocated_bytes"], result["peak_reserved_bytes"]) == (200, 300)
    assert result["max_workspace_bytes"] == 80
    assert result["mean_bytes"]["stored"] == 75
    assert result["plans"][1]["old_plan_error"] == 0.02
    assert result["plans"][1]["held_out"] == 0.01


def test_rejects_unpaired_or_repeated_seeds(runs):
    base, adaptive = runs
    with pytest.raises(ValueError, match="seed sets"):
        audit(base, adaptive[:-1], [])
    with pytest.raises(ValueError, match="duplicate seed"):
        audit(base, adaptive + adaptive[:1], [])
    with pytest.raises(ValueError, match="3 seeds"):
        audit(base[1:], adaptive[:2], [])


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (lambda m, r: m.update(areno_commit="f" * 40), "areno_commit"),
        (lambda m, r: m.update(dataset_sha256=None), "dataset_sha256"),
        (lambda m, r: m.update(model_files_sha256={"weights": ""}), "model_files_sha256"),
        (lambda m, r: m["args"].update(error_budget=0.05), "compression settings"),
        (lambda m, r: m["args"].update(no_activation_checkpointing=True), "no_activation_checkpointing"),
        (lambda m, r: r[7].update(step=7), "consecutive"),
        (lambda m, r: r[1].update(sft_target_tokens=1), "token counts"),
        (lambda m, r: r[3].update(actc_stored_bytes=74), "components"),
        (lambda m, r: r[0].update(actc_held_out_error=float("nan")), "held_out_error"),
        (lambda m, r: r[10].pop("actc_calibration_error"), "calibration_error"),
        (lambda m, r: r[10].pop("actc_check_error"), "check_error"),
        (lambda m, r: r[10].update(actc_uncompressed_fallback=1), "fallback"),
        (lambda m, r: r[12].update(val_tokens=81), "validation token counts"),
        (lambda m, r: r.pop(12), "final evaluation"),
    ],
)
def test_invalid_evidence(tmp_path, runs, edit, reason):
    write_run(tmp_path, 2, True, edit=edit)
    with pytest.raises(ValueError, match=reason):
        audit(*runs, [])


@pytest.mark.parametrize(
    "edit",
    [
        lambda m, r: r[0].update(actc_held_out_error=0.01001),
        lambda m, r: r[10].update(actc_calibration_error=0.011),
        lambda m, r: r[3].update(actc_plan_misses=1),
        lambda m, r: r[12].update(val_loss=1.03),
    ],
)
def test_failed_thresholds(tmp_path, runs, edit):
    write_run(tmp_path, 2, True, edit=edit)
    assert not audit(*runs, [])["passed"]


def test_full_fallback_is_safe_but_cannot_claim_savings(tmp_path):
    def fallback(meta, rows):
        for row in rows:
            row.update(
                actc_packed_bytes=0,
                actc_scale_bytes=0,
                actc_outlier_bytes=0,
                actc_workspace_bytes=0,
                actc_kept_bytes=100,
                actc_stored_bytes=100,
            )
            if "actc_calibration_error" in row:
                row.update(actc_uncompressed_fallback=1)
                row.pop("actc_held_out_error")

    base = write_run(tmp_path, 1, False, quality=False)
    candidate = write_run(tmp_path, 1, True, quality=False, edit=fallback)
    result = audit([base], [candidate], [])
    assert not result["passed"]
    assert result["seeds"][1]["failures"] == ["no saved-activation byte reduction"]


def test_benchmark_enforces_warmup_and_one_percent_cap(tmp_path):
    def relaxed(meta, rows):
        meta["args"]["error_budget"] = 0.05
        rows[0]["actc_held_out_error"] = 0.011

    base = write_run(tmp_path, 1, False, quality=False)
    candidate = write_run(tmp_path, 1, True, quality=False, edit=relaxed)
    result = audit([base], [candidate], [])
    assert not result["passed"]
    assert "mean_val_loss" not in result
    assert "step 1" in result["seeds"][1]["failures"][0]
    write_run(tmp_path, 1, False, quality=False, edit=lambda m, r: m["args"].update(steps=11))
    with pytest.raises(ValueError, match="10 measured steps"):
        audit([base], [candidate], [])


def test_final_probe_uses_each_batch_and_matches_the_saved_checkpoint(tmp_path, runs, monkeypatch, capsys):
    probe = tmp_path / "probe.json"
    data = dict(
        ckpt="candidate-2/step_000012",
        plan="saved",
        error_budget=0.01,
        within_budget=2,
        batches=[dict(batch=i, relative_error=e, plan_misses=0) for i, e in enumerate((0.001, 0.011))],
    )
    probe.write_text(json.dumps(data))
    base, adaptive = runs
    monkeypatch.setattr(
        sys, "argv", ["audit", "--baseline", *map(str, base), "--adaptive", *map(str, adaptive), "--probe", str(probe)]
    )
    assert main() == 1
    seed = json.loads(capsys.readouterr().out)["seeds"]["2"]
    assert seed["adaptive"]["plans"][0]["held_out"] == 0.01
    assert seed["final_probe"]["failed_batches"] == [1]
    data["batches"][1]["relative_error"] = 0.01
    probe.write_text(json.dumps(data))
    assert audit(*runs, [probe])["passed"]
    with pytest.raises(ValueError, match="duplicate probe"):
        audit(*runs, [probe, probe])
    data["ckpt"] = "candidate-2/step_000011"
    probe.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="final saved plan"):
        audit(*runs, [probe])
