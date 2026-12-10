import json
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from safetensors.numpy import save_file

from areno import usage_stats


def test_model_stats_keep_known_model_and_family_without_checkpoint_path(tmp_path):
    checkpoint = tmp_path / "private-checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "_name_or_path": "private-owner/custom-weight"}), encoding="utf-8"
    )
    assert usage_stats._model_metadata(str(checkpoint), None) == {"model_family": "qwen3"}
    assert usage_stats._model_metadata(str(checkpoint), "Qwen/Qwen3-0.6B") == {
        "model_family": "qwen3",
        "model": "Qwen/Qwen3-0.6B",
    }


def test_disabled_usage_stats_does_not_start_a_reporter(monkeypatch):
    monkeypatch.setenv("ARENO_USAGE_STATS", "0")
    assert usage_stats.start_usage_stats("serve", "cuda", 8, 2) is None


def test_usage_stats_reads_parameter_shape_and_model_weight_bytes_cpu(tmp_path):
    weights = tmp_path / "model.safetensors"
    save_file({"model.weight": np.zeros((3, 4), dtype=np.float32)}, weights)
    assert usage_stats._model_metadata(str(tmp_path), None) == {
        "model_parameters": 12,
        "model_weight_bytes": weights.stat().st_size,
    }


def test_usage_stats_reports_lifecycle_and_counters(monkeypatch):
    received = queue.Queue()

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(503 if data["seq_number"] == 0 else 204)
            self.end_headers()
            received.put((self.path, data))

        def log_message(self, *_):
            pass

    monkeypatch.delenv("ARENO_USAGE_STATS", raising=False)
    monkeypatch.setattr(usage_stats, "_system_metadata", lambda backend: {"areno_version": "0.12.0"})
    monkeypatch.setattr(usage_stats, "_INTERVAL_S", 0.05)

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as server:
        listener = threading.Thread(target=server.serve_forever, daemon=True)
        listener.start()
        monkeypatch.setattr(usage_stats, "_DEFAULT_URL", f"http://127.0.0.1:{server.server_port}/v1/usage-stats")
        reporter = usage_stats.start_usage_stats(
            "train",
            "CUDA",
            8,
            2,
            algorithm="private algorithm",
            quantization_bits=4,
            training_config={"batch_size": 2, "learning_rate": 1e-5},
        )
        assert reporter is not None
        try:
            path, start = received.get(timeout=2)
            assert path == "/v1/usage-stats"
            assert start["lifecycle"] == "start" and start["seq_number"] == 0
            assert start["backend"] == "cuda" and start["total_num_gpus"] == 8 and start["dp_size"] == 4
            assert start["algorithm"] == "custom"
            assert start["quantization_bits"] == 4
            assert start["training_config"] == {"batch_size": 2, "learning_rate": 1e-5}
            reporter.record_training_step()
            reporter.record_rollout_batch()

            _, heartbeat = received.get(timeout=2)
            assert heartbeat["lifecycle"] == "heartbeat"
            assert heartbeat["total_failed"] == 1
            assert heartbeat["session_id"] == start["session_id"]
            reporter.close(wait=2)

            _, end = received.get(timeout=2)
            while end["lifecycle"] != "end":
                _, end = received.get(timeout=2)
            assert end["total_success"] >= 1 and end["total_failed"] == 1
            assert end["total_num_running_jobs"] == 0
            assert end["training_steps"] == end["rollout_batches"] == 1
            assert end["session_start_timestamp_ms"] == start["session_start_timestamp_ms"]
            assert end["library_usages"] == ["rollout", "train", "training"]
        finally:
            reporter.close(wait=2)
            server.shutdown()
            listener.join(timeout=2)
