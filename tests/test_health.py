"""TensorFold-compatible /health without a model, GPU, or listening socket."""

import contextlib
import importlib.util
import io
import json
import os
import socket
import sys
import threading
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import ReusePortThreadingHTTPServer, _health_response, make_handler


ENGINE_HEALTH = {
    "status": "ok",
    "device": "NVIDIA GB10",
    "sm": "12.1",
    "vision": True,
    "max_slots": 16,
    "active_sessions": 2,
    "pending_requests": 1,
    "max_seq_len": 1048576,
    "kv_used_tokens": 249088,
    "kv_capacity_tokens": 1638400,
    "prompt_tokens_total": 11757677,
    "cached_tokens_total": 10646569,
    "generation_tokens_total": 93022,
    "decode_tokens_per_second": 72.25,
    "prefill_tokens_per_second": 1234567.89,
}


class FakeEngine:
    def health(self):
        return dict(ENGINE_HEALTH)


def request(handler_class, path):
    client, server = socket.socketpair()
    sock = Mock(wraps=server)
    sock.setsockopt = Mock()
    sock.makefile.return_value = io.BytesIO(
        f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode()
    )
    reply = io.BytesIO()
    sock.sendall.side_effect = reply.write
    try:
        with patch.object(handler_class, "log_message"), contextlib.redirect_stderr(io.StringIO()):
            handler_class(sock, ("127.0.0.1", 1), None)
    finally:
        client.close()
        server.close()
    sock.makefile.return_value = io.BytesIO(reply.getvalue())
    with HTTPResponse(sock) as response:
        response.begin()
        return response.status, response.read().decode()


class HealthTest(unittest.TestCase):
    def test_health_adds_tensorfold_fields_and_preserves_flat_fields(self):
        handler = make_handler(FakeEngine(), Mock(), "NemoChonk-Flash")
        status, payload = request(handler, "/health")
        self.assertEqual(status, 200)
        body = json.loads(payload)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["model"], "NemoChonk-Flash")
        self.assertEqual(body["model_ids"], ["NemoChonk-Flash"])
        self.assertEqual(body["max_batch_size"], 16)
        self.assertIs(body["warming"], False)
        self.assertEqual(body["backend"], "cuda")
        self.assertEqual(body["live"], {
            "connections": 3,
            "waiting": 1,
            "decode_tokens_per_second": 72.2,
            "prefill_tokens_per_second": 1234567.9,
        })
        for key, value in ENGINE_HEALTH.items():
            self.assertEqual(body[key], value, key)

    def test_missing_native_rates_are_zero_for_rolling_restarts(self):
        engine = FakeEngine()
        engine.health = lambda: {"status": "ok", "max_slots": 4,
                                 "active_sessions": 1, "pending_requests": 2}
        handler = make_handler(engine, Mock(), "NemoChonk-Nano")
        status, payload = request(handler, "/health")
        self.assertEqual(status, 200)
        body = json.loads(payload)
        self.assertEqual(body["live"], {
            "connections": 3,
            "waiting": 2,
            "decode_tokens_per_second": 0.0,
            "prefill_tokens_per_second": 0.0,
        })

    def test_metrics_still_uses_the_flat_engine_counters(self):
        handler = make_handler(FakeEngine(), Mock(), "NemoChonk-Flash")
        status, payload = request(handler, "/metrics")
        self.assertEqual(status, 200)
        labels = '{model_name="NemoChonk-Flash"}'
        self.assertIn(f"vllm:num_requests_running{labels} 2", payload)
        self.assertIn(f"vllm:num_requests_waiting{labels} 1", payload)
        self.assertIn(f"vllm:prompt_tokens_total{labels} 11757677", payload)
        self.assertIn(f"vllm:generation_tokens_total{labels} 93022", payload)

    def test_health_response_does_not_mutate_the_engine_payload(self):
        original = dict(ENGINE_HEALTH)
        response = _health_response(original, "model")
        self.assertEqual(original, ENGINE_HEALTH)
        self.assertIsNot(response, original)
        self.assertIsNot(response["live"], original)


WRITER_PATH = os.environ.get("DGX_DISPLAY_WRITER")


@unittest.skipUnless(WRITER_PATH and Path(WRITER_PATH).is_file(),
                     "set DGX_DISPLAY_WRITER to run the display-writer contract test")
class DisplayWriterContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("dgx_display_writer", WRITER_PATH)
        cls.writer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.writer)

    def test_actual_writer_samples_model_rates_and_queue(self):
        writer = self.writer
        payload = _health_response(ENGINE_HEALTH, "NemoChonk-Flash")
        with patch.object(writer, "engine_health", return_value=payload), \
                patch.object(writer, "engine_metrics", return_value=""), \
                patch.object(writer, "gpu_temp_c", return_value=None), \
                patch.object(writer, "soc_hotspot_c", return_value=None), \
                patch.object(writer, "cpu_temp_c", return_value=None), \
                patch.object(writer, "mem_avail_gib", return_value=None), \
                patch.object(writer, "iface_ipv4", return_value=None), \
                patch.object(writer, "gateway_ipv4", return_value=None), \
                patch.object(writer, "lan_state", return_value=None), \
                patch.object(writer._network, "sample", return_value={}), \
                patch.object(writer._disk, "sample", return_value={}):
            body = writer.sample("http://engine/health", ())
        self.assertEqual(body["state"], "serve")
        self.assertEqual(body["model"], "NemoChonk-Flash")
        self.assertIs(body["loading"], False)
        self.assertEqual(body["decode_tps"], 72.2)
        self.assertEqual(body["prefill_tps"], 1234567.9)
        self.assertEqual(body["connections"], 3)
        self.assertEqual(body["waiting"], 1)
        self.assertIs(body["engine_ok"], True)

    def test_actual_writer_fetches_health_over_loopback_http(self):
        writer = self.writer
        # Avoid the stdlib's reverse-DNS lookup when binding the test socket.
        with patch("socket.getfqdn", return_value="127.0.0.1"):
            server = ReusePortThreadingHTTPServer(
                ("127.0.0.1", 0), make_handler(FakeEngine(), Mock(), "NemoChonk-Flash"))
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/health"
            with patch.object(writer, "gpu_temp_c", return_value=None), \
                    patch.object(writer, "soc_hotspot_c", return_value=None), \
                    patch.object(writer, "cpu_temp_c", return_value=None), \
                    patch.object(writer, "mem_avail_gib", return_value=None), \
                    patch.object(writer, "iface_ipv4", return_value=None), \
                    patch.object(writer, "gateway_ipv4", return_value=None), \
                    patch.object(writer, "lan_state", return_value=None), \
                    patch.object(writer._network, "sample", return_value={}), \
                    patch.object(writer._disk, "sample", return_value={}):
                body = writer.sample(url, ())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(body["state"], "serve")
        self.assertEqual(body["model"], "NemoChonk-Flash")
        self.assertEqual(body["decode_tps"], 72.2)
        self.assertEqual(body["prefill_tps"], 1234567.9)
        self.assertEqual(body["connections"], 3)
        self.assertEqual(body["waiting"], 1)


if __name__ == "__main__":
    unittest.main()
