"""Watch-mode retry, timeout, and exit-code behaviour for diloco_worker."""
from __future__ import annotations

import inspect
import io
import json
import os
import sys
import threading
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "coordinator"))
sys.path.insert(0, os.path.join(ROOT, "worker"))

import diloco_worker  # noqa: E402


def scdo_lines(text):
    out = []
    for line in text.splitlines():
        if line.startswith(diloco_worker.SCDO_PREFIX):
            out.append(json.loads(line[len(diloco_worker.SCDO_PREFIX):]))
    return out


class DilocoWorkerWatchRetryTests(unittest.TestCase):
    def _watch(self, **kwargs):
        defaults = dict(
            coord_url="http://127.0.0.1:9",
            token="tok",
            worker_id="miner-a",
            operator="op-a",
            device="cpu",
            poll_interval=1.0,
            max_rounds=1,
        )
        defaults.update(kwargs)
        watchdog = defaults.get("stop_event")
        if watchdog is None:
            watchdog = threading.Event()
            defaults["stop_event"] = watchdog
        timed_out = {"flag": False}

        def _expire():
            timed_out["flag"] = True
            watchdog.set()

        timer = threading.Timer(20.0, _expire)
        timer.daemon = True
        timer.start()
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                rc = diloco_worker.watch_rounds(**defaults)
        finally:
            timer.cancel()
        self.assertFalse(timed_out["flag"], "watch_rounds exceeded the 20s test watchdog")
        return rc, scdo_lines(buf.getvalue())

    def _open_status(self, round_id=14):
        def fake_call(base, method, path, body=None, token=None):
            del base, method, body, token
            self.assertEqual(path, "/api/v1/diloco/status")
            return 200, {"active_rounds": [{"round_id": round_id, "status": "OPEN"}]}

        return fake_call

    def test_blob_http_timeouts_are_at_least_120_seconds(self):
        self.assertGreaterEqual(diloco_worker.BLOB_HTTP_TIMEOUT, 120)
        fetch_src = inspect.getsource(diloco_worker._fetch_checkpoint_bin)
        gpt_src = inspect.getsource(diloco_worker.run_gpt_round)
        self.assertIn("timeout=BLOB_HTTP_TIMEOUT", fetch_src)
        self.assertIn("timeout=BLOB_HTTP_TIMEOUT", gpt_src)
        signature = inspect.signature(diloco_worker.call_bytes)
        self.assertGreaterEqual(signature.parameters["timeout"].default, 120)

    def test_parse_max_round_retries(self):
        self.assertEqual(diloco_worker.parse_max_round_retries(3), 3)
        self.assertEqual(diloco_worker.parse_max_round_retries("0"), 0)
        with self.assertRaises(RuntimeError):
            diloco_worker.parse_max_round_retries(-1)
        with self.assertRaises(RuntimeError):
            diloco_worker.parse_max_round_retries("nope")

    def test_timeout_does_not_count_and_retries_same_open_round(self):
        attempts = {"n": 0}

        def fake_run_round(**kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise TimeoutError("The read operation timed out")
            return {"round_id": kwargs["round_id"], "submit_status": 200}

        with mock.patch.object(diloco_worker, "call", side_effect=self._open_status(14)), mock.patch.object(
            diloco_worker, "run_round", side_effect=fake_run_round
        ):
            rc, events = self._watch(max_rounds=1)
        self.assertEqual(rc, 0)
        self.assertEqual(attempts["n"], 2)
        errors = [item for item in events if item.get("event") == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["round_id"], 14)
        self.assertEqual(errors[0]["retry"], 1)
        self.assertTrue(errors[0]["will_retry"])
        self.assertIn("The read operation timed out", errors[0]["error"])

    def test_urlerror_timeout_retries_then_succeeds(self):
        attempts = {"n": 0}

        def fake_run_round(**kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise urllib.error.URLError("The read operation timed out")
            return {"round_id": kwargs["round_id"], "submit_status": 200}

        with mock.patch.object(diloco_worker, "call", side_effect=self._open_status(21)), mock.patch.object(
            diloco_worker, "run_round", side_effect=fake_run_round
        ):
            rc, events = self._watch(max_rounds=1)
        self.assertEqual(rc, 0)
        self.assertEqual(attempts["n"], 2)
        errors = [item for item in events if item.get("event") == "error" and item.get("round_id") == 21]
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0]["will_retry"])

    def test_exceeding_max_round_retries_skips_without_spinning(self):
        stop = threading.Event()
        attempts = {"n": 0}
        polls = {"n": 0}

        def fake_call(base, method, path, body=None, token=None):
            del base, method, body, token
            self.assertEqual(path, "/api/v1/diloco/status")
            polls["n"] += 1
            if attempts["n"] >= 2 and polls["n"] >= 3:
                stop.set()
            return 200, {"active_rounds": [{"round_id": 8, "status": "OPEN"}]}

        def fake_run_round(**_kwargs):
            attempts["n"] += 1
            raise TimeoutError("The read operation timed out")

        with mock.patch.object(diloco_worker, "call", side_effect=fake_call), mock.patch.object(
            diloco_worker, "run_round", side_effect=fake_run_round
        ):
            rc, events = self._watch(max_rounds=1, max_round_retries=1, stop_event=stop)
        self.assertEqual(rc, 0)
        self.assertEqual(attempts["n"], 2)
        errors = [item for item in events if item.get("event") == "error" and item.get("round_id") == 8]
        self.assertEqual(len(errors), 2)
        self.assertTrue(errors[0]["will_retry"])
        self.assertFalse(errors[1]["will_retry"])
        self.assertEqual(errors[1]["retry"], 2)

    def test_http_409_is_not_retried_and_counts_as_done(self):
        attempts = {"n": 0}

        def fake_run_round(**_kwargs):
            attempts["n"] += 1
            raise diloco_worker.DilocoRequestError(
                "delta.bin submit failed: 409 {'error': 'delta already submitted for this worker and round'}",
                status=409,
            )

        with mock.patch.object(diloco_worker, "call", side_effect=self._open_status(9)), mock.patch.object(
            diloco_worker, "run_round", side_effect=fake_run_round
        ):
            rc, events = self._watch(max_rounds=1)
        self.assertEqual(rc, 0)
        self.assertEqual(attempts["n"], 1)
        retry_errors = [
            item for item in events
            if item.get("event") == "error" and item.get("will_retry") is True
        ]
        self.assertEqual(retry_errors, [])

    def test_http_401_is_not_retried_indefinitely(self):
        stop = threading.Event()
        attempts = {"n": 0}

        def fake_call(base, method, path, body=None, token=None):
            del base, method, body, token
            self.assertEqual(path, "/api/v1/diloco/status")
            if attempts["n"] >= 1:
                stop.set()
            return 200, {"active_rounds": [{"round_id": 4, "status": "OPEN"}]}

        def fake_run_round(**_kwargs):
            attempts["n"] += 1
            raise diloco_worker.DilocoRequestError("join failed: 401 {'error': 'unauthorized'}", status=401)

        with mock.patch.object(diloco_worker, "call", side_effect=fake_call), mock.patch.object(
            diloco_worker, "run_round", side_effect=fake_run_round
        ):
            rc, events = self._watch(max_rounds=1, stop_event=stop)
        self.assertEqual(rc, 0)
        self.assertEqual(attempts["n"], 1)
        errors = [item for item in events if item.get("event") == "error" and item.get("round_id") == 4]
        self.assertEqual(len(errors), 1)
        self.assertFalse(errors[0]["will_retry"])
        self.assertEqual(errors[0]["submit_status"], 401)

    def test_watch_exit_code_is_nonzero_when_max_rounds_are_incomplete(self):
        stopper = threading.Event()
        self.assertEqual(
            diloco_worker._watch_exit_code(stopper=stopper, rounds_done=1, limit=2),
            1,
        )
        stopper.set()
        self.assertEqual(
            diloco_worker._watch_exit_code(stopper=stopper, rounds_done=1, limit=2),
            0,
        )
        self.assertEqual(
            diloco_worker._watch_exit_code(stopper=threading.Event(), rounds_done=2, limit=2),
            0,
        )

    def test_http_503_is_retryable(self):
        self.assertTrue(
            diloco_worker.is_retryable_round_error(
                diloco_worker.DilocoRequestError("join failed: 503", status=503)
            )
        )
        self.assertFalse(
            diloco_worker.is_retryable_round_error(
                diloco_worker.DilocoRequestError("join failed: 403", status=403)
            )
        )


if __name__ == "__main__":
    unittest.main()
