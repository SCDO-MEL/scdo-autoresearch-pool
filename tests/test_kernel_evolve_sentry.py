"""Sentry telemetry, before/after variants, AST retry, and CPU eval worker."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "worker"))

from agent.kernel_evolve.cpu_eval import CpuEvalKernelWorker  # noqa: E402
from agent.kernel_evolve.dryrun import (  # noqa: E402
    IMPROVED_KERNEL,
    SEED_KERNEL,
    UNSAFE_KERNEL,
    DryRunKernelWorker,
    DryRunNemotron,
)
from agent.kernel_evolve.loop import EvolutionLoop, _history_summary  # noqa: E402
from agent.kernel_evolve.mutate import propose, screen_candidate  # noqa: E402
from agent.kernel_evolve import telemetry  # noqa: E402
from agent.kernel_evolve.variant import resolve_variant  # noqa: E402
from agent.kernel_evolve.client import TokenFactoryClient, reasoning_tokens_from_usage  # noqa: E402
from agent.kernel_evolve.errors import KernelEvolveError  # noqa: E402
from agent.kernel_evolve.render import chart_model, render_png  # noqa: E402
from campaigns.kernelbench.solexec_eval import evaluate as solexec_evaluate  # noqa: E402
from nebius.adapter import compare_receipts  # noqa: E402

COMPARE = os.path.join(ROOT, "examples", "sentry_agent_tracing_compare.py")
SOL_BAD = os.path.join(ROOT, "tests", "fixtures", "kernelbench", "solexec", "solution_bad.py")


def _png_bytes() -> bytes:
    from agent.kernel_evolve.render import chart_model, render_png

    return render_png(chart_model([], {
        "metric_value": 1.0,
        "correct": True,
        "status": "ok",
        "cases": [{
            "spec": "batch_size=1,hidden_size=4096",
            "correct": True,
            "speedup": 1.0,
            "reference_median_ms": 0.04,
            "candidate_median_ms": 0.04,
        }],
    }))


def _payload_has_image(payload) -> bool:
    messages = payload.get("messages") or []
    content = (messages[-1] if messages else {}).get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(part, dict) and part.get("type") == "image_url" for part in content)


class _UnsafeThenSafe(DryRunNemotron):
    def __call__(self, payload):
        self.calls += 1
        self.payloads.append(payload)
        messages = payload.get("messages") or []
        last = messages[-1] if messages else {}
        content = last.get("content")
        text = ""
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text += part.get("text") or ""
        elif isinstance(content, str):
            text = content
        if "Read the attached latency" in text:
            return {
                "id": "dry-run-nemotron",
                "model": "nvidia/Nemotron-3.5-Super-VL",
                "choices": [{"message": {"role": "assistant", "content": "Chart diagnosis: keep going."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            }
        if "AST screen rejected" in text:
            body = f"```python\n{IMPROVED_KERNEL}```\n"
        else:
            body = f"```python\n{UNSAFE_KERNEL}```\n"
        return {
            "id": "dry-run-nemotron",
            "model": "nvidia/Nemotron-3.5-Super-VL",
            "choices": [{"message": {"role": "assistant", "content": body}}],
            "usage": {"prompt_tokens": 24, "completion_tokens": 16, "total_tokens": 40},
        }


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        telemetry.reset_telemetry_for_tests()

    def tearDown(self):
        telemetry.reset_telemetry_for_tests()
        os.environ.pop("SENTRY_DSN", None)

    def test_start_new_trace_is_noop_without_sentry(self):
        os.environ.pop("SENTRY_DSN", None)
        telemetry.reset_telemetry_for_tests()
        self.assertFalse(telemetry.init_telemetry())
        first = telemetry.start_new_trace()
        second = telemetry.start_new_trace()
        self.assertTrue(first)
        self.assertTrue(second)
        self.assertNotEqual(first, second)
        self.assertEqual(telemetry.current_trace_id(), second)

    def test_noop_without_dsn(self):
        os.environ.pop("SENTRY_DSN", None)
        self.assertFalse(telemetry.init_telemetry())
        self.assertFalse(telemetry.is_enabled())
        with telemetry.chat_span(
            step="diagnose",
            model="nvidia/Nemotron-3.5-Super-VL",
            messages=[{"role": "user", "content": "hi"}],
        ) as span:
            span.set_attribute("kernel_evolve.step", "diagnose")
        telemetry.flush_telemetry()

    def test_noop_without_sdk(self):
        os.environ["SENTRY_DSN"] = "https://public@example.ingest.sentry.io/1"
        with patch.dict(sys.modules, {"sentry_sdk": None}):
            telemetry.reset_telemetry_for_tests()
            with patch("builtins.__import__", side_effect=ImportError("missing")):
                # init_telemetry catches ImportError from `import sentry_sdk`
                pass
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "sentry_sdk" or name.startswith("sentry_sdk."):
                raise ImportError("sentry-sdk missing")
            return real_import(name, *args, **kwargs)

        telemetry.reset_telemetry_for_tests()
        with patch("builtins.__import__", fake_import):
            self.assertFalse(telemetry.init_telemetry(force=True))
        self.assertFalse(telemetry.is_enabled())

    def test_scrubber_redacts_secrets_and_images(self):
        png = _png_bytes()
        b64 = base64.b64encode(png).decode("ascii")
        os.environ["NEBIUS_API_KEY"] = "nb-secret-key-value"
        os.environ["SENTRY_DSN"] = "https://abcd1234@o123.ingest.sentry.io/456"
        try:
            text = telemetry.redact_text(
                "Authorization: Bearer abcdefghijk "
                "NEBIUS_API_KEY=nb-secret-key-value "
                f"data:image/png;base64,{b64} "
                "https://abcd1234@o123.ingest.sentry.io/456"
            )
        finally:
            os.environ.pop("NEBIUS_API_KEY", None)
        self.assertNotIn("nb-secret-key-value", text)
        self.assertNotIn(b64[:40], text)
        self.assertNotIn("abcd1234@o123", text)
        self.assertIn("image sha256=", text)
        self.assertIn("bytes=", text)
        span = {
            "name": "chat model",
            "attributes": {
                "gen_ai.input.messages": f"data:image/png;base64,{b64}",
                "SENTRY_DSN": "https://abcd1234@o123.ingest.sentry.io/456",
            },
        }
        scrubbed = telemetry.before_send_span(span, {})
        blob = json.dumps(scrubbed)
        self.assertNotIn(b64[:40], blob)
        self.assertEqual(scrubbed["attributes"]["SENTRY_DSN"], "[redacted]")
        event = telemetry.before_send({"extra": {"api_key": "secret-value", "note": "ok"}}, {})
        self.assertEqual(event["extra"]["api_key"], "[redacted]")

    def test_image_metadata_helper(self):
        png = _png_bytes()
        meta = telemetry.image_metadata(png)
        self.assertTrue(meta["image_attached"])
        self.assertEqual(meta["image_bytes"], len(png))
        self.assertEqual(len(meta["image_sha256"]), 64)
        messages = telemetry.messages_for_span(
            [{"role": "user", "content": "Read the chart."}],
            image_png=png,
        )
        self.assertNotIn("base64,", messages)
        self.assertIn(meta["image_sha256"], messages)

    @unittest.skipUnless(telemetry.sentry_available(), "sentry-sdk is not installed")
    def test_init_sets_conversation_and_span_attributes(self):
        captured = []

        def before_send_span(span, hint):
            captured.append(span)
            return telemetry.before_send_span(span, hint)

        os.environ["SENTRY_DSN"] = "https://public@example.ingest.sentry.io/1"
        os.environ["SENTRY_ENV"] = "after-fix"
        os.environ["SENTRY_RELEASE"] = "kernel-evolve-test"
        telemetry.reset_telemetry_for_tests()
        import sentry_sdk
        from sentry_sdk.transport import Transport

        class Capture(Transport):
            def capture_envelope(self, envelope):
                return None

        with patch.object(sentry_sdk, "init", wraps=sentry_sdk.init) as init_mock:
            # Call the real initializer through telemetry, then replace transport
            # by initializing a capturing client ourselves after checking options.
            enabled = telemetry.init_telemetry(force=True)
        self.assertTrue(enabled)
        kwargs = init_mock.call_args.kwargs
        self.assertEqual(kwargs["traces_sample_rate"], 1.0)
        self.assertEqual(kwargs["data_collection"], {"gen_ai": {"inputs": True, "outputs": True}})
        self.assertEqual(kwargs["environment"], "after-fix")
        self.assertEqual(kwargs["release"], "kernel-evolve-test")
        self.assertTrue(callable(kwargs["before_send"]))
        self.assertTrue(callable(kwargs["before_send_span"]))

        sentry_sdk.init(
            dsn=os.environ["SENTRY_DSN"],
            traces_sample_rate=1.0,
            data_collection={"gen_ai": {"inputs": True, "outputs": True}},
            before_send=telemetry.before_send,
            before_send_span=before_send_span,
            transport=Capture(),
            default_integrations=False,
        )
        telemetry._STATE["enabled"] = True
        telemetry._STATE["sdk"] = sentry_sdk
        telemetry.set_conversation_id("run-test-1")
        png = _png_bytes()
        with telemetry.invoke_agent_span(run_id="run-test-1", variant="after"):
            with telemetry.chat_span(
                step="diagnose",
                model="nvidia/Nemotron-3.5-Super-VL",
                messages=[{"role": "user", "content": "Read the attached latency chart."}],
                image_png=png,
                round_index=1,
                history_chars=12,
            ) as span:
                telemetry.finish_chat_span(
                    span,
                    {"id": "resp-1", "model": "nvidia/Nemotron-3.5-Super-VL", "usage": {"prompt_tokens": 11, "completion_tokens": 5}},
                    "slow on batch 1",
                )
            with telemetry.tool_span(name="train_kernel", arguments={"kind": "TRAIN"}, round_index=1) as tool:
                telemetry.finish_tool_span(
                    tool,
                    {"status": "failed", "error": "correctness check failed"},
                    failed=True,
                    error_type="TrainFailure",
                    error_message="correctness check failed",
                )
        telemetry.flush_telemetry()
        ops = {(item.get("attributes") or {}).get("sentry.op") for item in captured}
        self.assertIn("gen_ai.invoke_agent", ops)
        self.assertIn("gen_ai.chat", ops)
        self.assertIn("gen_ai.execute_tool", ops)
        chat = next(item for item in captured if (item.get("attributes") or {}).get("sentry.op") == "gen_ai.chat")
        attrs = chat["attributes"]
        self.assertEqual(attrs["gen_ai.operation.name"], "chat")
        self.assertEqual(attrs["gen_ai.provider.name"], "nebius")
        self.assertEqual(attrs["kernel_evolve.step"], "diagnose")
        self.assertEqual(attrs["kernel_evolve.round"], 1)
        self.assertTrue(attrs["kernel_evolve.image_attached"])
        self.assertEqual(attrs["kernel_evolve.history_chars"], 12)
        self.assertEqual(attrs["gen_ai.usage.input_tokens"], 11)
        self.assertEqual(attrs["gen_ai.conversation.id"], "run-test-1")
        self.assertNotIn("base64,", json.dumps(attrs))
        tool = next(item for item in captured if (item.get("attributes") or {}).get("gen_ai.tool.name") == "train_kernel")
        self.assertEqual(tool["status"], "error")
        self.assertEqual(tool["attributes"]["error.type"], "TrainFailure")
        os.environ.pop("SENTRY_ENV", None)
        os.environ.pop("SENTRY_RELEASE", None)

    @unittest.skipUnless(telemetry.sentry_available(), "sentry-sdk is not installed")
    def test_new_trace_gives_variants_distinct_sentry_trace_ids(self):
        os.environ["SENTRY_DSN"] = "https://public@example.ingest.sentry.io/1"
        telemetry.reset_telemetry_for_tests()
        import sentry_sdk
        from sentry_sdk.transport import Transport

        captured = []

        class Capture(Transport):
            def capture_envelope(self, envelope):
                for item in envelope.items:
                    payload = item.payload.json
                    if payload:
                        captured.append(payload)

        self.assertTrue(telemetry.init_telemetry(force=True))
        sentry_sdk.init(
            dsn=os.environ["SENTRY_DSN"],
            traces_sample_rate=1.0,
            transport=Capture(),
            default_integrations=False,
        )
        telemetry._STATE["enabled"] = True
        telemetry._STATE["sdk"] = sentry_sdk

        ids = []
        for variant in ("before", "after"):
            telemetry.start_new_trace()
            with telemetry.invoke_agent_span(run_id=f"run-{variant}", variant=variant) as span:
                ids.append(getattr(span, "trace_id", None) or telemetry.current_trace_id())
        telemetry.flush_telemetry()
        self.assertEqual(len(ids), 2)
        self.assertTrue(ids[0])
        self.assertTrue(ids[1])
        self.assertNotEqual(ids[0], ids[1])
        os.environ.pop("SENTRY_DSN", None)


class VariantBehaviorTests(unittest.TestCase):
    def test_resolve_variant_default_and_env(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KERNEL_EVOLVE_VARIANT", None)
            self.assertIsNone(resolve_variant(None))
        with patch.dict(os.environ, {"KERNEL_EVOLVE_VARIANT": "after"}, clear=False):
            self.assertEqual(resolve_variant(None), "after")
        self.assertEqual(resolve_variant("before"), "before")

    def test_history_cap_after_keeps_recent_rounds_and_best(self):
        rounds = [
            {"round": i, "verdict": "REJECTED", "candidate_sha256": f"{i:064d}", "train_receipt": {"metric_value": 1.0}}
            for i in range(1, 7)
        ]
        full = _history_summary(rounds)
        capped = _history_summary(rounds, cap=3, best_speedup=1.35, best_sha256="abc123")
        self.assertIn("round 1:", full)
        self.assertNotIn("round 1:", capped)
        self.assertIn("round 6:", capped)
        self.assertIn("best so far: speedup=1.35", capped)
        self.assertLess(len(capped), len(full))

    def test_before_attaches_png_twice_after_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = EvolutionLoop(output_dir=os.path.join(tmp, "before"), dry_run=True, max_iterations=2, variant="before")
            before.run()
            after = EvolutionLoop(output_dir=os.path.join(tmp, "after"), dry_run=True, max_iterations=2, variant="after")
            after.run()
        before_propose = [
            payload for payload in before.stub.payloads
            if "Propose the next candidate." in json.dumps(payload)
        ]
        after_propose = [
            payload for payload in after.stub.payloads
            if "Propose the next candidate." in json.dumps(payload)
        ]
        self.assertTrue(before_propose)
        self.assertTrue(all(_payload_has_image(payload) for payload in before_propose))
        self.assertTrue(after_propose)
        self.assertTrue(all(not _payload_has_image(payload) for payload in after_propose))
        self.assertGreater(before.metrics["duplicate_image_attachments"], 0)
        self.assertEqual(after.metrics["duplicate_image_attachments"], 0)
        self.assertTrue(all("max_tokens" not in payload for payload in before.stub.payloads))
        self.assertTrue(all(payload.get("max_tokens") == 4096 for payload in after.stub.payloads))
        self.assertTrue(all("chat_template_kwargs" not in payload for payload in before.stub.payloads))
        self.assertTrue(all(
            (payload.get("chat_template_kwargs") or {}).get("enable_thinking") is False
            for payload in after.stub.payloads
        ))

    def test_after_caps_history_over_eight_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = EvolutionLoop(
                output_dir=os.path.join(tmp, "before"),
                dry_run=True,
                max_iterations=8,
                max_gpu_jobs=16,
                max_tokens=200000,
                variant="before",
            )
            before_report = before.run()
            after = EvolutionLoop(
                output_dir=os.path.join(tmp, "after"),
                dry_run=True,
                max_iterations=8,
                max_gpu_jobs=16,
                max_tokens=200000,
                variant="after",
            )
            after_report = after.run()
        self.assertGreater(
            before_report["rounds"][-1]["history_chars"],
            after_report["rounds"][-1]["history_chars"],
        )
        last_after_prompt = json.dumps(after.stub.payloads[-1])
        self.assertIn("showing last 3 of", last_after_prompt)
        self.assertLess(after_report["prompt_tokens"], before_report["prompt_tokens"])

    def test_after_retries_ast_failure_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(
                output_dir=tmp,
                dry_run=True,
                max_iterations=1,
                variant="after",
            )
            loop.stub = _UnsafeThenSafe()
            loop.client.stub = loop.stub
            report = loop.run()
        self.assertEqual(report["rounds"][0]["verdict"] in ("VERIFIED", "REJECTED", "MISMATCH", "FAILED"), True)
        self.assertGreaterEqual(loop.metrics["ast_errors"], 1)
        self.assertTrue(any("AST screen rejected" in json.dumps(payload) for payload in loop.stub.payloads))
        self.assertIn("SCDO_DRY_RUN_IMPROVED", report["rounds"][0].get("candidate_source") or "")

    def test_before_drops_round_on_ast_failure_without_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(
                output_dir=tmp,
                dry_run=True,
                max_iterations=1,
                variant="before",
            )
            loop.stub = _UnsafeThenSafe()
            loop.client.stub = loop.stub
            report = loop.run()
        self.assertEqual(report["rounds"][0]["verdict"], "FAILED")
        self.assertFalse(any("AST screen rejected" in json.dumps(payload) for payload in loop.stub.payloads))

    def test_default_variant_preserves_duplicate_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=1)
            loop.run()
        propose_payloads = [
            payload for payload in loop.stub.payloads
            if "Propose the next candidate." in json.dumps(payload)
        ]
        self.assertTrue(propose_payloads)
        self.assertTrue(_payload_has_image(propose_payloads[0]))
        self.assertNotIn("max_tokens", propose_payloads[0])


class CpuEvalWorkerTests(unittest.TestCase):
    def test_cpu_eval_accepts_seed_and_rejects_broken_kernel(self):
        worker = CpuEvalKernelWorker()
        ok = worker.run(
            {"diff": SEED_KERNEL, "kind": "TRAIN", "seed": 42, "fixed_steps": 1, "metric_name": "speedup"},
            node_id="cpu-train",
        )
        self.assertEqual(ok.receipt["status"], "ok")
        self.assertTrue(ok.receipt["correct"])
        self.assertFalse(ok.receipt["hardware_verified"])
        self.assertEqual(ok.receipt["timing_backend"], "cpu-mock")
        self.assertEqual(ok.receipt["steps_completed"], 1)
        self.assertTrue(ok.receipt["diff_sha256"])

        with open(SOL_BAD, encoding="utf-8") as handle:
            bad_source = handle.read()
        bad = worker.run(
            {"diff": bad_source, "kind": "TRAIN", "seed": 42, "fixed_steps": 1},
            node_id="cpu-train-bad",
        )
        self.assertEqual(bad.receipt["status"], "failed")
        self.assertFalse(bad.receipt["correct"])
        self.assertIn("correctness", bad.receipt.get("error") or "")

    def test_hash_worker_marks_broken_kernel_ok(self):
        worker = DryRunKernelWorker()
        with open(SOL_BAD, encoding="utf-8") as handle:
            bad_source = handle.read()
        result = worker.run(
            {
                "id": 1,
                "campaign_id": 1,
                "kind": "TRAIN",
                "track": "kernelbench",
                "diff": bad_source,
                "fixed_steps": 1,
                "seed": 42,
                "dataset_hash": "synthetic-rmsnorm-fixture",
                "metric_name": "speedup",
                "metric_direction": "maximize",
                "eps": 0.10,
                "timeout_seconds": 30,
                "track_config": {},
            },
            node_id="hash-train",
        )
        self.assertEqual(result.receipt["status"], "ok")
        self.assertTrue(result.receipt.get("correct"))

    def test_cpu_eval_loop_records_train_failure(self):
        class BrokenStub(DryRunNemotron):
            def __call__(self, payload):
                self.calls += 1
                self.payloads.append(payload)
                messages = payload.get("messages") or []
                last = messages[-1] if messages else {}
                content = last.get("content")
                text = ""
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text += part.get("text") or ""
                elif isinstance(content, str):
                    text = content
                if "Read the attached latency" in text:
                    return {
                        "id": "dry-run-nemotron",
                        "model": "nvidia/Nemotron-3.5-Super-VL",
                        "choices": [{"message": {"role": "assistant", "content": "Chart diagnosis."}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                    }
                with open(SOL_BAD, encoding="utf-8") as handle:
                    bad = handle.read()
                return {
                    "id": "dry-run-nemotron",
                    "model": "nvidia/Nemotron-3.5-Super-VL",
                    "choices": [{"message": {"role": "assistant", "content": f"```python\n{bad}```\n"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                }

        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(
                output_dir=tmp,
                dry_run=True,
                max_iterations=1,
                cpu_eval=True,
                variant="after",
            )
            loop.stub = BrokenStub()
            loop.client.stub = loop.stub
            report = loop.run()
        self.assertEqual(report["rounds"][0]["verdict"], "FAILED")
        self.assertEqual(report["rounds"][0]["train_receipt"]["status"], "failed")
        self.assertGreaterEqual(report["metrics"]["train_errors"], 1)
        self.assertTrue(report["cpu_eval"])


class CompareRunnerTests(unittest.TestCase):
    def test_compare_script_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, COMPARE, "--iterations", "4", "--output-dir", tmp],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertIn("variant", proc.stdout)
            self.assertIn("before", proc.stdout)
            self.assertIn("after", proc.stdout)
            json_path = os.path.join(tmp, "comparison.json")
            md_path = os.path.join(tmp, "comparison.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))
            with open(json_path, encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertEqual(summary["before"]["variant"], "before")
            self.assertEqual(summary["after"]["variant"], "after")
            self.assertGreater(summary["before"]["duplicate_image_attachments"], 0)
            self.assertEqual(summary["after"]["duplicate_image_attachments"], 0)
            self.assertLess(summary["after"]["total_tokens"], summary["before"]["total_tokens"])
            blob = json.dumps(summary)
            self.assertNotIn("NEBIUS_API_KEY", blob)
            self.assertNotIn("SENTRY_DSN", blob)
            self.assertIn("reasoning_tokens", summary["before"])
            self.assertIn("reason_tok", proc.stdout)
            self.assertTrue(summary["before"].get("trace_id"))
            self.assertTrue(summary["after"].get("trace_id"))
            self.assertNotEqual(summary["before"]["trace_id"], summary["after"]["trace_id"])

    def test_compare_variant_flag_runs_one_side(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, COMPARE, "--variant", "after", "--iterations", "1", "--output-dir", tmp],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            with open(os.path.join(tmp, "comparison.json"), encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertEqual(summary["variant"], "after")
            self.assertEqual(summary["after"]["variant"], "after")
            self.assertFalse(summary["before"])
            self.assertTrue(os.path.isdir(os.path.join(tmp, "after")))
            self.assertFalse(os.path.isdir(os.path.join(tmp, "before")))

    def test_compare_writes_partial_results_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("agent.kernel_evolve.loop.EvolutionLoop.run", side_effect=KernelEvolveError("forced diagnose crash")):
                # Import after patch target is the example module's EvolutionLoop
                pass
            import importlib.util
            spec = importlib.util.spec_from_file_location("sentry_compare", COMPARE)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with patch.object(module.EvolutionLoop, "run", side_effect=KernelEvolveError("forced diagnose crash")):
                code = module.main(["--iterations", "1", "--output-dir", tmp])
            self.assertEqual(code, 2)
            json_path = os.path.join(tmp, "comparison.json")
            md_path = os.path.join(tmp, "comparison.md")
            self.assertTrue(os.path.isfile(json_path))
            self.assertTrue(os.path.isfile(md_path))
            with open(json_path, encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertIn("forced diagnose crash", summary["before"]["error"])
            self.assertIn("forced diagnose crash", summary["after"]["error"])

    def test_compare_rejects_unsafe_output_dir(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("sentry_compare_paths", COMPARE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with self.assertRaises(KernelEvolveError):
            module.safe_output_dir("bad\x00dir")
        with self.assertRaises(KernelEvolveError):
            module.safe_output_dir(os.sep)
        with self.assertRaises(KernelEvolveError):
            module.safe_output_dir("/etc")
        with tempfile.TemporaryDirectory() as tmp:
            resolved = module.safe_output_dir(tmp)
            self.assertEqual(resolved, os.path.realpath(tmp))
            child = module.safe_child_dir(resolved, "before")
            self.assertEqual(os.path.dirname(child), resolved)
            path = module.safe_output_file(resolved, "comparison.json")
            self.assertEqual(os.path.basename(path), "comparison.json")
            with self.assertRaises(KernelEvolveError):
                module.safe_output_file(resolved, "../escape.json")


class ReasoningAndRetryTests(unittest.TestCase):
    def test_reasoning_tokens_are_tracked(self):
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 32},
        }
        self.assertEqual(reasoning_tokens_from_usage(usage), 32)

        def stub(payload):
            return {
                "id": "r1",
                "model": "nvidia/Nemotron-3.5-Super-VL",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": usage,
            }

        client = TokenFactoryClient(dry_run=True, stub=stub)
        client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(client.reasoning_tokens, 32)
        self.assertEqual(client.completion_tokens, 40)

    def test_empty_content_retries_at_higher_cap(self):
        calls = []

        def stub(payload):
            calls.append(payload.get("max_tokens"))
            if payload.get("max_tokens") == 4096:
                return {
                    "id": "trunc",
                    "model": "nvidia/Nemotron-3.5-Super-VL",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None}}],
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 4096,
                        "completion_tokens_details": {"reasoning_tokens": 4096},
                    },
                }
            return {
                "id": "ok",
                "model": "nvidia/Nemotron-3.5-Super-VL",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "recovered"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 0}},
            }

        client = TokenFactoryClient(dry_run=True, stub=stub)
        client.request_max_tokens = 4096
        client.retry_max_tokens = 8192
        response = client.complete([{"role": "user", "content": "diagnose"}])
        self.assertEqual(calls, [4096, 8192])
        self.assertEqual(client.message_text(response), "recovered")
        self.assertEqual(client.reasoning_tokens, 4096)

    def test_chat_template_kwargs_fallback(self):
        client = TokenFactoryClient(dry_run=False)
        client.disable_thinking = True
        posts = []

        def fake_post(payload):
            posts.append(dict(payload))
            if payload.get("chat_template_kwargs"):
                raise KernelEvolveError("Token Factory HTTP 400: unknown field chat_template_kwargs")
            return {
                "id": "ok",
                "model": "nvidia/Nemotron-3.5-Super-VL",
                "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            }

        with patch.dict(os.environ, {"NEBIUS_API_KEY": "test-key"}, clear=False):
            with patch.object(client, "_post", side_effect=fake_post):
                response = client.complete([{"role": "user", "content": "hi"}])
        self.assertEqual(client.message_text(response), "hello")
        self.assertTrue(client.chat_template_kwargs_fallback)
        self.assertEqual(len(posts), 2)
        self.assertIn("chat_template_kwargs", posts[0])
        self.assertNotIn("chat_template_kwargs", posts[1])

    def test_diagnose_error_does_not_crash_the_loop(self):
        class EmptyDiagnose(DryRunNemotron):
            def __call__(self, payload):
                self.calls += 1
                self.payloads.append(payload)
                return {
                    "id": "empty",
                    "model": "nvidia/Nemotron-3.5-Super-VL",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 8},
                }

        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(output_dir=tmp, dry_run=True, max_iterations=1, variant="before")
            loop.stub = EmptyDiagnose()
            loop.client.stub = loop.stub
            report = loop.run()
            self.assertEqual(report["rounds"][0]["verdict"], "FAILED")
            self.assertIn("diagnose failed", report["rounds"][0]["reason"])
            self.assertTrue(os.path.isfile(report["lineage_path"]))


class CpuContractTests(unittest.TestCase):
    def test_pure_python_rmsnorm_verifies_on_cpu_eval(self):
        worker = CpuEvalKernelWorker(warmup=3, iterations=8)
        job = {
            "diff": SEED_KERNEL,
            "kind": "TRAIN",
            "seed": 42,
            "fixed_steps": 1,
            "metric_name": "speedup",
        }
        verdict = None
        train = verify = None
        for attempt in range(3):
            train = worker.run(job, node_id=f"cpu-train-ok-{attempt}")
            verify = worker.run({**job, "kind": "VERIFY"}, node_id=f"cpu-verify-ok-{attempt}")
            self.assertEqual(train.receipt["status"], "ok", train.receipt)
            self.assertEqual(verify.receipt["status"], "ok", verify.receipt)
            self.assertTrue(train.receipt["correct"], train.receipt)
            self.assertTrue(verify.receipt["correct"], verify.receipt)
            verdict = compare_receipts(train.receipt, verify.receipt, 0.10)
            if verdict == "VERIFIED":
                break
        self.assertEqual(verdict, "VERIFIED", {"train": train.receipt, "verify": verify.receipt})

        fixture = os.path.join(ROOT, "tests", "fixtures", "kernelbench", "solexec", "solution_ok.py")
        problem_dir = os.path.join(ROOT, "tests", "fixtures", "kernelbench", "solexec", "synthetic_rmsnorm")
        receipt = solexec_evaluate(
            fixture,
            problem="synthetic_rmsnorm",
            problem_dir=problem_dir,
            mock=True,
            warmup=1,
            iterations=2,
        )
        self.assertTrue(receipt["correct"], receipt)

    def test_after_cpu_eval_rejects_torch_and_retries(self):
        torch_kernel = "import torch\n\ndef run(hidden_states, weight):\n    return hidden_states\n"

        class TorchThenSafe(DryRunNemotron):
            def __call__(self, payload):
                self.calls += 1
                self.payloads.append(payload)
                messages = payload.get("messages") or []
                last = messages[-1] if messages else {}
                content = last.get("content")
                text = ""
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            text += part.get("text") or ""
                elif isinstance(content, str):
                    text = content
                if "Read the attached latency" in text:
                    return {
                        "id": "d",
                        "model": "nvidia/Nemotron-3.5-Super-VL",
                        "choices": [{"message": {"role": "assistant", "content": "Chart diagnosis."}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                    }
                if "do not import torch" in text or "AST screen rejected" in text:
                    body = f"```python\n{SEED_KERNEL}```\n"
                else:
                    body = f"```python\n{torch_kernel}```\n"
                return {
                    "id": "p",
                    "model": "nvidia/Nemotron-3.5-Super-VL",
                    "choices": [{"message": {"role": "assistant", "content": body}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8},
                }

        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(
                output_dir=tmp,
                dry_run=True,
                max_iterations=1,
                cpu_eval=True,
                variant="after",
            )
            loop.stub = TorchThenSafe()
            loop.client.stub = loop.stub
            report = loop.run()
        self.assertGreaterEqual(loop.metrics["ast_errors"], 1)
        self.assertTrue(any("pure Python" in json.dumps(payload) or "do not import torch" in json.dumps(payload) for payload in loop.stub.payloads))
        self.assertEqual(report["rounds"][0]["train_receipt"]["status"], "ok")
        self.assertNotIn("torch", report["rounds"][0].get("candidate_source") or "")

    def test_before_cpu_eval_keeps_gpu_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            loop = EvolutionLoop(
                output_dir=tmp,
                dry_run=True,
                max_iterations=1,
                cpu_eval=True,
                variant="before",
            )
            loop.run()
        blob = json.dumps(loop.stub.payloads)
        self.assertIn("GPU kernel engineer", blob)
        self.assertNotIn("do not import torch, triton, numpy", blob)

    def test_png_chart_draws_readable_labels(self):
        png = render_png(chart_model([{
            "round": 2,
            "verdict": "VERIFIED",
            "train_receipt": {"metric_value": 1.35},
        }], {
            "metric_value": 1.35,
            "correct": True,
            "status": "ok",
            "cases": [{
                "spec": "batch_size=2,hidden_size=4",
                "correct": True,
                "speedup": 1.35,
                "reference_median_ms": 0.04,
                "candidate_median_ms": 0.03,
            }],
        }))
        self.assertTrue(png.startswith(b"\x89PNG"))
        # Header labels paint light pixels into the top band.
        import zlib
        import struct
        # Skip signature + IHDR chunk (8 + 25)
        offset = 8
        raw = b""
        width = height = None
        while offset < len(png):
            length = struct.unpack(">I", png[offset:offset + 4])[0]
            tag = png[offset + 4:offset + 8]
            data = png[offset + 8:offset + 8 + length]
            if tag == b"IHDR":
                width, height = struct.unpack(">II", data[:8])
            elif tag == b"IDAT":
                raw += data
            offset += 12 + length
        pixels = zlib.decompress(raw)
        stride = width * 3 + 1
        light = 0
        for y in range(0, 28):
            row = pixels[y * stride + 1:(y + 1) * stride]
            for x in range(0, width * 3, 3):
                if row[x] > 180 and row[x + 1] > 180 and row[x + 2] > 180:
                    light += 1
        self.assertGreater(light, 20)


if __name__ == "__main__":
    unittest.main()
