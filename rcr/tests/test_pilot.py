import http.server
import importlib.util
import json
import re
import threading
import time
from pathlib import Path

import pytest

from rcr.experiments import data
from rcr.experiments.pilot import pilot_checks, pilot_summary
from rcr.llm import LLMError, Message, OllamaLLM


def _rec(i, *, correct=True, conf=0.9, parsed=True, error=False):
    a = {"confidence": conf, "correct": correct}
    e = {"error": error, "signal": 0.5, "issue": "x", "parsed": parsed,
         "action": "STRATEGY" if error else "", "content": "slow down" if error else ""}
    return {"id": str(i), "phase": "u_main", "c0": a, "conditions": {"retry": a}, "entities": {"logic": e},
            "intervened": error, "intervention": {"memory": [], "strategy": "slow down" if error else ""},
            "leak": {"intervention": False}, "seconds": 2.0}


def _good():
    return [_rec(i, correct=i % 2 == 0, conf=0.5 + 0.1 * (i % 4), error=i % 2 == 1) for i in range(12)]


def test_checks_pass_on_healthy_records_and_name_each_failure():
    text, ok = pilot_summary(_good())
    assert ok and "Verdict: GO" in text

    def failed(recs):
        return {c.name for c in pilot_checks(recs) if not c.ok}

    assert "unreadable detector replies" in failed([{**r, "entities": _rec(0, parsed=False)["entities"]} for r in _good()])
    assert "attempts without a confidence" in failed([_rec(i, conf=None) for i in range(12)])
    assert {"first-attempt accuracy", "intervention rate", "distinct confidence values"} <= failed([_rec(i) for i in range(12)])


def test_rows_api_fallback_is_used_without_datasets(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "datasets", None)
    monkeypatch.setattr(data._RowsAPI, "_get", lambda self, i: {
        "num_rows_total": 50, "rows": [{"row": {"question": f"q{i}", "answer": f"work #### {i}"}}]})
    items = data.load_hf("gsm8k", 5, seed=1)
    assert len({it.id for it in items}) == 5
    assert all(it.answers == [it.question[1:]] and it.kind == "number" for it in items)
    with pytest.raises(ImportError):
        data.load_hf("gsm8k")


class FakeOllama(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): ...

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "fake:latest"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req["model"] == "slow":
            time.sleep(1)
        system, user = req["messages"][0]["content"], req["messages"][-1]["content"]
        bad = len(re.search(r"Question[^:]*: (.*)", user).group(1)) % 2
        if "unconscious monitor" in system:
            text = f"ERROR: {'yes' if bad else 'no'}\nSIGNAL: 0.{3 + bad * 4}\nISSUE: vague recall"
        elif "control part" in system:
            text = "ACTION: STRATEGY\nCONTENT: recall the facts first"
        elif "Synthesis agent" in system:
            text = "MEMORY:\n- check the facts\nSTRATEGY: go step by step"
        else:
            text = f"ANSWER: unknown\nDETAILS: d\nCONFIDENCE: 0.{len(user) % 8 + 1}"
        try:
            self._send({"message": {"content": text}})
        except OSError:
            pass


@pytest.fixture
def ollama(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    yield
    server.shutdown()
    server.server_close()


def test_read_timeout_becomes_llm_error(ollama):
    with pytest.raises(LLMError):
        OllamaLLM("slow", timeout=0.2).complete([Message("system", "s"), Message("user", "Question: x")])


def test_pilot_script_end_to_end(ollama, tmp_path, monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / "pilot" / "run.py"
    spec = importlib.util.spec_from_file_location("pilot_run", path)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "ITEMS", tmp_path / "items.jsonl")
    with pytest.raises(SystemExit, match="not installed"):
        run.main(["smoke", "-m", "missing"])
    with pytest.raises(SystemExit, match="No frozen sample"):
        run.main(["pilot", "-m", "fake"])
    assert run.main(["smoke", "-m", "fake"]) == 1  # every answer is wrong: the accuracy check must fail
    assert "first-attempt accuracy | 0.00 | 0.25 to 0.85 | FAIL" in capsys.readouterr().out
    assert "Table U1" in (tmp_path / "smoke_fake.md").read_text(encoding="utf-8")
    run.main(["smoke", "-m", "fake"])
    assert "'skipped': 24" in capsys.readouterr().out
