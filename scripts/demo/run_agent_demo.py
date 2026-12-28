"""Run one complete agent session against the platform API.

This is the shortest path from a clean checkout to the behaviour of the
project.  It creates a session, lets the agent propose a world write,
confirms that write, replays a turn under an idempotency key and shows
what a client receives in every case.

The scripted mode runs offline and is deterministic, so it can be used as
a smoke test.  The live mode talks to the configured OpenAI-compatible
model and shows one real turn.

    python scripts/demo/run_agent_demo.py
    python scripts/demo/run_agent_demo.py --mode live --message "I enter the ruined hall"
    python scripts/demo/run_agent_demo.py --out reports/agent_demo.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi.testclient import TestClient

from apps.api.main import create_app, model_is_live
from src.agent.contracts import ModelResponse, ModelToolCall
from src.agent.model import FakeAgentModel


#: The repository's own environment file.  The platform reads the
#: process environment, so a developer who keeps the settings in this
#: file would otherwise have to export them by hand before every run.
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env_file(path: Path = ENV_FILE) -> int:
    """Put the settings of the environment file into the process environment.

    The process environment wins: an exported variable is a deliberate
    override of the file.  Only the settings the platform reads are
    taken, and a malformed line is skipped rather than stopping the
    demo.
    """
    if not path.exists():
        return 0
    loaded = 0
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, value = stripped.partition("=")
        name = name.strip()
        value = value.strip().strip("'").strip('"')
        if not name or name in os.environ:
            continue
        os.environ[name] = value
        loaded += 1
    return loaded


#: The write the scripted agent proposes in its first turn.
PROPOSED_WRITE = ModelToolCall(
    id="call-write-1",
    name="update_world_state",
    arguments_raw=(
        '{"operation":"upsert_entity","name":"Aurelia","entity_type":"person",'
        '"description":"The keeper of the moon gate","expected_world_version":0,'
        '"idempotency_key":"write-aurelia"}'
    ),
)


def _scripted_model() -> FakeAgentModel:
    """Return a model that answers with the scripted walkthrough."""
    return FakeAgentModel(
        [
            ModelResponse(tool_calls=[PROPOSED_WRITE]),
            ModelResponse(content="Aurelia opens the moon gate and the tide answers."),
        ]
    )


class _Transcript:
    """Collects the steps of the demo so it can be written down."""

    def __init__(self) -> None:
        self.steps: List[Dict[str, Any]] = []

    def add(self, title: str, detail: Dict[str, Any]) -> None:
        self.steps.append({"step": title, **detail})
        print(f"\n== {title}")
        for key, value in detail.items():
            print(f"   {key}: {value}")


def _run_scripted(client: TestClient, transcript: _Transcript) -> Dict[str, Any]:
    """Walk through the whole session and report what happened."""
    session = client.post("/api/v1/sessions", json={"genre": "fantasy"}).json()
    transcript.add("session created", {"session_id": session["session_id"], "genre": session["genre"]})

    turn = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "I meet the keeper of the moon gate"},
    )
    body = turn.json()
    proposal = body["confirmation"]
    transcript.add(
        "first turn proposes a world write",
        {
            "status": turn.status_code,
            "state": body["state"],
            "tool": proposal["tool_name"],
            "proposed": proposal["canonical_arguments"].get("name"),
            "world_version_before": session["world_version"],
        },
    )

    approved = client.post(f"/api/v1/confirmations/{proposal['confirmation_id']}/approve")
    transcript.add(
        "the write is confirmed",
        {"status": approved.status_code, **approved.json()},
    )

    replay_key = {"Idempotency-Key": "demo-turn-2"}
    second_response = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "The gate opens"},
        headers=replay_key,
    )
    second = second_response.json()
    transcript.add(
        "second turn completes",
        {
            "status": second_response.status_code,
            "state": second["state"],
            "run_id": second["run_id"],
            "text": second["text"],
        },
    )

    replayed = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "The gate opens"},
        headers=replay_key,
    ).json()
    transcript.add(
        "the same key replays the stored turn",
        {"same_run_id": replayed["run_id"] == second["run_id"], "run_id": replayed["run_id"]},
    )

    reused = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "a different message"},
        headers=replay_key,
    )
    transcript.add(
        "the same key with a different content is refused",
        {"status": reused.status_code, "code": reused.json()["code"]},
    )

    trace = client.get(f"/api/v1/runs/{second['run_id']}/trace").json()
    transcript.add(
        "the run leaves a trace",
        {"steps": trace["step_count"], "state": trace["state"], "events": len(trace["events"])},
    )

    summary = client.get(f"/api/v1/sessions/{session['session_id']}").json()
    return {
        "session_id": session["session_id"],
        "world_version": summary["world_version"],
        "run_ids": [body["run_id"], second["run_id"]],
        "confirmation_id": proposal["confirmation_id"],
    }


def _run_live(client: TestClient, transcript: _Transcript, message: str) -> Dict[str, Any]:
    """Submit one turn to the configured model and show the answer."""
    session = client.post("/api/v1/sessions", json={"genre": "fantasy"}).json()
    transcript.add("session created", {"session_id": session["session_id"], "genre": session["genre"]})

    turn = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": message})
    body = turn.json()
    transcript.add(
        "the agent answers",
        {
            "status": turn.status_code,
            "state": body["state"],
            "termination_reason": body.get("termination_reason"),
            "text": body["text"],
        },
    )
    trace = client.get(f"/api/v1/runs/{body['run_id']}/trace").json()
    tools = [
        {
            "name": result["name"],
            "ok": result["ok"],
            "elapsed_ms": round(result["elapsed_ms"], 3),
            "error_code": (result.get("error") or {}).get("code"),
        }
        for result in body.get("tool_results") or []
    ]
    transcript.add(
        "the run leaves a trace",
        {
            "steps": trace["step_count"],
            "state": trace["state"],
            "termination_reason": trace["termination_reason"],
            "events": len(trace["events"]),
            "tools": tools,
        },
    )
    return {
        "session_id": session["session_id"],
        "run_ids": [body["run_id"]],
        "world_version": session["world_version"],
        "termination_reason": body.get("termination_reason"),
        "tools": tools,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one complete agent session against the platform API.")
    parser.add_argument("--mode", choices=("scripted", "live"), default="scripted", help="scripted runs offline, live uses the configured model")
    parser.add_argument("--message", default="I enter the ruined hall", help="the message of the live turn")
    parser.add_argument("--genre", default="fantasy", help="the genre of the session")
    parser.add_argument(
        "--database-url",
        default="",
        help="the database to use; empty keeps the demo in memory. A database URL needs a migrated schema",
    )
    parser.add_argument("--out", default="", help="write the transcript as JSON to this path")
    args = parser.parse_args()

    if args.mode == "live":
        load_env_file()

    if args.mode == "live" and not os.getenv("OPENAI_API_KEY", "").strip():
        print("The live mode needs OPENAI_API_KEY; the scripted mode runs without it.")
        return 2

    model = _scripted_model() if args.mode == "scripted" else None
    app = create_app(model=model, database_url=args.database_url or None)
    if args.mode == "live" and not model_is_live(app.state.model):
        # The API falls back to the offline demo model when the provider
        # cannot be built.  A live run that quietly used it would claim
        # evidence it does not have, so the run stops here instead.
        print(
            "The live mode needs a reachable OpenAI-compatible provider. "
            "The API fell back to the offline demo model, which does not "
            "talk to one.  Check OPENAI_API_KEY, OPENAI_BASE_URL and OPENAI_MODEL."
        )
        return 2
    transcript = _Transcript()
    started = time.perf_counter()
    with TestClient(app) as client:
        if args.mode == "scripted":
            summary = _run_scripted(client, transcript)
        else:
            summary = _run_live(client, transcript, args.message)
        model_calls = len(model.calls) if model is not None else None

    summary["mode"] = args.mode
    summary["model_calls"] = model_calls
    summary["seconds"] = round(time.perf_counter() - started, 3)
    transcript.add("summary", summary)

    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"summary": summary, "steps": transcript.steps}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nThe transcript was written to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
