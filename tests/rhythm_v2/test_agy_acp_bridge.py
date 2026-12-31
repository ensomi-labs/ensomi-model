# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Subprocess protocol tests for tools/agy_acp_bridge.mjs and tools/run_alint_diff.sh."""

from __future__ import annotations

import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BRIDGE_PATH = REPO_ROOT / "tools" / "agy_acp_bridge.mjs"
DIFF_RUNNER_PATH = REPO_ROOT / "tools" / "run_alint_diff.sh"

FAKE_AGY_JS = """#!/usr/bin/env node
import fs from 'node:fs'
import readline from 'node:readline'

const logPath = process.env.FAKE_AGY_LOG
const record = (entry) => fs.appendFileSync(logPath, JSON.stringify(entry) + '\\n')
record({ kind: 'spawn', argv: process.argv.slice(2), relayRole: process.env.RELAY_ROLE ?? null })

let modelValue = 'default-model'
let thoughtValue = 'low'
let pendingPromptId = null
const permOutcomes = {}
const send = (obj) => process.stdout.write(JSON.stringify(obj) + '\\n')

readline.createInterface({ input: process.stdin, crlfDelay: Infinity }).on('line', (line) => {
  if (!line.trim()) return
  const msg = JSON.parse(line)
  record({ kind: 'recv', msg })
  if (msg.method === 'session/new') {
    send({ jsonrpc: '2.0', id: msg.id, result: { sessionId: 'sess-1', configOptions: [] } })
  } else if (msg.method === 'session/set_config_option') {
    if (msg.params.configId === 'model') {
      modelValue = msg.params.value
      thoughtValue = 'low'
    } else if (msg.params.configId === 'thought_level') {
      thoughtValue = msg.params.value
    }
    send({
      jsonrpc: '2.0',
      id: msg.id,
      result: {
        configOptions: [
          { id: 'model', currentValue: modelValue },
          { id: 'thought_level', currentValue: thoughtValue },
        ],
      },
    })
  } else if (msg.method === 'session/prompt') {
    const scenario = msg.params?.scenario
    if (scenario === 'malformed_empty') {
      send({ jsonrpc: '2.0', id: msg.id })
      return
    }
    if (scenario === 'malformed_both') {
      send({ jsonrpc: '2.0', id: msg.id, result: {}, error: null })
      return
    }
    if (scenario === 'malformed_error_obj') {
      send({ jsonrpc: '2.0', id: msg.id, error: {} })
      return
    }
    if (scenario === 'malformed_version') {
      send({ jsonrpc: '1.0', id: msg.id, result: {} })
      return
    }
    if (scenario === 'malformed_method_null') {
      send({ jsonrpc: '1.0', id: msg.id, method: null, result: {} })
      return
    }
    if (scenario === 'malformed_perm_v1') {
      send({
        jsonrpc: '1.0',
        id: 'perm-v1',
        method: 'session/request_permission',
        params: {
          sessionId: 'sess-1',
          toolCall: { name: 'call_mcp_tool', args: { ServerName: 'alint-report' } },
          options: [{ optionId: 'allow-once', kind: 'allow_once', name: 'Allow once' }],
        },
      })
      return
    }
    pendingPromptId = msg.id
    const options = [
      { optionId: 'allow-once', kind: 'allow_once', name: 'Allow once' },
      { optionId: 'reject-once', kind: 'reject_once', name: 'Reject once' },
    ]
    for (const [id, toolCall] of [
      ['perm-mcp-ok', { name: 'call_mcp_tool', args: { ServerName: 'alint-report' } }],
      ['perm-shell', { name: 'run_command', args: { CommandLine: 'id' } }],
      ['perm-unregistered-mcp', { name: 'call_mcp_tool', args: { ServerName: 'rogue-mcp' } }],
    ]) {
      send({
        jsonrpc: '2.0',
        id,
        method: 'session/request_permission',
        params: { sessionId: 'sess-1', toolCall, options },
      })
    }
  } else if (msg.id && String(msg.id).startsWith('perm-')) {
    permOutcomes[msg.id] = msg.result?.outcome?.outcome ?? null
    if (Object.keys(permOutcomes).length === 3 && pendingPromptId !== null) {
      send({ jsonrpc: '2.0', id: pendingPromptId, result: { permOutcomes } })
      pendingPromptId = null
    }
  }
})
"""


def _spawn_bridge_with_fake_agy(tmp_path: Path) -> tuple[subprocess.Popen[str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    agy_bin = bin_dir / "agy"
    agy_bin.write_text(FAKE_AGY_JS, encoding="utf-8")
    agy_bin.chmod(0o755)
    log_path = tmp_path / "agy.jsonl"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_AGY_LOG": str(log_path)}
    proc = subprocess.Popen(
        ["node", str(BRIDGE_PATH), "--model", "gemini-4-neon", "--thought-level", "medium"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    return proc, log_path


def _send_jsonrpc(proc: subprocess.Popen[str], payload: dict[str, Any]) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()


def _read_jsonrpc(proc: subprocess.Popen[str], timeout_s: float = 5.0) -> dict[str, Any]:
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    buf = bytearray()
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out after {timeout_s}s waiting for bridge response")
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            raise TimeoutError(f"timed out after {timeout_s}s waiting for bridge response")
        chunk = os.read(fd, 1)
        if not chunk:
            assert buf, "bridge stdout closed unexpectedly"
            break
        buf.extend(chunk)
        if chunk == b"\n":
            break
    return json.loads(buf.decode("utf-8"))


def test_bridge_sandbox_flags_sequential_pinning_and_permission_mediation(tmp_path: Path) -> None:
    proc, log_path = _spawn_bridge_with_fake_agy(tmp_path)
    assert proc.stdin is not None
    try:
        _send_jsonrpc(
            proc,
            {"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"mcpServers": [{"name": "alint-report"}]}},
        )
        session_resp = _read_jsonrpc(proc)
        assert session_resp["id"] == 1
        assert session_resp["result"]["configOptions"] == [
            {"id": "model", "currentValue": "gemini-4-neon"},
            {"id": "thought_level", "currentValue": "medium"},
        ]

        _send_jsonrpc(
            proc,
            {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": "sess-1", "scenario": "permissions"}},
        )
        forwarded_perm = _read_jsonrpc(proc)
        assert forwarded_perm["id"] == "perm-mcp-ok"
        assert forwarded_perm["params"]["_meta"]["is_mcp_tool_approval"] is True
        allow_opt = next(opt for opt in forwarded_perm["params"]["options"] if opt["kind"] == "allow_once")

        _send_jsonrpc(
            proc,
            {"jsonrpc": "2.0", "id": "perm-mcp-ok", "result": {"outcome": {"outcome": "selected", "optionId": allow_opt["optionId"]}}},
        )
        prompt_resp = _read_jsonrpc(proc)
        assert prompt_resp["id"] == 2
        assert prompt_resp["result"]["permOutcomes"] == {
            "perm-mcp-ok": "selected",
            "perm-shell": "cancelled",
            "perm-unregistered-mcp": "cancelled",
        }
        proc.stdin.close()
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert events[0] == {
        "kind": "spawn",
        "argv": ["acp", "--sandbox", "--include-default-customizations=false"],
        "relayRole": "subagent",
    }
    pin_calls = [
        (ev["msg"]["params"]["configId"], ev["msg"]["params"]["value"])
        for ev in events
        if ev["kind"] == "recv" and ev["msg"].get("method") == "session/set_config_option"
    ]
    assert pin_calls == [("model", "gemini-4-neon"), ("thought_level", "medium")]


@pytest.mark.parametrize(
    "scenario",
    [
        "malformed_empty",
        "malformed_both",
        "malformed_error_obj",
        "malformed_version",
        "malformed_method_null",
        "malformed_perm_v1",
    ],
)
def test_bridge_fails_closed_on_malformed_child_jsonrpc_response(tmp_path: Path, scenario: str) -> None:
    proc, _ = _spawn_bridge_with_fake_agy(tmp_path)
    assert proc.stdin is not None
    try:
        _send_jsonrpc(
            proc,
            {"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"mcpServers": [{"name": "alint-report"}]}},
        )
        assert _read_jsonrpc(proc)["id"] == 1
        _send_jsonrpc(
            proc,
            {"jsonrpc": "2.0", "id": 2, "method": "session/prompt", "params": {"sessionId": "sess-1", "scenario": scenario}},
        )
        err_resp = _read_jsonrpc(proc)
        assert err_resp["id"] == 2
        assert err_resp["error"]["code"] == -32001
        assert proc.wait(timeout=5) != 0
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.skipif(shutil.which("git") is None, reason="git required")
def test_run_alint_diff_flags_passthrough_and_fail_closed_discovery(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    shutil.copy2(DIFF_RUNNER_PATH, repo / "tools" / "run_alint_diff.sh")
    (repo / "src" / "ensomi_model" / "rhythm_v2" / "solver").mkdir(parents=True)
    (repo / "README.md").write_text("seed\n", encoding="utf-8")

    for cmd in (["init", "-q"], ["config", "user.email", "t@ensomi.ai"], ["config", "user.name", "T"], ["add", "README.md"], ["commit", "-qm", "init"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pnpm_log = tmp_path / "pnpm_args.json"
    pnpm_stub = bin_dir / "pnpm"
    pnpm_stub.write_text(
        "#!/usr/bin/env python3\nimport json, os, sys\n"
        "open(os.environ['PNPM_LOG'], 'w', encoding='utf-8').write(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    pnpm_stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "ALINT_BASE_REF": "HEAD", "PNPM_LOG": str(pnpm_log)}

    # Clean repo with known diff-compatible flag skips cleanly.
    clean_res = subprocess.run(["bash", str(repo / "tools" / "run_alint_diff.sh"), "--no-cache"], cwd=repo, env=env, capture_output=True, text=True, check=True)
    assert "skipping Tier-3 alint" in clean_res.stdout and not pnpm_log.exists()

    # Unknown flag passes straight through to alint instead of silently skipping on clean repo.
    subprocess.run(["bash", str(repo / "tools" / "run_alint_diff.sh"), "--bogus-flag"], cwd=repo, env=env, check=True)
    assert json.loads(pnpm_log.read_text(encoding="utf-8")) == ["exec", "alint", "--bogus-flag"]
    pnpm_log.unlink()

    # Corrupted GIT_INDEX_FILE must fail closed (non-zero), never silently skip with exit 0.
    bad_idx = subprocess.run(
        ["bash", str(repo / "tools" / "run_alint_diff.sh"), "--no-cache"],
        cwd=repo,
        env={**env, "GIT_INDEX_FILE": "/dev/null"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_idx.returncode != 0
    assert not pnpm_log.exists()

    # Changed rhythm_v2 file (including quote char in name) vs outside file.
    changed_py = 'src/ensomi_model/rhythm_v2/solver/sample"1.py'
    (repo / changed_py).write_text("x = 1\n", encoding="utf-8")
    (repo / "outside.py").write_text("y = 2\n", encoding="utf-8")

    # --dirty must pass through directly WITHOUT appending discovered paths.
    subprocess.run(["bash", str(repo / "tools" / "run_alint_diff.sh"), "--dirty"], cwd=repo, env=env, check=True)
    assert json.loads(pnpm_log.read_text(encoding="utf-8")) == ["exec", "alint", "--dirty"]

    subprocess.run(["bash", str(repo / "tools" / "run_alint_diff.sh"), "--no-cache", "--rule", "research/*"], cwd=repo, env=env, check=True)
    assert json.loads(pnpm_log.read_text(encoding="utf-8")) == ["exec", "alint", "--no-cache", "--rule", "research/*", changed_py]

    subprocess.run(["bash", str(repo / "tools" / "run_alint_diff.sh"), "--no-cache", "outside.py"], cwd=repo, env=env, check=True)
    assert json.loads(pnpm_log.read_text(encoding="utf-8")) == ["exec", "alint", "--no-cache", "outside.py"]
