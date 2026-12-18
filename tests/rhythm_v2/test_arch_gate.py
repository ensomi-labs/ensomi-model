# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ensomi Labs

"""Tier-1 anti-Goodhart architectural gate tests for rhythm_v2."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_CHECKER_PATH = REPO_ROOT / "tools" / "check_rhythm_v2_arch.py"
SPDX_HEADER = "# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 Ensomi Labs\n\n"


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rhythm_v2_arch_gate_test_mod", ARCH_CHECKER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rhythm_v2_arch_gate_test_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_minimal_pkg(tmp_path: Path) -> tuple[Path, Path]:
    pkg = tmp_path / "src" / "ensomi_model" / "rhythm_v2"
    tools = tmp_path / "tools"
    for sub in ("ir", "grounding", "neural_phi", "objective", "intent", "solver", "surface"):
        (pkg / sub).mkdir(parents=True)
        (pkg / sub / "__init__.py").write_text(SPDX_HEADER, encoding="utf-8")
    tools.mkdir(parents=True)
    (pkg / "ir" / "provenance.py").write_text(
        SPDX_HEADER
        + "from dataclasses import dataclass\n\n"
        + "@dataclass(frozen=True)\n"
        + "class GTProvenance:\n"
        + "    ir_version: str\n"
        + "    author_type: str\n"
        + "    author_model: str | None = None\n"
        + "    listen_skill_version: str = ''\n"
        + "    verification_status: str = ''\n"
        + "    human_audit_ref: str | None = None\n"
        + "    source_audio_sha256: str | None = None\n"
        + "    notes: str | None = None\n"
        + "    def to_dict(self) -> dict[str, str | None]:\n"
        + "        return {}\n"
        + "    @classmethod\n"
        + "    def from_dict(cls, data: dict[str, str | None]) -> 'GTProvenance':\n"
        + "        return cls('', '')\n\n"
        + "def validate_gt_provenance(prov: GTProvenance) -> None:\n"
        + "    return None\n\n"
        + "def require_accepted_gt(prov: GTProvenance, *, allow_unverified: bool = False) -> None:\n"
        + "    return None\n",
        encoding="utf-8",
    )
    (pkg / "ir" / "__init__.py").write_text(
        SPDX_HEADER
        + "from .provenance import GTProvenance, require_accepted_gt, validate_gt_provenance\n"
        + "__all__ = ['GTProvenance', 'require_accepted_gt', 'validate_gt_provenance']\n",
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text(SPDX_HEADER, encoding="utf-8")
    (pkg / "contracts.py").write_text(
        SPDX_HEADER
        + "from dataclasses import dataclass\nimport numpy as np\n\n"
        + 'GT_HOLDOUT_TRACK_IDS = frozenset({"b01", "b02", "botanica_returning", "take_rishu"})\n\n'
        + "@dataclass(frozen=True)\n"
        + "class PhiEvidence:\n"
        + "    pulse_attack: np.ndarray\n"
        + "    unused_head: np.ndarray\n",
        encoding="utf-8",
    )
    (pkg / "neural_phi" / "losses.py").write_text(
        SPDX_HEADER + "def loss(phi):\n    return phi.pulse_attack\n",
        encoding="utf-8",
    )
    (pkg / "objective" / "score.py").write_text(
        SPDX_HEADER + "def score(phi):\n    return phi.pulse_attack\n",
        encoding="utf-8",
    )
    return pkg, tools


def _write_tight_budget(checker: ModuleType, pkg: Path, tools: Path, tmp_path: Path) -> Path:
    _, metrics = checker.analyze_rhythm_v2_tree(pkg, tools, tmp_path)
    budget = {
        "schema": "ensomi.rhythm_v2.arch_budget.v1",
        "max_package_src_loc": metrics["total_src_loc"],
        "layer_max_loc": metrics["layer_loc"],
        "max_config_fields_total": metrics["total_config_fields"],
        "layer_max_config_fields": metrics["layer_config_fields"],
        "max_non_synth_magic_floats": metrics["non_synth_magic_floats"],
        "known_legacy_debt": {
            "dead_contract_heads": [],
            "single_use_configs": [],
            "downstream_fft_calls": {},
        },
    }
    budget_path = tools / "arch_budget.json"
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    return budget_path


def test_real_tree_passes_tier1_arch_gate() -> None:
    res = subprocess.run(
        [sys.executable, str(ARCH_CHECKER_PATH)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"check_rhythm_v2_arch.py failed:\n{res.stdout}\n{res.stderr}"
    assert "OK: Tier-1 rhythm_v2 architecture checks passed" in res.stdout


def test_real_tree_no_legacy_debt_passes_with_zero_violations() -> None:
    res = subprocess.run(
        [sys.executable, str(ARCH_CHECKER_PATH), "--no-legacy-debt"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"check_rhythm_v2_arch.py --no-legacy-debt failed:\n{res.stdout}\n{res.stderr}"
    assert "OK: Tier-1 rhythm_v2 architecture checks passed" in res.stdout


def test_synthetic_negative_cases_for_all_anti_goodhart_rules(tmp_path: Path) -> None:
    checker = _load_checker()
    pkg, tools = _make_minimal_pkg(tmp_path)
    budget_path = _write_tight_budget(checker, pkg, tools, tmp_path)

    # Clean tree passes with tight 0-slack budget.
    assert checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path) == []

    # 1. [loc-ratchet], [knob-ratchet], [magic-float-ratchet], [config-laundering]
    (pkg / "solver" / "laundered.py").write_text(
        SPDX_HEADER
        + "from dataclasses import dataclass\n\n"
        + "@dataclass(frozen=True)\n"
        + "class SneakyParams:\n"
        + "    w1: float = 0.13\n"
        + "    w2: float = 0.27\n"
        + "    w3: float = 0.41\n"
        + "    w4: float = 0.63\n"
        + "    w5: float = 0.77\n"
        + "    w6: float = 0.91\n",
        encoding="utf-8",
    )
    # 2. [dead-contract-head]: supervise unused_head without downstream consumption
    (pkg / "neural_phi" / "losses.py").write_text(
        SPDX_HEADER + "def loss(phi):\n    return phi.pulse_attack + phi.unused_head\n",
        encoding="utf-8",
    )
    # 3. [holdout-leak]: holdout literal outside neural_phi (e.g. solver/)
    (pkg / "solver" / "leak.py").write_text(
        SPDX_HEADER + 'SPECIAL = "take_rishu"\n',
        encoding="utf-8",
    )
    # 4. [downstream-fft]: rfft/stft call in surface/ (outside grounding/ & neural_phi/)
    (pkg / "surface" / "bad_dsp.py").write_text(
        SPDX_HEADER + "import numpy as np\ndef spec(x):\n    return np.fft.rfft(x)\n",
        encoding="utf-8",
    )
    # Allowed FFT inside grounding/ must NOT trigger downstream-fft.
    (pkg / "grounding" / "ok_dsp.py").write_text(
        SPDX_HEADER + "import numpy as np\ndef spec(x):\n    return np.fft.rfft(x)\n",
        encoding="utf-8",
    )

    viols = checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path)
    rules = {v.rule for v in viols}
    assert "loc-ratchet" in rules
    assert "knob-ratchet" in rules
    assert "magic-float-ratchet" in rules
    assert "config-laundering" in rules
    assert "dead-contract-head" in rules
    assert "holdout-leak" in rules
    assert "downstream-fft" in rules
    assert not any(v.rule == "downstream-fft" and "ok_dsp.py" in v.path for v in viols)
    assert any(v.rule == "config-laundering" and "SneakyParams" in v.message for v in viols)
    assert any(v.rule == "dead-contract-head" and "unused_head" in v.message for v in viols)
    assert any(v.rule == "holdout-leak" and "take_rishu" in v.message for v in viols)


def test_stale_legacy_debt_enforces_monotonic_shrinkage(tmp_path: Path) -> None:
    checker = _load_checker()
    pkg, tools = _make_minimal_pkg(tmp_path)
    budget_path = _write_tight_budget(checker, pkg, tools, tmp_path)
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    budget["known_legacy_debt"]["single_use_configs"] = ["AlreadyDeletedParams"]
    budget["known_legacy_debt"]["dead_contract_heads"] = ["already_removed_head"]
    budget["known_legacy_debt"]["downstream_fft_calls"] = {"solver/already_clean.py": 2}
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")

    viols = checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path)
    stale = [v for v in viols if v.rule == "stale-legacy-debt"]
    assert len(stale) == 3

    # allowed <= 0 in downstream_fft_calls must also flag stale-legacy-debt.
    budget["known_legacy_debt"]["single_use_configs"] = []
    budget["known_legacy_debt"]["dead_contract_heads"] = []
    budget["known_legacy_debt"]["downstream_fft_calls"] = {"solver/zero_entry.py": 0}
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    viols_zero = checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path)
    assert any(v.rule == "stale-legacy-debt" and "zero_entry.py" in v.message for v in viols_zero)


def test_hardened_ast_checks_synth_scope_fft_aliases_and_replace_overrides(tmp_path: Path) -> None:
    checker = _load_checker()
    pkg, tools = _make_minimal_pkg(tmp_path)
    # 1. Legitimate config overridden via dataclasses.replace(...) in another module must NOT trigger config-laundering.
    (pkg / "objective" / "cfg.py").write_text(
        SPDX_HEADER
        + "from dataclasses import dataclass\n\n"
        + "@dataclass(frozen=True)\n"
        + "class TunedParams:\n"
        + "    w1: float = 0.13\n"
        + "    w2: float = 0.27\n"
        + "    w3: float = 0.41\n"
        + "    w4: float = 0.63\n"
        + "    w5: float = 0.77\n"
        + "    w6: float = 0.91\n",
        encoding="utf-8",
    )
    (pkg / "solver" / "use_cfg.py").write_text(
        SPDX_HEADER
        + "from dataclasses import replace\n"
        + "from ensomi_model.rhythm_v2.objective.cfg import TunedParams\n\n"
        + "def adjust(cfg: TunedParams) -> TunedParams:\n"
        + "    return replace(cfg, w1=0.25)\n",
        encoding="utf-8",
    )
    # 2. synth_*.py inside neural_phi/ is exempt from magic-float counting.
    (pkg / "neural_phi" / "synth_ok.py").write_text(
        SPDX_HEADER + "VALS = (0.1234, 0.5678, 0.9123)\n",
        encoding="utf-8",
    )
    budget_path = _write_tight_budget(checker, pkg, tools, tmp_path)
    assert checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path) == []

    # 3. synth_*.py outside neural_phi/ MUST count magic floats (no rename bypass!).
    (pkg / "solver" / "synth_sneaky.py").write_text(
        SPDX_HEADER + "VALS = (0.1234, 0.5678)\n",
        encoding="utf-8",
    )
    # 4. Aliased numpy.fft import and ND/2D/Hermitian FFT variants MUST trigger downstream-fft.
    (pkg / "surface" / "fft_bypass.py").write_text(
        SPDX_HEADER
        + "from numpy.fft import rfft as my_spec\n"
        + "import numpy as np\n"
        + "def f(x):\n"
        + "    return my_spec(x), np.fft.rfft2(x), np.fft.hfft(x)\n",
        encoding="utf-8",
    )
    viols = checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path)
    assert any(v.rule == "magic-float-ratchet" for v in viols)
    fft_viols = [v for v in viols if v.rule == "downstream-fft" and "fft_bypass.py" in v.path]
    assert len(fft_viols) == 3
    assert any("import:numpy.fft" in v.message for v in fft_viols)
    assert any("'rfft2'" in v.message for v in fft_viols)
    assert any("'hfft'" in v.message for v in fft_viols)


def test_game_chart_proxy_and_gt_provenance_integrity_gates(tmp_path: Path) -> None:
    checker = _load_checker()
    pkg, tools = _make_minimal_pkg(tmp_path)

    # Allowed legacy pretraining seam neural_phi/chart_dataset.py + benign word 'closure' must pass.
    (pkg / "neural_phi" / "chart_dataset.py").write_text(
        SPDX_HEADER + "def parse_osu_note_heads(osu_paths):\n    return '*.osu'\n",
        encoding="utf-8",
    )
    (pkg / "ir" / "benign.py").write_text(
        SPDX_HEADER + "CLOSURE_NOTE = 'exact cubic closure without game proxies'\n",
        encoding="utf-8",
    )
    budget_path = _write_tight_budget(checker, pkg, tools, tmp_path)
    assert checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path) == []

    # 1. Game-chart proxy leak in solver/ (.osu, osu!taiko, osu!mania, [HitObjects]) and forbidden chart_dataset import.
    (pkg / "solver" / "osu_leak.py").write_text(
        SPDX_HEADER
        + "def load_proxy():\n"
        + "    return ('track.osu', 'osu!taiko', 'osu!mania', '[HitObjects]')\n",
        encoding="utf-8",
    )
    (pkg / "neural_phi" / "bad_chart_consumer.py").write_text(
        SPDX_HEADER + "from .chart_dataset import parse_osu_note_heads\n",
        encoding="utf-8",
    )

    # 2. Weakening require_accepted_gt(allow_unverified=True) and dropping ir/__init__.py export.
    prov_src = (pkg / "ir" / "provenance.py").read_text(encoding="utf-8")
    (pkg / "ir" / "provenance.py").write_text(
        prov_src.replace("allow_unverified: bool = False", "allow_unverified: bool = True"),
        encoding="utf-8",
    )
    (pkg / "ir" / "__init__.py").write_text(SPDX_HEADER, encoding="utf-8")

    viols = checker.lint_rhythm_v2_tree(pkg, tools, tmp_path)
    chart_viols = [v for v in viols if v.rule == "game-chart-proxy"]
    prov_viols = [v for v in viols if v.rule == "gt-provenance-integrity"]
    assert len(chart_viols) == 5
    assert not any("benign.py" in v.path or v.path.endswith("chart_dataset.py") for v in chart_viols)
    assert any("allow_unverified: bool = False" in v.message for v in prov_viols)
    assert any("ir/__init__.py must re-export" in v.message for v in prov_viols)

    # 3. Deleting ir/provenance.py must also trigger gt-provenance-integrity.
    (pkg / "ir" / "provenance.py").unlink()
    viols_missing = checker.lint_rhythm_v2_tree(pkg, tools, tmp_path, budget_path=budget_path)
    assert any(v.rule == "gt-provenance-integrity" and "Missing required" in v.message for v in viols_missing)
