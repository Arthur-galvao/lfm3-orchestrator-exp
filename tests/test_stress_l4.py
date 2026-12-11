"""CPU-only checks for synthetic stress data and per-item roster scoring."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from unittest import TestCase

from scripts.build_stress_l4 import REFERENCE_FILES, ROOT, audit, build_rows, serialize
from scripts.score_stress_l4 import score_rows
from src.contract import ROSTER_ID, build_system_prompt


def test_determinism_and_reference_hygiene():
    protected = [ROOT / "data" / name for name in REFERENCE_FILES] + [ROOT / "src/rewards.py", ROOT / "results.tsv"]
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    first = build_rows()
    assert serialize(first) == serialize(build_rows())
    checks = audit(first)
    assert checks["rows"] == 90 and checks["families"] == 30
    assert checks["normalized_user_overlaps_with_references"] == 0
    assert checks["family_id_overlaps_with_references"] == 0
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}


def test_strata_and_label_rationale():
    rows = build_rows()
    assert Counter(r["gold"]["expected_mode"] for r in rows) == {"dispatch": 75, "clarify": 15}
    assert Counter(r["archetype"] for r in rows) == {"busca": 30, "teste": 30, "contradicao_bloqueante": 15, "correcao_explicita": 15}
    for r in rows:
        assert r["label_rationale"] and r["provenance"]["origin"] == "synthetic_hand_authored_templates"
        assert r["stress_types"] and len(r["roster"]) == 4
        assert list(r["roster"]) != list(ROSTER_ID)
        if r["archetype"] == "contradicao_bloqueante":
            assert r["gold"]["expected_mode"] == "clarify" and r["label_review_question"]
        if r["archetype"] == "correcao_explicita":
            assert r["gold"]["expected_mode"] == "dispatch" and "corrijo" in r["messages"][1]["content"]


def test_score_uses_actual_item_roster():
    row = build_rows()[0]
    new_roster = {"novo_leitor": row["roster"]["fast_researcher"]}
    row["roster"] = new_roster
    row["messages"][0]["content"] = build_system_prompt(new_roster)
    row["gold"]["expected_roles"] = ["novo_leitor"]
    answer = {"mode": "dispatch", "structured_brief": {"goal": "Listar referências", "scope": "src/catalog/", "constraints": ["sem editar"], "done_criteria": "Lista de load_manifest"},
              "plan": [{"step_id": 1, "task": "Localizar referências", "agent_role": "novo_leitor", "parallel_group": 1, "depends_on": [], "reason": "Leitura"}]}
    output = score_rows([row], [{"id": row["id"], "raw_text": json.dumps(answer)}])
    assert output[0]["format_valid"] == 1.0 and output[0]["mode_correct"] == 1.0
    assert output[0]["composite"] == 1.0
    row["messages"][0]["content"] = "prompt errado"
    with TestCase().assertRaisesRegex(ValueError, "Prompt/roster mismatch"):
        score_rows([row], [{"id": row["id"], "raw_text": json.dumps(answer)}])


def test_missing_and_duplicate_predictions_fail():
    row = build_rows()[0]
    with TestCase().assertRaisesRegex(ValueError, "match the entire dataset"):
        score_rows([row], [])
    with TestCase().assertRaisesRegex(ValueError, "Duplicate IDs"):
        score_rows([row], [{"id": row["id"], "raw_text": "{}"}] * 2)


def test_cli_consumes_artifact():
    rows = build_rows()
    with tempfile.TemporaryDirectory() as tmp:
        predictions = Path(tmp) / "predictions.jsonl"
        output = Path(tmp) / "scores.jsonl"
        predictions.write_text("".join(json.dumps({"id": r["id"], "raw_text": "{}"}) + "\n" for r in rows), encoding="utf-8")
        process = subprocess.run([sys.executable, str(ROOT / "scripts/score_stress_l4.py"), "--predictions", str(predictions), "--output", str(output)], capture_output=True, text=True, check=True)
        summary = json.loads(process.stdout)
        assert summary["n"] == len(rows)
        assert summary["data_sha256"] == hashlib.sha256((ROOT / "data/eval_stress_perturb.jsonl").read_bytes()).hexdigest()
        assert len(output.read_text(encoding="utf-8").splitlines()) == len(rows)
        failure = subprocess.run([sys.executable, str(ROOT / "scripts/score_stress_l4.py"), "--predictions", str(predictions), "--output", str(output)], capture_output=True, text=True)
        assert failure.returncode != 0


if __name__ == "__main__":
    for check in (test_determinism_and_reference_hygiene, test_strata_and_label_rationale,
                  test_score_uses_actual_item_roster, test_missing_and_duplicate_predictions_fail,
                  test_cli_consumes_artifact):
        check()
        print(f"PASS {check.__name__}")
