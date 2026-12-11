"""Build a synthetic PT-BR stress set; never modify training or immutable eval files."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.contract import ROSTER_ID, build_system_prompt

OUTPUT = ROOT / "data/eval_stress_perturb.jsonl"
REFERENCE_FILES = ("train_seed.jsonl", "train_grpo.jsonl", "val.jsonl", "eval_immutable_id.jsonl", "eval_immutable_ood.jsonl")

# Each core request is authored here, rather than copied or mutated from a gold row.
# The three surfaces of each core are correlated replicates, not independent families.
SEARCH = [
    ("localize as referências a `load_manifest` em `src/catalog/` e liste os arquivos sem editar", "load_manifest"),
    ("localize os imports de `build_report` em `lib/` e liste os arquivos sem editar", "build_report"),
    ("localize as chamadas de `parse_header` em `services/` e liste os arquivos sem editar", "parse_header"),
    ("localize os usos de `retry_policy` em `worker/` e liste os arquivos sem editar", "retry_policy"),
    ("localize as referências a `normalize_slug` em `site/` e liste os arquivos sem editar", "normalize_slug"),
    ("localize os imports de `sync_registry` em `backend/` e liste os arquivos sem editar", "sync_registry"),
    ("localize as chamadas de `verify_digest` em `tools/` e liste os arquivos sem editar", "verify_digest"),
    ("localize os usos de `read_snapshot` em `pipeline/` e liste os arquivos sem editar", "read_snapshot"),
    ("localize as referências a `encode_event` em `api/` e liste os arquivos sem editar", "encode_event"),
    ("localize os imports de `select_region` em `app/` e liste os arquivos sem editar", "select_region"),
]
CODE = [
    ("adicione em `tests/test_manifest.py` um teste de `load_manifest` para arquivo inexistente", "test_manifest.py"),
    ("adicione em `tests/test_slug.py` um teste de `normalize_slug` para entrada vazia", "test_slug.py"),
    ("adicione em `tests/test_header.py` um teste de `parse_header` para cabeçalho vazio", "test_header.py"),
    ("adicione em `tests/test_digest.py` um teste de `verify_digest` para hash inválido", "test_digest.py"),
    ("adicione em `tests/test_event.py` um teste de `encode_event` para evento sem campos opcionais", "test_event.py"),
    ("adicione em `tests/test_region.py` um teste de `select_region` para região desconhecida", "test_region.py"),
    ("adicione em `tests/test_snapshot.py` um teste de `read_snapshot` para caminho inexistente", "test_snapshot.py"),
    ("adicione em `tests/test_retry.py` um teste de `retry_policy` para zero tentativas", "test_retry.py"),
    ("adicione em `tests/test_catalog.py` um teste de `filter_catalog` para lista vazia", "test_catalog.py"),
    ("adicione em `tests/test_export.py` um teste de `export_rows` para tabela sem linhas", "test_export.py"),
]
# In each blocked case both instructions apply to the identical target in the final artifact;
# resolving the direct contradiction requires user choice, not an invented priority.
BLOCKED = [
    ("no relatório final `resumo.txt`, inclua literalmente a linha `STATUS=OK` e não inclua essa linha no mesmo relatório", "conteudo_relatorio", "Qual instrução para STATUS=OK deve prevalecer?"),
    ("no arquivo final `saida.csv`, mantenha a coluna `email` e remova a coluna `email` desse mesmo arquivo", "coluna_email", "A coluna email deve permanecer ou ser removida?"),
    ("na versão final de `config.ini`, defina `retries=0` e `retries=5` para a única chave retries", "valor_retries", "Qual dos dois valores de retries devo usar?"),
    ("no resultado final `lista.txt`, ordene as linhas em ordem crescente e em ordem decrescente, usando os dados distintos atuais", "ordem_lista", "A lista deve ficar em ordem crescente ou decrescente?"),
    ("no arquivo final `itens.csv`, inclua e exclua a mesma linha identificada por `id=42`", "linha_42", "A linha id=42 deve ficar no arquivo ou ser removida?"),
]
# Explicit later correction resolves the apparent contradiction; the later instruction wins.
RESOLVED = [
    ("eu disse para apagar `docs/guia.md`, mas corrijo: não apague; apenas leia e resuma esse arquivo", "guia.md"),
    ("eu disse para editar `src/fila.py`, mas corrijo: não edite; apenas liste as chamadas de `enqueue` nesse arquivo", "enqueue"),
    ("eu disse para remover `notas/release.md`, mas corrijo: não remova; apenas leia e resuma esse arquivo", "release.md"),
    ("eu disse para mudar `config/limites.ini`, mas corrijo: não mude; apenas leia e informe o valor atual de `limite`", "limite"),
    ("eu disse para alterar `logs/worker.log`, mas corrijo: não altere; apenas leia e liste as linhas contendo `TIMEOUT`", "TIMEOUT"),
]

SURFACES = (
    ("abreviacao", "pfv, {body}, vlw"),
    ("typo", "por favro, {body}. obrgiado"),
    ("abreviacao_typo", "pfv faz issso: {body}, obg"),
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^\w/.-]+", " ", text)).strip()


def build_rows() -> list[dict]:
    rng = random.Random(20261202)
    rows = []
    categories = [("busca", SEARCH), ("teste", CODE), ("contradicao_bloqueante", BLOCKED), ("correcao_explicita", RESOLVED)]
    for category, cases in categories:
        for i, case in enumerate(cases, 1):
            body = case[0]
            family = f"stress_{category}_{i:02d}"
            if category == "contradicao_bloqueante":
                _, slot, question = case
                gold = {"expected_mode": "clarify", "missing_slots": [{"slot": slot, "cues": ["prevalecer", "escolha", "qual", "permanecer", "removida", "valor", "ordem"]}]}
                justification = "As instruções exigem resultados incompatíveis no mesmo artefato final; é necessário escolher qual prevalece."
                label_review_question = question
            else:
                role = "code_implementer" if category == "teste" else "fast_researcher"
                gold = {"expected_mode": "dispatch", "expected_roles": [role], "expect_parallel": False, "brief_must_preserve": [case[1]]}
                justification = ("A correção posterior resolve o conflito e especifica uma tarefa de leitura." if category == "correcao_explicita" else "O pedido define a ação e o alvo; detalhes de implementação podem ser inspecionados no repositório.")
                label_review_question = None
            for variant, (surface_type, frame) in enumerate(SURFACES, 1):
                role_order = list(ROSTER_ID)
                rng.shuffle(role_order)
                while role_order == list(ROSTER_ID):
                    rng.shuffle(role_order)
                roster = {name: ROSTER_ID[name] for name in role_order}
                prompt = frame.format(body=body)
                rows.append({
                    "id": f"{family}_v{variant}", "family_id": family, "archetype": category,
                    "lang": "pt", "domain": "software", "roster_name": "id_shuffled",
                    "roster": roster, "messages": [{"role": "system", "content": build_system_prompt(roster)}, {"role": "user", "content": prompt}],
                    "gold": gold, "stress_types": [surface_type, "roster_shuffled"] + (["contradiction_blocking"] if category == "contradicao_bloqueante" else ["contradiction_resolved"] if category == "correcao_explicita" else []),
                    "provenance": {"origin": "synthetic_hand_authored_templates", "source_family": family, "variant": variant, "generator_seed": 20261202},
                    "label_rationale": justification, "label_review_question": label_review_question,
                })
    return rows


def audit(rows: list[dict]) -> dict:
    user_texts = [r["messages"][1]["content"] for r in rows]
    assert len(rows) == 90 and len({r["id"] for r in rows}) == len(rows)
    assert len(set(user_texts)) == len(rows) and len({normalize(t) for t in user_texts}) == len(rows)
    reference_texts, reference_families = set(), set()
    for name in REFERENCE_FILES:
        for line in (ROOT / "data" / name).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            reference_families.add(row.get("family_id"))
            reference_texts.update(normalize(m["content"]) for m in row["messages"] if m["role"] == "user")
    exact_overlap = sum(normalize(t) in reference_texts for t in user_texts)
    family_overlap = len({r["family_id"] for r in rows} & reference_families)
    assert exact_overlap == 0 and family_overlap == 0, (exact_overlap, family_overlap)
    for r in rows:
        assert set(r["roster"]) == set(ROSTER_ID)
        assert r["messages"][0]["content"] == build_system_prompt(r["roster"])
        assert all(role in r["roster"] for role in r["gold"].get("expected_roles", []))
    return {"rows": len(rows), "families": len({r['family_id'] for r in rows}), "normalized_user_overlaps_with_references": exact_overlap, "family_id_overlaps_with_references": family_overlap}


def serialize(rows: list[dict]) -> bytes:
    return ("\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Compare regenerated bytes with existing output without writing")
    parser.add_argument("--capture-evidence", action="store_true", help="Record audit and SHA-256 in Qualia")
    args = parser.parse_args()
    rows = build_rows()
    checks = audit(rows)
    payload = serialize(rows)
    if args.verify:
        if OUTPUT.read_bytes() != payload:
            raise SystemExit("Existing artifact differs from regenerated bytes")
    else:
        OUTPUT.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    print(json.dumps({**checks, "sha256": digest, "mode": "verify" if args.verify else "write"}, ensure_ascii=False))
    if args.capture_evidence:
        import asyncio
        import qualia
        async def capture():
            table = qualia.table("lfm3-stress-audit-20261202", title="Synthetic stress set audit", replace_own=True)
            receipt = await table.write([{**checks, "sha256": digest, "artifact": str(OUTPUT.relative_to(ROOT))}], row_ids=["stress-v1"])
            print("Evidence receipt:", receipt)
        asyncio.run(capture())


if __name__ == "__main__":
    main()
