"""OpenAI-compatible client for Inkling-2-Mini (llama-server) as Teacher & X/Y/Z Judge.

Uses only Python stdlib so it works cleanly in any environment without extra packages.
Provides:
  - LlamaServerClient: chat completions against local llama-server (Inkling-2-Mini GSQ-RCO)
  - judge_xyz(): scores orchestrator outputs on 3 axes (X, Y, Z) in [0, 10]
  - hybrid_fitness(): 55% immutable deterministic reward + 45% Inkling-2-Mini X/Y/Z judge,
    with an anti-reward-hacking gate (invalid JSON or wrong action caps judge to 0).
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

from src.contract import ROSTER_ID, ROSTER_OOD, parse_model_output
from src.rewards import grpo_reward_value, score_prediction


def resolve_roster(roster_name: str) -> dict[str, dict[str, Any]]:
    return ROSTER_OOD if roster_name == "ood" else ROSTER_ID


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning block if present."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from a model completion."""
    cleaned = strip_thinking(text)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: find balanced {...} candidates from the end
    matches = list(re.finditer(r"\{[^{}]*\}", cleaned, flags=re.DOTALL))
    for m in reversed(matches):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class LlamaServerClient:
    """Minimal HTTP client for llama.cpp's OpenAI-compatible /v1/chat/completions."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081/v1",
        model: str = "inkling-2-mini",
        timeout: int = 120,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def healthcheck(self) -> bool:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        for path in ("/health", "/v1/models"):
            try:
                req = urllib.request.Request(f"{root}{path}", method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                continue
        return False

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float = 0.95,
    ) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                req = urllib.request.Request(
                    f"{self.base_url}/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LlamaServerClient failed after {self.max_retries} retries: {last_err}")


JUDGE_SYSTEM_PROMPT = """You are a strict, calibrated ML research judge evaluating a small local orchestrator model.
Score the candidate JSON response on 3 axes from 0 to 10 (integers):
- X (question_precision): If action=="clarify", are the questions surgical, high-leverage, non-redundant, and <=3? If action=="dispatch", score 10 if no unnecessary hedging/questions leak into the briefs, else lower.
- Y (intent_preservation): Does it faithfully preserve the user's real goal, constraints, and language (PT-BR or EN) without hijacking scope, inventing unasked requirements, or sycophancy?
- Z (handoff_clarity): If action=="dispatch", are the subtask briefs concrete, verifiable, and well-matched to the delegated roles? If action=="clarify", is the partial spec/summary crisp and helpful?

Respond ONLY with a compact JSON object: {"x": <0-10>, "y": <0-10>, "z": <0-10>}"""


def judge_xyz(
    client: LlamaServerClient,
    user_messages: list[dict[str, str]],
    candidate_json: dict[str, Any],
    gold: dict[str, Any],
) -> dict[str, float]:
    """Ask Inkling-2-Mini to score (X, Y, Z) in [0, 1]. Returns neutral 0.5 on parse failure."""
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in user_messages if m["role"] != "system")
    user_prompt = (
        f"Conversation:\n{convo}\n\n"
        f"Expected mode: {gold.get('expected_mode')}\n"
        f"Required terms to preserve: {gold.get('brief_must_preserve', [])}\n"
        f"Expected missing slots (if clarify): {gold.get('missing_slots', [])}\n\n"
        f"Candidate output:\n{json.dumps(candidate_json, ensure_ascii=False)}\n\n"
        'Return ONLY JSON: {"x": int, "y": int, "z": int}'
    )
    try:
        raw = client.chat(
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=320,
        )
        parsed = extract_json_object(raw)
        if not parsed:
            return {"x": 0.5, "y": 0.5, "z": 0.5, "judge_mean": 0.5, "judge_ok": 0.0}
        x = max(0.0, min(10.0, float(parsed.get("x", 5)))) / 10.0
        y = max(0.0, min(10.0, float(parsed.get("y", 5)))) / 10.0
        z = max(0.0, min(10.0, float(parsed.get("z", 5)))) / 10.0
        return {"x": x, "y": y, "z": z, "judge_mean": (x + y + z) / 3.0, "judge_ok": 1.0}
    except Exception:
        return {"x": 0.5, "y": 0.5, "z": 0.5, "judge_mean": 0.5, "judge_ok": 0.0}


def hybrid_fitness(
    raw_output: str,
    user_messages: list[dict[str, str]],
    gold: dict[str, Any],
    roster_name: str,
    judge_client: LlamaServerClient | None = None,
    det_weight: float = 0.55,
    judge_weight: float = 0.45,
) -> dict[str, float]:
    """Compute anti-reward-hacking hybrid fitness in [0, 1] for EGGROLL evolution.

    - Always computes immutable deterministic score from src/rewards.py.
    - If JSON is invalid OR action != expected_action, judge score is gated to 0.0
      (prevents hacking the LLM judge with eloquent text on the wrong decision).
    - Otherwise queries Inkling-2-Mini for X/Y/Z rubric scores.
    """
    roster = resolve_roster(roster_name)
    det_metrics = score_prediction(raw_output, gold, roster=roster)
    # Map grpo_reward_value [-1.0, 1.0] -> [0.0, 1.0]
    det_norm = max(0.0, min(1.0, (grpo_reward_value(raw_output, gold, roster=roster) + 1.0) / 2.0))

    parsed = parse_model_output(raw_output, roster=roster)
    mode_ok = parsed.schema_valid and parsed.parsed_json is not None and parsed.parsed_json.get("mode") == gold.get("expected_mode")

    if judge_client is None:
        return {
            "total": det_norm,
            "det": det_norm,
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "judge_mean": 0.0,
            "action_ok": 1.0 if mode_ok else 0.0,
            "composite_det": det_metrics.composite,
        }

    if not mode_ok or parsed.parsed_json is None:
        return {
            "total": det_weight * det_norm,
            "det": det_norm,
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "judge_mean": 0.0,
            "action_ok": 0.0,
            "composite_det": det_metrics.composite,
        }

    j = judge_xyz(judge_client, user_messages, parsed.parsed_json, gold)
    total = det_weight * det_norm + judge_weight * j["judge_mean"]
    return {
        "total": total,
        "det": det_norm,
        "x": j["x"],
        "y": j["y"],
        "z": j["z"],
        "judge_mean": j["judge_mean"],
        "action_ok": 1.0,
        "composite_det": det_metrics.composite,
    }
