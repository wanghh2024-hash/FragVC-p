"""LLM-driven molecule generation for single-pass FragVC-P screening."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


@dataclass
class LLMClient:
    api_key: str
    base_url: str
    model: str

    def __post_init__(self) -> None:
        self.api_key = _resolve_secret_value(self.api_key)
        if not self.api_key or not self.base_url or not self.model:
            raise ValueError(
                "LLM credentials are required. Fill in llm.api_key, llm.base_url, llm.model in config.yaml."
            )
        from openai import OpenAI
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(self, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content


def _canonical(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles((smiles or "").strip())
    return Chem.MolToSmiles(mol, canonical=True) if mol else None


def _resolve_secret_value(value: str) -> str:
    value = (value or "").strip()
    if value.startswith("env:"):
        return os.environ.get(value.split(":", 1)[1].strip(), "")
    if value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1].strip(), "")
    return value


def _extract_json(text: str) -> str:
    text = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1).strip()
    for end in ("}", "]"):
        idx = text.rfind(end)
        if idx != -1:
            return text[: idx + 1]
    return text


def _save_jsonl(records: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _fragment_contribution_payload(parent: dict) -> list[dict]:
    fragment_contribution = parent.get("fragment_contribution") or []
    payload = []
    for item in fragment_contribution:
        fragment = item.get("fragment", item.get("label", ""))
        if not fragment:
            continue
        contribution = item.get("fragment_contribution", item.get("contribution_share", 0.0))
        payload.append({
            "fragment": str(fragment),
            "fragment_contribution": float(contribution),
        })
    return payload


def _optional_float(parent: dict, key: str) -> float | None:
    value = parent.get(key)
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parent_payload(top_parents: Sequence[dict]) -> tuple[list[dict], set[str]]:
    parents_payload = []
    parent_canonical: set[str] = set()
    for idx, parent in enumerate(top_parents):
        canon = _canonical(parent["smiles"]) or parent["smiles"]
        sample_idx = int(parent.get("sample_idx", idx))
        score_mean = float(parent.get("score_mean", 0.0))
        parent_canonical.add(canon)
        payload = {
            "sample_idx": sample_idx,
            "score_mean": score_mean,
            "best_z_rges": _optional_float(parent, "best_z_rges"),
            "smiles": canon,
        }
        fragment_contribution = _fragment_contribution_payload(parent)
        if fragment_contribution:
            payload["fragment_contribution"] = fragment_contribution
        parents_payload.append(payload)
    return parents_payload, parent_canonical


def select_iteration_prompt_path(
    current_parents: Sequence[dict],
    *,
    exploration_prompt_path: str | Path,
    iteration: int,
) -> Path:
    """Legacy compatibility: return the configured prompt path."""
    _ = current_parents
    _ = iteration
    return Path(exploration_prompt_path)


def llm_generate_iter_records(
    client: LLMClient,
    *,
    prompt_path: str | Path,
    top_parents: Sequence[dict],
    disease_name: str,
    scaffold: str,
    iteration: int,
    n_candidates: int,
    retry: int,
    sleep_seconds: float = 0.2,
) -> list[dict]:
    """Legacy compatibility wrapper for one numbered LLM generation round."""
    template = Path(prompt_path).read_text(encoding="utf-8")
    parents_payload, parent_canonical = _parent_payload(top_parents)

    prompt = (
        template.replace("{DISEASE_NAME}", disease_name)
        .replace("{SCAFFOLD}", scaffold or "")
        .replace("{INPUT_DRUG}", scaffold or "")
        .replace("{BATCH_SIZE}", str(n_candidates))
        .rstrip()
        + "\n\nTOP_PARENTS_JSON:\n"
        + json.dumps(parents_payload, indent=2)
        + "\n"
    )

    records: list[dict] = []
    seen: set[str] = set()
    for attempt in range(retry):
        try:
            text = client.chat(prompt)
            payload = json.loads(_extract_json(text))
            cands = payload.get("candidates") or payload.get("molecules") or []
        except Exception as exc:  # noqa: BLE001 - LLM API surface is broad
            print(f"[ITER {iteration} attempt {attempt + 1}] error: {exc}")
            time.sleep(sleep_seconds)
            continue

        for item in cands:
            cand_smi = _canonical(item.get("smiles", ""))
            if cand_smi and cand_smi not in parent_canonical and cand_smi not in seen:
                seen.add(cand_smi)
                records.append({
                    "id": f"mol_{len(records)+1:04d}",
                    "smiles": cand_smi,
                    "iteration": iteration,
                    "model": client.model,
                    "parent_idx": item.get("parent_idx"),
                    "design_type": item.get("design_type"),
                    "parent_smiles": item.get("parent_smiles"),
                    "parent_score": item.get("parent_score"),
                })
                if len(records) >= n_candidates:
                    break
        if len(records) >= n_candidates:
            break
        time.sleep(sleep_seconds)

    print(f"[ITER {iteration}] Generated {len(records)} candidates")
    return records


def llm_generate_screening_records(
    client: LLMClient,
    *,
    prompt_path: str | Path,
    parent_molecules: Sequence[dict],
    disease_name: str,
    scaffold: str,
    n_candidates: int,
    retry: int,
    sleep_seconds: float = 0.2,
) -> list[dict]:
    """Generate candidate molecule records for a single prompt-driven screening pass."""
    template = Path(prompt_path).read_text(encoding="utf-8")
    parents_payload, parent_canonical = _parent_payload(parent_molecules)

    prompt = (
        template.replace("{DISEASE_NAME}", disease_name)
        .replace("{SCAFFOLD}", scaffold or "")
        .replace("{INPUT_DRUG}", scaffold or "")
        .replace("{BATCH_SIZE}", str(n_candidates))
        .rstrip()
        + "\n\nTOP_PARENTS_JSON:\n"
        + json.dumps(parents_payload, indent=2)
        + "\n"
    )

    records: list[dict] = []
    seen: set[str] = set()
    for attempt in range(retry):
        try:
            text = client.chat(prompt)
            payload = json.loads(_extract_json(text))
            cands = payload.get("candidates") or payload.get("molecules") or []
        except Exception as exc:  # noqa: BLE001 - LLM API surface is broad
            print(f"[SCREENING attempt {attempt + 1}] error: {exc}")
            time.sleep(sleep_seconds)
            continue

        for item in cands:
            cand_smi = _canonical(item.get("smiles", ""))
            if cand_smi and cand_smi not in parent_canonical and cand_smi not in seen:
                seen.add(cand_smi)
                records.append({
                    "id": f"mol_{len(records)+1:04d}",
                    "smiles": cand_smi,
                    "model": client.model,
                    "parent_idx": item.get("parent_idx"),
                    "design_type": item.get("design_type"),
                    "parent_smiles": item.get("parent_smiles"),
                    "parent_score": item.get("parent_score"),
                })
                if len(records) >= n_candidates:
                    break
        if len(records) >= n_candidates:
            break
        time.sleep(sleep_seconds)

    print(f"[SCREENING] Generated {len(records)} candidates")
    return records


def llm_generate_iter(
    client: LLMClient,
    *,
    prompt_path: str | Path,
    top_parents: Sequence[dict],
    disease_name: str,
    scaffold: str,
    iteration: int,
    n_candidates: int,
    retry: int,
    output_dir: str | Path,
    sleep_seconds: float = 0.2,
) -> list[str]:
    """Legacy compatibility: generate molecules and persist ``iter_{i}/molecules.jsonl``."""
    template = Path(prompt_path).read_text(encoding="utf-8")
    out_path = Path(output_dir) / f"iter_{iteration}" / "molecules.jsonl"

    parents_payload = []
    parent_canonical: set[str] = set()
    for idx, parent in enumerate(top_parents):
        canon = _canonical(parent["smiles"]) or parent["smiles"]
        parent_canonical.add(canon)
        parents_payload.append({
            "sample_idx": int(parent.get("sample_idx", idx)),
            "score_mean": float(parent.get("score_mean", 0.0)),
            "smiles": canon,
        })

    prompt = (
        template.replace("{DISEASE_NAME}", disease_name)
        .replace("{SCAFFOLD}", scaffold or "")
        .replace("{INPUT_DRUG}", scaffold or "")
        .replace("{BATCH_SIZE}", str(n_candidates))
        .rstrip()
        + "\n\nTOP_PARENTS_JSON:\n"
        + json.dumps(parents_payload, indent=2)
        + "\n"
    )

    records: list[dict] = []
    seen: set[str] = set()
    for attempt in range(retry):
        try:
            text = client.chat(prompt)
            payload = json.loads(_extract_json(text))
            cands = payload.get("candidates") or payload.get("molecules") or []
        except Exception as exc:  # noqa: BLE001 - LLM API surface is broad
            print(f"[ITER {iteration} attempt {attempt + 1}] error: {exc}")
            time.sleep(sleep_seconds)
            continue

        for item in cands:
            cand_smi = _canonical(item.get("smiles", ""))
            if cand_smi and cand_smi not in parent_canonical and cand_smi not in seen:
                seen.add(cand_smi)
                records.append({
                    "id": f"mol_{len(records)+1:04d}",
                    "smiles": cand_smi,
                    "iteration": iteration,
                    "model": client.model,
                    "parent_idx": item.get("parent_idx", parents_payload[0]["sample_idx"]),
                    "design_type": item.get("design_type"),
                })
                if len(records) >= n_candidates:
                    break
        if len(records) >= n_candidates:
            break
        time.sleep(sleep_seconds)

    _save_jsonl(records, out_path)
    print(f"[ITER {iteration}] Generated {len(records)} candidates -> {out_path}")
    return [r["smiles"] for r in records]
