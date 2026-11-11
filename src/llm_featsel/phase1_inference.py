"""
Phase 1: prompt generation and LLM queries.

For every (model x target x cancer type x k x repeat) the target's prompt
template is filled ({cancer_type}, {n_genes} = k + gene_buffer, optional
{knowledge_context}), sent to an OpenAI-compatible /chat/completions endpoint
with a strict JSON schema, and the raw provider response is saved to
paths.responses_dir with a "request_meta" block (model, provider, prompt id and
text, k, buffer, repeat, cancer type, target, timestamp).

Cancer types are taken from the dataset file names; the datasets themselves are
not read here.

This phase costs API money and hours of wall-clock. --dry-run lists what would
be requested; --only-missing requests only the cells without a response file.

Usage:
    python -m llm_featsel.phase1_inference [--config ...] [--only-missing] [--dry-run]
"""

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv

from llm_featsel.config import display_path, load_config
from llm_featsel.data import list_datasets
from llm_featsel.models import canonical_token, model_token
from llm_featsel.responses import parse_response_filename, response_filename

# ---------------------------------------------------------------------------
# Providers (all OpenAI-compatible). Add a provider here; nothing else changes.
# ---------------------------------------------------------------------------

PROVIDERS = {
    "openrouter": dict(url="https://openrouter.ai/api/v1/chat/completions",
                       env_var="OPENROUTER_API_KEY", max_parallel=15,
                       json_schema=True, reasoning_flag=True,
                       extra={"disable_fallbacks": True}),
    "scads":      dict(url="https://llm.scads.ai/v1/chat/completions",
                       env_var="SCADSAI_API_KEY", max_parallel=15,
                       json_schema=True, reasoning_flag=True,
                       extra={"disable_fallbacks": True}),
    # Self-hosted Ollama; base URL from $OLLAMA_BASE_URL. One shared GPU: low concurrency.
    "ollama":     dict(url=None, env_var="OLLAMA_API_KEY", max_parallel=2,
                       json_schema=True, reasoning_flag=False, extra={}),
}

GENE_SCHEMA = {
    "name": "gene_ranking",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"genes": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "rank": {"type": "integer", "description": "The ranking position of the gene"},
                "hugo_gene_symbol": {"type": "string", "description": "The HUGO gene symbol of the gene"},
                "rationale": {"type": "string", "description": "The rationale of the gene's relevance to the prediction task"},
            },
            "required": ["rank", "hugo_gene_symbol", "rationale"],
            "additionalProperties": False}}},
        "required": ["genes"],
        "additionalProperties": False,
    },
}

# Appended verbatim to every prompt (as in the archived corpus).
FORMAT_SUFFIX = """
**OUTPUT FORMAT REQUIREMENTS:**
You MUST provide your response ONLY as a valid JSON object with no additional text, explanations, or markdown formatting. The response must strictly follow this structure:

{
  "genes": [
    {
      "rank": 1,
      "hugo_gene_symbol": "GENE1",
      "rationale": "Brief explanation of why this gene is relevant for the specified prediction task"
    },
    {
      "rank": 2,
      "hugo_gene_symbol": "GENE2",
      "rationale": "Brief explanation of why this gene is relevant for the specified prediction task"
    }
  ]
}

Requirements:
- Output ONLY the JSON structure - no introductory text, no conclusions, no markdown code blocks
- "rank": Sequential integers starting from 1
- "hugo_gene_symbol": Official HUGO gene symbol in uppercase
- "rationale": Concise explanation (1-2 sentences) of the gene's relevance to the prediction task
- Include exactly the number of genes requested in the task description above
- Ensure the JSON is valid and properly formatted with correct syntax

Do not include any text before or after the JSON structure. Begin your response with { and end with }."""


def provider_cfg(name: str) -> dict:
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider {name!r}; valid: {sorted(PROVIDERS)}")
    cfg = dict(PROVIDERS[name])
    if name == "ollama":
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        cfg["url"] = f"{base}/v1/chat/completions"
    return cfg


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

def knowledge_context(cfg: dict, target: str, cancer: str) -> str:
    """Text of data/knowledge_packs/<TARGET>/<Cancer_Type>.md, or "" if absent / disabled."""
    if not cfg["inference"].get("use_knowledge_packs"):
        return ""
    path = cfg["paths"]["knowledge_packs"] / target / f"{cancer.replace(' ', '_')}.md"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def build_prompt(template: str, cancer: str, n_request: int, context: str = "") -> str:
    """
    Fill the template. Only {cancer_type}, {n_genes} and {knowledge_context} are
    substituted; a literal brace in a template file raises here, at load time.
    A non-empty context without a placeholder is appended as its own section.
    """
    has_slot = "{knowledge_context}" in template
    text = template.format(cancer_type=cancer, n_genes=n_request,
                           **({"knowledge_context": context} if has_slot else {}))
    if context and not has_slot:
        text += "\n\nBackground knowledge you may use:\n" + context
    return text + "\n" + FORMAT_SUFFIX


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

_RESET_AT = r"resets?\s+at:\s*(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2})"


def _rate_limit_wait(resp, attempt: int) -> float:
    """Seconds to wait after a 429: Retry-After, else reset time in body, else backoff."""
    ra = resp.headers.get("Retry-After")
    if ra:
        try:
            return float(ra)
        except ValueError:
            pass
    m = re.search(_RESET_AT, resp.text or "")
    if m:
        reset = datetime.strptime(m.group(1).replace("T", " "), "%Y-%m-%d %H:%M:%S")
        return max(1.0, (reset - datetime.utcnow()).total_seconds())
    return min(60.0, 2.0 ** attempt)


def _valid_gene_json(response: dict) -> bool:
    try:
        content = response["choices"][0]["message"]["content"]
        data = json.loads(content.replace("```json", "").replace("```", ""))
        return isinstance(data.get("genes"), list) and all(
            {"rank", "hugo_gene_symbol", "rationale"} <= set(g) for g in data["genes"])
    except (KeyError, IndexError, TypeError, AttributeError, ValueError):
        return False


def query(model: str, prompt: str, prov: dict, api_key: Optional[str],
          structured: bool = True, temperature: Optional[float] = None,
          max_retries: int = 5, max_rate_wait: float = 300.0,
          timeout=(10.0, 300.0)) -> dict:
    """
    One chat completion with retries. Transient errors (5xx, network, invalid JSON
    output) get max_retries exponential-backoff attempts; 429s get a wall-clock
    allowance of max_rate_wait seconds. Raises RuntimeError when both are spent.
    """
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], **prov["extra"]}
    if structured:
        payload["response_format"] = ({"type": "json_schema", "json_schema": GENE_SCHEMA}
                                      if prov["json_schema"] else {"type": "json_object"})
    if prov["reasoning_flag"]:
        payload["reasoning"] = {"enabled": True}
    if temperature is not None:
        payload["temperature"] = temperature
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    attempt, rate_attempt, waited = 0, 0, 0.0
    while True:
        try:
            r = requests.post(prov["url"], headers=headers, json=payload, timeout=timeout)
            if r.status_code == 429:
                wait = _rate_limit_wait(r, rate_attempt) + random.uniform(0, 5)
                if waited + wait > max_rate_wait:
                    raise RuntimeError(f"rate limited for {waited:.0f}s")
                waited += wait
                rate_attempt += 1
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            if not structured or _valid_gene_json(data):
                return data
            reason = "invalid structured output"
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else None
            if code not in (500, 502, 503, 504):
                raise RuntimeError(f"HTTP {code}: {e}") from e
            reason = f"HTTP {code}"
        except requests.RequestException as e:
            reason = f"{type(e).__name__}: {e}"
        attempt += 1
        if attempt >= max_retries:
            raise RuntimeError(f"{reason} after {max_retries} attempts")
        time.sleep(2 ** (attempt - 1) + random.uniform(0, 1))


# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

def plan(cfg: dict, only_missing: bool) -> List[dict]:
    """Every request of the matrix (or only those without a response file)."""
    inf = cfg["inference"]
    prompt_id = inf["prompt_id"]
    out_dir = cfg["paths"]["responses_dir"]

    # Gaps are counted per cell, not per repeat index: re-runs in the archived
    # corpus reused repeat indices, so a cell can be complete with an index missing.
    used: Dict[tuple, set] = {}
    n_have: Dict[tuple, int] = {}
    if only_missing and out_dir.is_dir():
        for f in out_dir.glob("*.json"):
            try:
                i = parse_response_filename(f.name, prompt_id)
            except ValueError:
                continue
            if i["prompt_id"] == prompt_id:
                cell = (i["model"], i["target"], i["cancer_type"].replace("-", " ").lower(), i["k"])
                n_have[cell] = n_have.get(cell, 0) + 1
                used.setdefault(cell, set()).add(i["repeat"])

    jobs = []
    for target, t_cfg in cfg["targets"].items():
        template = Path(t_cfg["prompt"]).read_text(encoding="utf-8")
        for cancer in list_datasets(t_cfg["dataset_dir"]):
            for g in cfg["gene_config"]:
                k, buf = g["n_genes"], g["gene_buffer"]
                prompt = build_prompt(template, cancer, k + buf,
                                      knowledge_context(cfg, target, cancer))
                for m in cfg["models"]:
                    cell = (canonical_token(model_token(m["name"])), target,
                            cancer.replace("-", " ").lower(), k)
                    deficit = inf["nr_of_llm_repeats"] - n_have.get(cell, 0)
                    free = [r for r in range(10) if r not in used.get(cell, set())]
                    for rep in free[:max(0, deficit)]:
                        jobs.append(dict(model=m["name"], provider=m["provider"], target=target,
                                         cancer_type=cancer, k=k, gene_buffer=buf, repeat=rep,
                                         prompt=prompt))
    return jobs


def run(cfg: dict, only_missing: bool = False, dry_run: bool = False) -> None:
    load_dotenv(cfg["root"] / ".env")
    inf = cfg["inference"]
    out_dir = cfg["paths"]["responses_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in cfg["models"]:
        provider_cfg(m["provider"])                       # fail fast on typos

    jobs = plan(cfg, only_missing)
    print(f"[1] {len(jobs)} requests planned"
          + (" (missing cells only)" if only_missing else ""))
    if dry_run or not jobs:
        by_model: Dict[str, int] = {}
        for j in jobs:
            by_model[j["model"]] = by_model.get(j["model"], 0) + 1
        for m, n in sorted(by_model.items()):
            print(f"    {m:<50} {n:>6}")
        return

    sems = {p: threading.Semaphore(provider_cfg(p)["max_parallel"]) for p in PROVIDERS}
    log_path = cfg["paths"]["logs_dir"] / f"failed_requests_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    lock = threading.Lock()

    def one(job: dict) -> None:
        prov = provider_cfg(job["provider"])
        with sems[job["provider"]]:
            data = query(job["model"], job["prompt"], prov, os.getenv(prov["env_var"]),
                         structured=inf.get("structured_output", True),
                         temperature=inf.get("temperature"))
        now = datetime.now()
        data["request_meta"] = dict(
            model=job["model"], provider=job["provider"], prompt_id=inf["prompt_id"],
            n_genes=job["k"], gene_buffer=job["gene_buffer"], repeat=job["repeat"],
            cancer_type=job["cancer_type"], target=job["target"],
            knowledge_packs=bool(inf.get("use_knowledge_packs")),
            prompt=job["prompt"], timestamp=now.isoformat(timespec="seconds"))
        name = response_filename(job["model"], inf["prompt_id"], job["k"], job["repeat"],
                                 job["cancer_type"], job["target"], now)
        (out_dir / name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    pool = sum(p["max_parallel"] for p in PROVIDERS.values())
    failed = 0
    with ThreadPoolExecutor(max_workers=pool) as ex:
        futures = {ex.submit(one, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as e:                          # recorded, not fatal
                failed += 1
                job = {k: v for k, v in futures[fut].items() if k != "prompt"}
                with lock:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({**job, "reason": str(e)}) + "\n")
            if i % 50 == 0 or i == len(jobs):
                print(f"[1] {i}/{len(jobs)} done, {failed} failed")
    if failed:
        print(f"[1] {failed} requests failed (see {display_path(log_path)}); rerun with --only-missing.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None)
    p.add_argument("--only-missing", action="store_true",
                   help="Request only cells without a response file")
    p.add_argument("--dry-run", action="store_true", help="List requests, send nothing")
    a = p.parse_args()
    run(load_config(a.config), a.only_missing, a.dry_run)


if __name__ == "__main__":
    main()
