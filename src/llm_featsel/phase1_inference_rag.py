"""
Phase 1 with literature retrieval (RAG).

Same request matrix as phase1_inference, but the prompt is not given the raw
papers. LlamaIndex chunks the documents under paths.context_documents, embeds
them with a local HuggingFace model, and retrieves the top-k passages for the
cancer type and clinical target, keeping at most one passage per paper. Those
passages are inserted as the prompt's knowledge context.

Two independent filters choose the corpus:

  --doc-scope task   only the folder for this cancer type and target
  --doc-scope all    every task folder, deduplicated by document id

  --text-mode full      papers whose markdown is full text (PDF or sections)
  --text-mode abstract  papers that have an abstract and no full text
  --text-mode both      every paper; full text when it exists, otherwise the abstract

Responses go to paths.responses_rag_dir / {doc_scope} / {text_mode} with prompt
id "{prompt_id}-{doc_scope}-{text_mode}", separate from the parametric corpus.
Phase 2 reads the folder of the configured doc_scope/text_mode as the RAG
condition (config.rag_responses).
The index is persisted under paths.rag_index_dir and rebuilt when the selected
papers change.

This phase costs API money once requests are sent. --dry-run builds (or loads)
the index, retrieves passages, and lists the requests without calling a model.
--only-missing reads saved responses before any document is chunked or embedded,
and skips the index for tasks that already have nr_of_llm_repeats responses.
With doc_scope=all the shared index is built only when a selected task still
needs a response. --task limits the matrix to one of the context-document
tasks (index, folder name, or slug).

Usage:
    python -m llm_featsel.phase1_inference_rag --task 13 --dry-run
    python -m llm_featsel.phase1_inference_rag --task 13 --text-mode abstract --dry-run
"""

import argparse
import hashlib
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

from llm_featsel.config import display_path, load_config
from llm_featsel.data import cancer_key, list_datasets
from llm_featsel.models import canonical_token, model_token
from llm_featsel.phase1_inference import PROVIDERS, build_prompt, provider_cfg, query
from llm_featsel.responses import parse_response_filename, response_filename

# Folder suffix after "<index>-<cancer-slug>-" -> target column.
_OUTCOMES = (
    ("pathological-metastasis-stage", "PATH_M_STAGE"),
    ("pathological-node-stage", "PATH_N_STAGE"),
    ("tumour-mutational-burden", "TMB_NONSYNONYMOUS"),
    ("tumor-mutational-burden", "TMB_NONSYNONYMOUS"),
    ("progression-free-survival", "PFS_STATUS"),
)

# Short retrieval query. The embedding model truncates long prompts, and the
# JSON-format instructions would dilute the search. The chat prompt is unchanged.
_OUTCOME_PHRASE = {
    "PATH_N_STAGE": "pathological lymph-node stage (node-negative versus node-positive)",
    "PATH_M_STAGE": "pathological distant-metastasis stage",
    "TMB_NONSYNONYMOUS": "tumour mutational burden",
    "PFS_STATUS": "progression-free survival",
}

_FULL_SOURCES = frozenset({"pdf", "sections"})
_KNOWN_SOURCES = _FULL_SOURCES | {"abstract"}
_SCOPES = ("task", "all")
_TEXT_MODES = ("full", "abstract", "both")


@dataclass(frozen=True)
class Task:
    index: int
    folder: str
    path: Path
    cancer_type: str
    target: str


@dataclass(frozen=True)
class Paper:
    document_id: str
    title: str
    year: str
    journal: str
    pmid: str
    text_kind: str          # "full" or "abstract"
    body: str
    relevance: float
    task_folder: str


@dataclass(frozen=True)
class Corpus:
    papers: List[Paper]
    skipped_empty: int

    @property
    def n_full(self) -> int:
        return sum(p.text_kind == "full" for p in self.papers)

    @property
    def n_abstract(self) -> int:
        return sum(p.text_kind == "abstract" for p in self.papers)


def retrieval_query(cancer: str, target: str) -> str:
    phrase = _OUTCOME_PHRASE.get(target)
    if phrase is None:
        raise ValueError(f"No retrieval query for target {target!r}")
    return (
        f"Which genes have RNA expression that predicts {phrase} in {cancer}? "
        "Transcriptomic biomarkers and HUGO gene symbols from human tumour studies."
    )


def rag_prompt_id(base: str, doc_scope: str, text_mode: str) -> str:
    """Token embedded in response filenames. No underscores: the filename splits on them."""
    if "_" in base:
        raise ValueError(f"inference_rag.prompt_id must not contain '_', got {base!r}")
    suffix = f"{doc_scope}-{text_mode}"
    return base if base.endswith(suffix) else f"{base}-{suffix}"


def _rag_settings(cfg: dict, args) -> dict:
    rag = cfg.get("inference_rag")
    if not isinstance(rag, dict):
        raise ValueError("config is missing the inference_rag section")
    for key in ("doc_scope", "text_mode", "top_k", "embed_model", "chunk_size",
                "chunk_overlap", "prompt_id"):
        if key not in rag:
            raise ValueError(f"inference_rag.{key} is not set")
    for path_key in ("context_documents", "rag_index_dir", "responses_rag_dir"):
        if cfg["paths"].get(path_key) is None:
            raise ValueError(f"paths.{path_key} is not set")
    doc_scope = args.doc_scope or rag["doc_scope"]
    text_mode = args.text_mode or rag["text_mode"]
    top_k = rag["top_k"] if args.top_k is None else args.top_k
    chunk_size, chunk_overlap = int(rag["chunk_size"]), int(rag["chunk_overlap"])
    if doc_scope not in _SCOPES:
        raise ValueError(f"doc_scope must be one of {_SCOPES}, got {doc_scope!r}")
    if text_mode not in _TEXT_MODES:
        raise ValueError(f"text_mode must be one of {_TEXT_MODES}, got {text_mode!r}")
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    if chunk_size < 1 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            f"chunk_size must be >= 1 and chunk_overlap in [0, chunk_size), "
            f"got {chunk_size} / {chunk_overlap}")
    return dict(
        doc_scope=doc_scope, text_mode=text_mode, top_k=int(top_k),
        embed_model=str(rag["embed_model"]), chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        prompt_id=rag_prompt_id(str(rag["prompt_id"]), doc_scope, text_mode),
        context_documents=cfg["paths"]["context_documents"],
        index_dir=cfg["paths"]["rag_index_dir"],
        responses_dir=cfg["paths"]["responses_rag_dir"] / doc_scope / text_mode,
    )


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

def _parse_folder(name: str) -> Optional[tuple]:
    head, sep, rest = name.partition("-")
    if not sep or not head.isdigit():
        return None
    for slug, target in _OUTCOMES:
        suffix = "-" + slug
        if rest.endswith(suffix):
            return int(head), rest[: -len(suffix)], target
    return None


def load_tasks(cfg: dict, root: Path) -> List[Task]:
    """One task per context-document folder, cancer labels taken from the datasets."""
    if not root.is_dir():
        raise FileNotFoundError(f"Context documents not found: {root}")
    labels: Dict[str, List[str]] = {}
    tasks = []
    for path in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        parsed = _parse_folder(path.name)
        if parsed is None:
            raise ValueError(
                f"Cannot map context-document folder {path.name!r} to a cancer type and target")
        index, cancer_slug, target = parsed
        if target not in labels:
            labels[target] = list(list_datasets(cfg["targets"][target]["dataset_dir"]))
        key = cancer_key(cancer_slug)
        hits = [lab for lab in labels[target] if cancer_key(lab) == key]
        if len(hits) != 1:
            raise ValueError(
                f"{path.name}: cancer slug {cancer_slug!r} matched {hits} "
                f"among {target} datasets")
        tasks.append(Task(index, path.name, path, hits[0], target))
    if not tasks:
        raise FileNotFoundError(f"No task folders in {root}")
    return tasks


def match_task(tasks: List[Task], spec: str) -> Task:
    """Match an index ('13'), a folder name, or the slug without the index."""
    spec = spec.strip().lower()
    if spec.isdigit():
        hits = [t for t in tasks if t.index == int(spec)]
    else:
        hits = [t for t in tasks
                if spec in (t.folder.lower(), t.folder.split("-", 1)[-1].lower())]
    if len(hits) != 1:
        known = ", ".join(t.folder for t in tasks)
        raise ValueError(f"Task {spec!r} matched {[t.folder for t in hits]}. Known: {known}")
    return hits[0]


def _paper_body(meta: dict, doc_dir: Path, text_mode: str) -> Optional[tuple]:
    """(text_kind, body) for this paper, or None when the text mode excludes it."""
    source = (meta.get("files") or {}).get("markdown_source")
    if source not in _KNOWN_SOURCES:
        raise ValueError(f"Unknown markdown_source {source!r} in {doc_dir}")
    is_full = source in _FULL_SOURCES
    if text_mode == "full" and not is_full:
        return None
    if text_mode == "abstract" and is_full:
        return None
    if is_full and text_mode in ("full", "both"):
        body = (doc_dir / "document.md").read_text(encoding="utf-8").strip()
        return ("full", body)
    abstract = ((meta.get("document") or {}).get("abstract") or "").strip()
    if not abstract and (doc_dir / "document.md").is_file():
        abstract = (doc_dir / "document.md").read_text(encoding="utf-8").strip()
    return ("abstract", abstract)


def _load_paper(doc_dir: Path, task: Task, text_mode: str) -> Optional[Paper]:
    meta_path = doc_dir / "metadata.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chosen = _paper_body(meta, doc_dir, text_mode)
    if chosen is None:
        return None
    text_kind, body = chosen
    if not body:
        return Paper("", "", "", "", "", text_kind, "", 0.0, task.folder)  # counted as empty
    doc = meta.get("document") or {}
    ident = doc.get("identifiers") or {}
    relevance = (meta.get("relevance") or {}).get("relevance_score")
    return Paper(
        document_id=str(doc.get("id") or doc_dir.name),
        title=(doc.get("title") or "").strip() or doc_dir.name,
        year="" if doc.get("year") is None else str(doc.get("year")),
        journal=(doc.get("journal") or "").strip(),
        pmid="" if ident.get("pmid") is None else str(ident.get("pmid")),
        text_kind=text_kind,
        body=body,
        relevance=float(relevance) if isinstance(relevance, (int, float)) else 0.0,
        task_folder=task.folder,
    )


def _prefer(kept: Paper, new: Paper) -> Paper:
    """Full text wins over an abstract of the same paper; otherwise the higher score."""
    if kept.text_kind != new.text_kind:
        return new if new.text_kind == "full" else kept
    return new if new.relevance > kept.relevance else kept


def build_corpus(tasks: List[Task], focus: Optional[Task], doc_scope: str,
                 text_mode: str) -> Corpus:
    chosen = tasks if doc_scope == "all" else [focus]
    if doc_scope == "task" and focus is None:
        raise ValueError("doc_scope 'task' needs one task")
    best: Dict[str, Paper] = {}
    skipped = 0
    for task in chosen:
        for doc_dir in sorted(p for p in task.path.iterdir() if p.is_dir()):
            paper = _load_paper(doc_dir, task, text_mode)
            if paper is None:
                continue
            if not paper.body:
                skipped += 1
                continue
            prev = best.get(paper.document_id)
            best[paper.document_id] = paper if prev is None else _prefer(prev, paper)
    return Corpus(list(best.values()), skipped)


def corpus_digest(papers: List[Paper]) -> str:
    h = hashlib.sha256()
    for p in sorted(papers, key=lambda x: x.document_id):
        h.update(p.document_id.encode())
        h.update(b"\0")
        h.update(p.text_kind.encode())
        h.update(b"\0")
        h.update(p.body.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# LlamaIndex
# ---------------------------------------------------------------------------

def _prepare_nltk() -> None:
    """Point NLTK at a private cache before LlamaIndex's sentence splitter runs.

    SentenceSplitter downloads stopwords and punkt. NLTK refuses a data directory
    whose parent is group-writable, which the repository and the default
    ~/nltk_data both are, so the download has to live under ~/.cache.
    """
    dest = Path.home() / ".cache" / "llm-featsel" / "nltk"
    dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    dest.mkdir(mode=0o700, exist_ok=True)
    dest.parent.chmod(0o700)
    dest.chmod(0o700)
    os.environ["NLTK_DATA"] = str(dest)


def _llama():
    """Import LlamaIndex. The embedding model is local; no LLM client is constructed."""
    _prepare_nltk()
    try:
        from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
        from llama_index.core import load_index_from_storage
        from llama_index.core.llms import MockLLM
        from llama_index.core.node_parser import SentenceSplitter
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    except ImportError as e:
        raise ImportError(
            'RAG dependencies are missing. Install them with: pip install -e ".[rag]"'
        ) from e
    return dict(Document=Document, Settings=Settings, StorageContext=StorageContext,
                VectorStoreIndex=VectorStoreIndex, load_index_from_storage=load_index_from_storage,
                MockLLM=MockLLM, SentenceSplitter=SentenceSplitter,
                HuggingFaceEmbedding=HuggingFaceEmbedding)


def _index_path(settings: dict, task_key: str) -> Path:
    model = settings["embed_model"].replace("/", "--")
    name = (f"{settings['doc_scope']}__{settings['text_mode']}__{task_key}"
            f"__{model}__c{settings['chunk_size']}-o{settings['chunk_overlap']}")
    return settings["index_dir"] / name


def _embed_model(settings: dict):
    llama = _llama()
    # MockLLM blocks the library's default OpenAI client; retrieval never calls it.
    llama["Settings"].llm = llama["MockLLM"](max_tokens=1)
    embed = llama["HuggingFaceEmbedding"](
        model_name=settings["embed_model"], embed_batch_size=32, device="cpu")
    llama["Settings"].embed_model = embed
    return llama, embed


def get_index(papers: List[Paper], settings: dict, task_key: str, rebuild: bool):
    """Persisted LlamaIndex vector index for this corpus. Returns (index, n_chunks)."""
    llama, embed = _embed_model(settings)
    path = _index_path(settings, task_key)
    digest = corpus_digest(papers)
    manifest_path = path / "manifest.json"
    if (not rebuild and manifest_path.is_file()
            and json.loads(manifest_path.read_text()).get("digest") == digest
            and (path / "docstore.json").is_file()):
        storage = llama["StorageContext"].from_defaults(persist_dir=str(path))
        index = llama["load_index_from_storage"](storage, embed_model=embed)
        n_chunks = len(index.docstore.docs)
        print(f"[rag] loaded index {display_path(path)} ({n_chunks} chunks, {len(papers)} papers)")
        return index, n_chunks

    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    meta_keys = ["document_id", "title", "year", "journal", "pmid", "text_kind", "task_folder"]
    documents = []
    for p in papers:
        documents.append(llama["Document"](
            text=f"{p.title}\n\n{p.body}",
            metadata=dict(document_id=p.document_id, title=p.title, year=p.year,
                          journal=p.journal, pmid=p.pmid, text_kind=p.text_kind,
                          task_folder=p.task_folder),
            excluded_embed_metadata_keys=meta_keys,
            excluded_llm_metadata_keys=meta_keys,
        ))
    splitter = llama["SentenceSplitter"](
        chunk_size=settings["chunk_size"], chunk_overlap=settings["chunk_overlap"])
    nodes = splitter.get_nodes_from_documents(documents, show_progress=True)
    index = llama["VectorStoreIndex"](nodes, embed_model=embed, show_progress=True)
    index.storage_context.persist(persist_dir=str(path))
    manifest_path.write_text(json.dumps(dict(
        digest=digest, n_papers=len(papers), n_chunks=len(nodes),
        embed_model=settings["embed_model"], chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"], doc_scope=settings["doc_scope"],
        text_mode=settings["text_mode"], task_key=task_key,
    ), indent=2), encoding="utf-8")
    print(f"[rag] built index {display_path(path)} ({len(nodes)} chunks, {len(papers)} papers)")
    return index, len(nodes)


def one_passage_per_paper(nodes, top_k: int):
    """Keep the highest-scoring passage of each paper, then fill from the rest."""
    chosen, seen, rest = [], set(), []
    for hit in nodes:
        node = getattr(hit, "node", hit)
        doc_id = (node.metadata or {}).get("document_id")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            chosen.append(hit)
        else:
            rest.append(hit)
    if len(chosen) >= top_k:
        return chosen[:top_k]
    return chosen + rest[: top_k - len(chosen)]


def render_passages(nodes) -> str:
    blocks = []
    for i, hit in enumerate(nodes, 1):
        node = getattr(hit, "node", hit)
        meta = node.metadata or {}
        score = getattr(hit, "score", None)
        score_s = f"{score:.3f}" if isinstance(score, float) else "?"
        pmid = meta.get("pmid") or "n/a"
        blocks.append(
            f"[{i}] score={score_s} | {meta.get('text_kind', '')} | {meta.get('title', '')} "
            f"({meta.get('year', '')}; {meta.get('journal', '')}; PMID {pmid})\n"
            f"{node.get_content()}"
        )
    return (
        "The following passages were retrieved from the literature for this cancer "
        "type and prediction target. Prefer genes that this evidence links to the "
        "target through tumour RNA expression.\n\n" + "\n\n".join(blocks)
    )


def retrieved_meta(nodes) -> List[dict]:
    out = []
    for hit in nodes:
        node = getattr(hit, "node", hit)
        meta = node.metadata or {}
        score = getattr(hit, "score", None)
        out.append(dict(
            document_id=meta.get("document_id", ""),
            title=meta.get("title", ""),
            text_kind=meta.get("text_kind", ""),
            score=score if isinstance(score, float) else None,
        ))
    return out


# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

def _select_tasks(tasks: List[Task], spec: Optional[str]) -> List[Task]:
    if spec is None:
        return tasks
    return [match_task(tasks, spec)]


def _response_cell(model_name: str, target: str, cancer_type: str, k: int) -> tuple:
    return (canonical_token(model_token(model_name)), target,
            cancer_type.replace("-", " ").lower(), k)


def _saved_cells(out_dir: Path, prompt_id: str):
    """Counts and used repeat indices per (model, target, cancer, k)."""
    used: Dict[tuple, set] = {}
    n_have: Dict[tuple, int] = {}
    if not out_dir.is_dir():
        return used, n_have
    for f in out_dir.glob("*.json"):
        try:
            i = parse_response_filename(f.name, prompt_id)
        except ValueError:
            continue
        if i["prompt_id"] != prompt_id:
            continue
        cell = (i["model"], i["target"], i["cancer_type"].replace("-", " ").lower(), i["k"])
        n_have[cell] = n_have.get(cell, 0) + 1
        used.setdefault(cell, set()).add(i["repeat"])
    return used, n_have


def _repeats_to_request(n_repeats: int, cell: tuple, used: Dict[tuple, set],
                        n_have: Dict[tuple, int]) -> List[int]:
    """Repeat indices still needed. Gaps are counted per cell, not per index:
    re-runs in the archived corpus reused indices, so a cell can be complete
    with an index missing."""
    deficit = n_repeats - n_have.get(cell, 0)
    free = [r for r in range(10) if r not in used.get(cell, set())]
    return free[:max(0, deficit)]


def _task_needs_responses(cfg: dict, task: Task, used: Dict[tuple, set],
                          n_have: Dict[tuple, int]) -> bool:
    n_repeats = cfg["inference"]["nr_of_llm_repeats"]
    for g in cfg["gene_config"]:
        k = g["n_genes"]
        for m in cfg["models"]:
            cell = _response_cell(m["name"], task.target, task.cancer_type, k)
            if _repeats_to_request(n_repeats, cell, used, n_have):
                return True
    return False


def plan(cfg: dict, settings: dict, only_missing: bool, task_spec: Optional[str],
         rebuild_index: bool) -> List[dict]:
    tasks = load_tasks(cfg, settings["context_documents"])
    selected = _select_tasks(tasks, task_spec)
    inf = cfg["inference"]
    prompt_id = settings["prompt_id"]
    out_dir = settings["responses_dir"]

    used: Dict[tuple, set] = {}
    n_have: Dict[tuple, int] = {}
    if only_missing:
        used, n_have = _saved_cells(out_dir, prompt_id)
        pending = [t for t in selected if _task_needs_responses(cfg, t, used, n_have)]
        print(f"[rag] {len(pending)}/{len(selected)} task(s) still need responses")
        if not pending:
            print("[rag] no missing cells; skipping document embedding")
            return []
        selected = pending

    # scope=all shares one index across tasks; scope=task has one index per folder.
    shared_index = None
    shared_papers = None
    if settings["doc_scope"] == "all":
        corpus = build_corpus(tasks, None, "all", settings["text_mode"])
        if not corpus.papers:
            raise RuntimeError(
                f"No documents for doc_scope=all text_mode={settings['text_mode']}")
        print(f"[rag] corpus all/{settings['text_mode']}: {len(corpus.papers)} papers "
              f"(full={corpus.n_full}, abstract={corpus.n_abstract}, "
              f"skipped_empty={corpus.skipped_empty})")
        shared_index = get_index(corpus.papers, settings, "all", rebuild_index)
        shared_papers = len(corpus.papers)

    jobs = []
    for task in selected:
        template = Path(cfg["targets"][task.target]["prompt"]).read_text(encoding="utf-8")
        if shared_index is None:
            corpus = build_corpus(tasks, task, "task", settings["text_mode"])
            if not corpus.papers:
                raise RuntimeError(
                    f"No documents for {task.folder} text_mode={settings['text_mode']}")
            print(f"[rag] {task.folder}: {task.cancer_type} / {task.target}")
            print(f"[rag] corpus task/{settings['text_mode']}: {len(corpus.papers)} papers "
                  f"(full={corpus.n_full}, abstract={corpus.n_abstract}, "
                  f"skipped_empty={corpus.skipped_empty})")
            index, n_chunks = get_index(corpus.papers, settings, task.folder, rebuild_index)
            n_papers = len(corpus.papers)
        else:
            index, n_chunks = shared_index
            n_papers = shared_papers
            print(f"[rag] {task.folder}: {task.cancer_type} / {task.target}")
        query_text = retrieval_query(task.cancer_type, task.target)
        pool = index.as_retriever(
            similarity_top_k=max(settings["top_k"] * 8, settings["top_k"])).retrieve(query_text)
        nodes = one_passage_per_paper(pool, settings["top_k"])
        if not nodes:
            raise RuntimeError(f"Retrieval returned nothing for {task.folder}")
        context = render_passages(nodes)
        hits = retrieved_meta(nodes)
        print(f"[rag] query: {query_text}")
        print(f"[rag] top {len(hits)} passages, context {len(context)} chars")
        for h in hits:
            score = f"{h['score']:.3f}" if h["score"] is not None else "?"
            print(f"    {score}  {h['text_kind']:<8}  {h['title'][:90]}")

        for g in cfg["gene_config"]:
            k, buf = g["n_genes"], g["gene_buffer"]
            prompt = build_prompt(template, task.cancer_type, k + buf, context)
            for m in cfg["models"]:
                cell = _response_cell(m["name"], task.target, task.cancer_type, k)
                for rep in _repeats_to_request(inf["nr_of_llm_repeats"], cell, used, n_have):
                    jobs.append(dict(
                        model=m["name"], provider=m["provider"], target=task.target,
                        cancer_type=task.cancer_type, k=k, gene_buffer=buf, repeat=rep,
                        prompt=prompt, query=query_text, retrieved=hits,
                        n_papers=n_papers, n_chunks=n_chunks,
                    ))
    return jobs


def select_models(cfg: dict, names: Optional[List[str]]) -> None:
    """Keep only the named models. Names must match config entries exactly."""
    if not names:
        return
    chosen = [m for m in cfg["models"] if m["name"] in names]
    known = [m["name"] for m in cfg["models"]]
    absent = [n for n in names if n not in known]
    if absent:
        raise ValueError(f"Model {absent} is not in the config. Configured: {known}")
    cfg["models"] = chosen


def run(cfg: dict, settings: dict, only_missing: bool = False, dry_run: bool = False,
        task_spec: Optional[str] = None, rebuild_index: bool = False) -> List[dict]:
    load_dotenv(cfg["root"] / ".env")
    inf = cfg["inference"]
    out_dir = settings["responses_dir"]
    for m in cfg["models"]:
        provider_cfg(m["provider"])

    jobs = plan(cfg, settings, only_missing, task_spec, rebuild_index)
    print(f"[rag] {len(jobs)} requests planned -> {display_path(out_dir)}"
          + (" (missing cells only)" if only_missing else ""))
    if dry_run or not jobs:
        by_model: Dict[str, int] = {}
        for j in jobs:
            by_model[j["model"]] = by_model.get(j["model"], 0) + 1
        for m, n in sorted(by_model.items()):
            print(f"    {m:<50} {n:>6}")
        return jobs

    out_dir.mkdir(parents=True, exist_ok=True)
    sems = {p: threading.Semaphore(provider_cfg(p)["max_parallel"]) for p in PROVIDERS}
    log_path = cfg["paths"]["logs_dir"] / f"failed_requests_rag_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    lock = threading.Lock()

    def one(job: dict) -> None:
        prov = provider_cfg(job["provider"])
        with sems[job["provider"]]:
            data = query(job["model"], job["prompt"], prov, os.getenv(prov["env_var"]),
                         structured=inf.get("structured_output", True),
                         temperature=inf.get("temperature"))
        now = datetime.now()
        data["request_meta"] = dict(
            model=job["model"], provider=job["provider"], prompt_id=settings["prompt_id"],
            n_genes=job["k"], gene_buffer=job["gene_buffer"], repeat=job["repeat"],
            cancer_type=job["cancer_type"], target=job["target"],
            knowledge_packs=False, rag=True,
            doc_scope=settings["doc_scope"], text_mode=settings["text_mode"],
            top_k=settings["top_k"], embed_model=settings["embed_model"],
            chunk_size=settings["chunk_size"], chunk_overlap=settings["chunk_overlap"],
            n_papers=job["n_papers"], n_chunks=job["n_chunks"],
            retrieval_query=job["query"], retrieved=job["retrieved"],
            prompt=job["prompt"], timestamp=now.isoformat(timespec="seconds"))
        name = response_filename(job["model"], settings["prompt_id"], job["k"], job["repeat"],
                                 job["cancer_type"], job["target"], now)
        (out_dir / name).write_text(json.dumps(data, indent=2), encoding="utf-8")

    pool = sum(p["max_parallel"] for p in PROVIDERS.values())
    failed = 0
    with ThreadPoolExecutor(max_workers=pool) as ex:
        futures = {ex.submit(one, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as e:
                failed += 1
                job = {k: v for k, v in futures[fut].items() if k not in ("prompt", "retrieved")}
                with lock:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({**job, "reason": str(e)}) + "\n")
            if i % 50 == 0 or i == len(jobs):
                print(f"[rag] {i}/{len(jobs)} done, {failed} failed")
    if failed:
        print(f"[rag] {failed} requests failed (see {display_path(log_path)}); "
              "rerun with --only-missing.")
    return jobs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None)
    p.add_argument("--task", default=None,
                   help="One context-document task: index, folder name, or slug. "
                        "Default: all 18 tasks.")
    p.add_argument("--doc-scope", choices=_SCOPES, default=None,
                   help="task: this task's papers; all: every task folder (default: config)")
    p.add_argument("--text-mode", choices=_TEXT_MODES, default=None,
                   help="full, abstract, or both (default: config)")
    p.add_argument("--top-k", type=int, default=None, help="Passages retrieved per task")
    p.add_argument("--rebuild-index", action="store_true",
                   help="Re-embed even when a matching index is already stored")
    p.add_argument("--model", action="append", default=None,
                   help="Query only this configured model name. Repeat to include several. "
                        "Default: inference_rag.models (else every model in the config).")
    p.add_argument("--only-missing", action="store_true",
                   help="Skip cells that already have nr_of_llm_repeats saved responses. "
                        "Checks those files before embedding, and indexes only tasks "
                        "that still need requests.")
    p.add_argument("--dry-run", action="store_true",
                   help="Retrieve and list requests, send nothing")
    a = p.parse_args()
    cfg = load_config(a.config)
    select_models(cfg, a.model or (cfg.get("inference_rag") or {}).get("models"))
    run(cfg, _rag_settings(cfg, a), a.only_missing, a.dry_run, a.task, a.rebuild_index)


if __name__ == "__main__":
    main()
