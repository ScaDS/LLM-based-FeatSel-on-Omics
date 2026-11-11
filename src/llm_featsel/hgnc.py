"""
HGNC reference lookups shared by the error analysis (phase 2a) and the ML
evaluation (phase 2b).

    classify_gene()                 why was an LLM gene string not a dataset column?
                                    (hallucinated / valid HUGO / alias / malformatted)
    HGNCReference.resolve_to_column map an alias, deprecated or malformatted string onto
                                    the dataset column holding that gene
    resolve_gene_list()             apply resolve_to_column to a ranked list, keeping rank order

HGNC complete set:
    https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
"""

import re
from functools import lru_cache
from typing import List, Tuple
from pathlib import Path

import pandas as pd

from llm_featsel.config import display_path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Category labels
CAT_HALLUCINATED  = "A_hallucinated"
CAT_VALID_HUGO    = "B_valid_hugo_missing_in_data"
CAT_WRONG_ALIAS   = "C_wrong_alias_or_deprecated"
CAT_MALFORMATTED  = "D_malformatted_symbol"

# Human-readable short labels for display
CAT_LABELS = {
    CAT_HALLUCINATED : "Hallucinated or invalid symbol",
    CAT_MALFORMATTED : "Valid, but malformatted",
    CAT_WRONG_ALIAS  : "Synonym or deprecated",
    CAT_VALID_HUGO   : "Valid, missing in TCGA",
}

# Detail sub-types within category C
DETAIL_DEPRECATED = "deprecated_symbol"
DETAIL_ALIAS      = "alias_symbol"
DETAIL_WITHDRAWN  = "withdrawn_entry"


# ---------------------------------------------------------------------------
# HGNC reference
# ---------------------------------------------------------------------------

class HGNCReference:
    """
    Loads the HGNC complete set TSV and exposes fast lookup methods.

    Lookup tables built:
        approved_symbols        : set  – all current approved HUGO symbols (uppercase)
        prev_to_current         : dict – deprecated prev_symbol → first approved symbol listing it
        alias_to_current        : dict – alias_symbol → first approved symbol listing it
        withdrawn_symbols       : set  – symbols from withdrawn entries
        prev_to_approved        : dict – prev_symbol  → set of ALL approved symbols listing it
        alias_to_approved       : dict – alias_symbol → set of ALL approved symbols listing it
        approved_to_other_names : dict – approved symbol → its prev + alias symbols

    The *_to_current tables keep the first match (used for classification); the
    *_to_approved sets expose ambiguity, so resolve_to_column() can refuse to guess.
    """

    def __init__(self, hgnc_path: Path):
        print(f"[HGNC] Loading reference from: {display_path(hgnc_path)}")
        self._df = pd.read_csv(hgnc_path, sep="\t", low_memory=False, dtype=str)
        self._df.fillna("", inplace=True)
        self._build_lookups()
        print(f"[HGNC] Loaded {len(self._df):,} records.")
        print(f"[HGNC]   Approved symbols  : {len(self.approved_symbols):,}")
        print(f"[HGNC]   Deprecated mapped : {len(self.prev_to_current):,}")
        print(f"[HGNC]   Aliases mapped    : {len(self.alias_to_current):,}")
        print(f"[HGNC]   Withdrawn entries : {len(self.withdrawn_symbols):,}")

    def _build_lookups(self):
        self.approved_symbols: set[str]                   = set()
        self.prev_to_current: dict[str, str]              = {}
        self.alias_to_current: dict[str, str]             = {}
        self.withdrawn_symbols: set[str]                  = set()
        self.prev_to_approved: dict[str, set[str]]        = {}
        self.alias_to_approved: dict[str, set[str]]       = {}
        self.approved_to_other_names: dict[str, set[str]] = {}

        for row in self._df.to_dict("records"):
            symbol = row.get("symbol", "").strip().upper()
            status = row.get("status", "").strip()

            if not symbol:
                continue

            if "withdrawn" in status.lower():
                self.withdrawn_symbols.add(symbol)
                continue  # withdrawn entries don't go into approved

            # Approved entry
            self.approved_symbols.add(symbol)
            other_names = self.approved_to_other_names.setdefault(symbol, set())

            # Previous / deprecated symbols  (pipe-separated)
            for prev in row.get("prev_symbol", "").split("|"):
                prev = prev.strip().upper()
                if prev:
                    self.prev_to_current.setdefault(prev, symbol)
                    self.prev_to_approved.setdefault(prev, set()).add(symbol)
                    other_names.add(prev)

            # Alias symbols (pipe-separated)
            for alias in row.get("alias_symbol", "").split("|"):
                alias = alias.strip().upper()
                if alias:
                    self.alias_to_current.setdefault(alias, symbol)
                    self.alias_to_approved.setdefault(alias, set()).add(symbol)
                    other_names.add(alias)

    def lookup(self, token: str) -> tuple[str | None, str | None, str | None]:
        """
        Look up a single normalised token (already uppercase).

        Returns (category, detail, hgnc_approved_symbol) or (None, None, None) if no match.
        """
        t = token.upper()

        if t in self.approved_symbols:
            return CAT_VALID_HUGO, None, t

        if t in self.prev_to_current:
            return CAT_WRONG_ALIAS, DETAIL_DEPRECATED, self.prev_to_current[t]

        if t in self.alias_to_current:
            return CAT_WRONG_ALIAS, DETAIL_ALIAS, self.alias_to_current[t]

        if t in self.withdrawn_symbols:
            return CAT_WRONG_ALIAS, DETAIL_WITHDRAWN, t

        return None, None, None

    def _unambiguous_approved(self, token: str) -> str | None:
        """
        Return the single approved symbol *token* refers to, or None.

        An approved symbol refers to itself.  A prev/alias symbol counts only if
        it points at exactly one approved gene across both tables combined.
        """
        if token in self.approved_symbols:
            return token
        targets = self.prev_to_approved.get(token, set()) | self.alias_to_approved.get(token, set())
        if len(targets) == 1:
            return next(iter(targets))
        return None

    def resolve_to_column(self, raw_gene: str, columns: set[str]) -> str | None:
        """
        Map one raw LLM gene string onto a dataset column, or return None.

        Candidates come from extract_candidates() in priority order.  For each one:
          1. the candidate is itself a column               → malformatted-string rescue
          2. it names exactly one approved gene that is a
             column                                         → alias / deprecated rescue
          3. that approved gene is stored in the dataset
             under exactly one of its prev/alias names, and
             that name is not another gene's approved symbol → reverse lookup
        Ambiguous aliases and hallucinated strings return None.

        Args:
            raw_gene: gene string exactly as the LLM returned it.
            columns:  uppercase dataset column names.
        """
        for candidate in extract_candidates(raw_gene):
            if candidate in columns:
                return candidate

            approved = self._unambiguous_approved(candidate)
            if approved is None:
                continue
            if approved in columns:
                return approved

            stored_as = [
                name for name in self.approved_to_other_names.get(approved, ())
                if name in columns and name not in self.approved_symbols
            ]
            if len(stored_as) == 1:
                return stored_as[0]

        return None


def load_hgnc(hgnc_path: str | Path) -> HGNCReference:
    """
    Load the HGNC reference, failing loudly if the configured path does not exist.
    """
    path = Path(hgnc_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"HGNC reference not found: {path}. Download hgnc_complete_set.txt "
            f"(see README) or unset 'hgnc_path' in the config."
        )
    return HGNCReference(path)


# ---------------------------------------------------------------------------
# Candidate extraction
# ---------------------------------------------------------------------------

# Words that are obviously not gene symbols (LLM commentary tokens)
_COMMENTARY_STOPWORDS = {
    "repeated", "secondary", "primary", "high", "priority", "marker",
    "for", "as", "a", "and", "or", "the", "of", "in", "is", "node",
    "colonization", "invasion", "metastasis", "signaling", "pathway",
}

def _is_plausible_gene_token(token: str) -> bool:
    """
    Heuristic gate: is this short string worth looking up in HGNC?
    Rejects obvious non-symbols: very long strings, pure numbers, stopwords.
    """
    t = token.strip()
    if not t:
        return False
    if len(t) > 25:          # gene symbols are short
        return False
    if t.lower() in _COMMENTARY_STOPWORDS:
        return False
    if re.fullmatch(r'\d+', t):   # pure number
        return False
    # Must start with a letter
    if not t[0].isalpha():
        return False
    return True


def extract_candidates(raw_gene: str) -> list[str]:
    """
    Extract ordered list of candidate gene symbol strings from one raw LLM gene string.

    Priority order:
      1. Primary token  (text before first whitespace or '(')
      2. Hyphen-split parts of the primary token
      3. Content from parentheses (if plausible length / form)

    Returns deduplicated list preserving priority order.
    """
    raw = raw_gene.strip()
    seen: set[str] = set()
    candidates: list[str] = []

    def add(tok: str):
        t = tok.strip().upper()
        if t and t not in seen and _is_plausible_gene_token(t):
            seen.add(t)
            candidates.append(t)

    # --- Primary token: before first space or '('
    primary_match = re.split(r'[\s(]', raw)[0]
    add(primary_match)

    # --- Hyphen decomposition of primary token
    if '-' in primary_match:
        for part in primary_match.split('-'):
            add(part)

    # --- Parenthetical content
    for paren_content in re.findall(r'\(([^)]+)\)', raw):
        # Inside parens, take only the first token (before spaces / further punctuation)
        first_tok = re.split(r'[\s,;]', paren_content.strip())[0]
        add(first_tok)

    return candidates


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def classify_gene(raw_gene: str, hgnc: HGNCReference) -> dict:
    """
    Classify a single raw gene string.

    Returns a dict with keys:
        raw_gene, primary_candidate, matched_candidate,
        category, category_detail, hgnc_approved_symbol, match_path
    """
    candidates = extract_candidates(raw_gene)

    result = {
        "raw_gene"           : raw_gene,
        "primary_candidate"  : candidates[0] if candidates else raw_gene.strip().upper(),
        "matched_candidate"  : None,
        "category"           : CAT_HALLUCINATED,
        "category_detail"    : None,
        "hgnc_approved_symbol": None,
        "match_path"         : None,
    }

    if not candidates:
        return result  # nothing parseable → hallucinated

    primary = candidates[0]

    for i, candidate in enumerate(candidates):
        cat, detail, approved = hgnc.lookup(candidate)
        if cat is not None:
            result["matched_candidate"]    = candidate
            result["category"]             = cat
            result["category_detail"]      = detail
            result["hgnc_approved_symbol"] = approved
            # Describe how we found it
            if i == 0:
                result["match_path"] = "primary"
            elif '-' in primary and candidate in primary.split('-'):
                result["match_path"] = "hyphen_part"
            else:
                result["match_path"] = "parenthetical"
            break  # first match wins

    # Post-check: if a match was found but the raw string itself is not the
    # matched candidate, the LLM produced a structurally malformed string
    # (extra commentary, fused notation, parenthetical wrapping, etc.).
    # Promote to Category D regardless of the underlying match type (B or C);
    # category_detail already records what was found underneath.
    if result["category"] != CAT_HALLUCINATED:
        if raw_gene.strip().upper() != result["matched_candidate"]:
            result["category"] = CAT_MALFORMATTED

    return result


# ---------------------------------------------------------------------------
# Rank-preserving resolution of a whole gene list
# ---------------------------------------------------------------------------

def resolve_gene_list(gene_list: List[str],
                      hgnc: "HGNCReference | None",
                      gene_columns: set,
                      ) -> Tuple[List[str], List[Tuple[str, str]]]:
    """
    Replace gene strings that are not dataset columns with the column HGNC maps
    them onto, keeping the rank order. Unresolvable strings stay unchanged (and
    are later reported as missing). A resolved gene never duplicates a column
    already in the list: whichever occurrence ranks first is kept. Duplicates the
    LLM returned verbatim are left alone.

    Args:
        gene_list:    upper-case gene strings in rank order.
        hgnc:         HGNC reference, or None for exact matching only.
        gene_columns: upper-case gene columns of the dataset (target excluded).

    Returns:
        (new_gene_list, [(raw_string, resolved_column), ...])
    """
    if hgnc is None:
        return list(gene_list), []

    resolved_list:  List[str]             = []
    resolved_pairs: List[Tuple[str, str]] = []
    placed:          set = set()
    placed_resolved: set = set()

    for gene in gene_list:
        if gene in gene_columns:
            if gene in placed_resolved:
                continue
            resolved_list.append(gene)
            placed.add(gene)
            continue

        column = hgnc.resolve_to_column(gene, gene_columns)
        if column is None:
            resolved_list.append(gene)
            continue

        resolved_pairs.append((gene, column))
        if column not in placed:
            resolved_list.append(column)
            placed.add(column)
            placed_resolved.add(column)

    return resolved_list, resolved_pairs


@lru_cache(maxsize=2)
def cached_hgnc(path: str) -> HGNCReference:
    """One HGNC reference per process (worker processes load it once)."""
    return load_hgnc(path)
