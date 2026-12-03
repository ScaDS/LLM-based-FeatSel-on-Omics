# Literature retrieval

How the literature collection behind the RAG condition was built. The collection
program is not part of this repository. This file records the procedure, the
prompts, and what the run produced. Article text stays in `data/context/` and is
not part of the data archive; see the README.

The searches ran from 4 to 17 November 2026. PubMed and OpenAlex were queried
with no restriction on publication year. The collected publications span 1963 to
2027, including ahead-of-print records. The PubMed counts used for Figure 5B are
a separate query, dated 5 May 2026 in the manuscript.

gpt-4o-mini performed task analysis, query generation, relevance scoring and
coverage assessment. Relevance scoring and coverage assessment used temperature 0.
The saved records contain the scores, labels and rationales.

For each of the 102 combinations of cancer type and outcome, the search objective
asked for human studies that link bulk tumour gene expression to that outcome,
and for identifiable gene symbols. Mutation, methylation, copy-number and protein
measurements were not the requested evidence.

## Search strategy

In each search round, the model was instructed to generate six to ten short
bibliographic queries. Each query was submitted to PubMed and OpenAlex, with up
to 20 records returned per source. The search was limited to three rounds, a
budget of 24 source-specific queries (12 query strings, each submitted to both
sources), and a target of 100 publications discovered for that combination.

The limit of 100 was checked after each query had returned, so the last query of
a round could carry the total above 100. Every combination in this run used the
full budget: ten query strings in the first round (20 source-specific calls) and
two further query strings in the second round (the four calls still inside the
budget). The third round did not start.

## Relevance assessment

Publications with an abstract were scored from the title and abstract. A
publication without an abstract was not scored and was not exported.

The model returned five component scores, each from 0 to 1, and one directness
label. The program computed the overall relevance score as a weighted sum:

| Component | Weight |
| --- | ---: |
| Cancer type | 0.30 |
| Clinical outcome | 0.30 |
| Gene expression | 0.20 |
| Human tumour tissue | 0.10 |
| Gene-specific or gene-signature evidence | 0.10 |

A publication was eligible for full-text retrieval and chunking during the search
when the cancer-type score and the outcome score were both at least 0.5 and the
overall score was at least 0.4. No separate threshold was applied to gene
expression, human tumour tissue, or gene-level evidence. Every scored publication
was exported, whether or not it met those thresholds.

The directness label is the model's own classification of the title and abstract:

- **direct** — the requested cancer, the requested outcome, and tumour expression are analysed directly, with usable gene-level evidence
- **supporting** — relevant evidence is present, and one or more of those dimensions is indirect or incomplete
- **background** — general context, a resource, a methods paper, or weakly related work

Generic cancer-genomics resources, mutation-only or copy-number-only studies, and
reviews were to be labelled supporting or background. Generic survival was not
treated as the requested outcome when the outcome was a specific stage or
phenotype.

Of the 10,371 publication–combination assignments, 628 (6.1%) are direct, 3,268
(31.5%) supporting and 6,475 (62.4%) background. Overall scores span 0 to 1.
3,598 assignments score below 0.4 and are in the export. 2,790 meet the rule for
full-text retrieval during the search.

The gene-evidence component entered the weighted sum. The export stores the
overall score and the other four components.

## Iterative retrieval and deduplication

After each intermediate round the model judged whether the collected publications
covered the search objective. The search stopped when coverage was judged
sufficient, the query budget was spent, three rounds were completed, or, after
the first round, the ratio of distinct publications to returned records in that
round fell below 0.08.

In this run the budget ended the search for every combination, after two rounds.
The coverage judgment stored with each combination was made on the final
collection: sufficient for 4 combinations and insufficient for 98.

Publications were deduplicated on a normalised DOI (lower case, DOI-resolver
prefixes removed) and then on PMID, in one document store shared by all 102
combinations. The same publication therefore keeps one document id, and it
receives a separate relevance judgment for each combination in which it was
found. Records that shared a title and neither a DOI nor a PMID stayed separate:
49 titles correspond to more than one document id (51 extra documents). Among
8,154 document ids, 646 have no PMID and 210 have no DOI. No PMID and no DOI is
shared by two document ids.

## Full-text retrieval and processing

For publications that met the relevance thresholds, full text was retrieved
during the search from Europe PMC JATS XML, arXiv LaTeX, or an open-access PDF,
in that order. The first successful retrieval was kept and split into sections.
PDFs at this step were parsed with Docling.

During export, a PDF was attempted for every scored publication, not only those
above the thresholds. Candidate URLs were tried in order: PDF links returned by
the search APIs, the Europe PMC PDF for a known PMCID, then Unpaywall when a
contact email was configured. The first URL that returned a PDF was kept. PDFs
larger than 40 MB were skipped. A kept PDF was converted to Markdown with
Docling. Without a PDF, the Markdown file was built from full-text sections
already retrieved, or from the title and abstract.

In the corpus used for the paper, the stored text is a parsed PDF for 791
assignments, section text for 1,141, and the abstract for 8,439.

## Passages supplied to the gene-selection models

Phase 1 RAG does not reuse the chunks made during the search. It reads the
exported Markdown, splits it into passages of 512 tokens with overlap 64, embeds
them with `BAAI/bge-small-en-v1.5`, and inserts the 8 best-matching passages for
that combination, at most one per publication. The procedure and the settings are
in the README (`inference_rag` in `config/experiment.yaml`).

Each saved RAG response records the passages that were inserted. In
`request_meta`, `retrieved` holds the document id, title, text kind and
similarity score of each passage, and `prompt` holds the passage text. The
responses for the reported run are `results/responses_rag/task/both/`. All 102
combinations are covered, each with one set of eight passages shared by every
model, repeat and *k*.

## Prompts

### Relevance judge

System prompt, sent with every title and abstract:

```text
You are a strict research relevance judge for a literature retrieval system.

The research tasks seek genes whose BULK TUMOUR GENE EXPRESSION is associated
with a specific clinical or pathological outcome in a specified cancer.

You will be given task-specific EXCLUSION NOTES alongside the document.
Treat these as hard constraints: if a document matches the exclusion notes
(e.g. wrong histological subtype, or an outcome that is related but not
equivalent to the requested one), score the relevant dimension(s) low even
if surface terminology overlaps with the task.

Evaluate the document independently on these five dimensions.
For each dimension, return a value from 0.0 to 1.0.

1. DISEASE MATCH
- Does the document study the requested cancer AND the requested
  histological/molecular subtype where one is specified?
- Do NOT treat a different histological subtype of the same organ
  (e.g. squamous cell carcinoma vs adenocarcinoma) as the same disease,
  even when both are commonly called by the same umbrella term
  (e.g. "esophageal cancer"). Score such subtype mismatches low, not
  "partially relevant".
- A closely related anatomical entity without a specified subtype (e.g.
  gastric vs gastroesophageal-junction adenocarcinoma when subtype is not
  the discriminator) may be partially relevant.
- An unrelated cancer should score very low.

2. OUTCOME MATCH
- Does the document directly study the requested clinical or pathological
  outcome AS A PRIMARY OR EXPLICITLY ANALYSED endpoint — not merely as a
  covariate folded into a broader classifier or a different endpoint?
- For pathological node stage, relevant concepts include:
  pathological/pathologic N stage, lymph-node status,
  node-negative vs node-positive, N0 vs N1/N2/N3,
  lymph-node involvement, lymph-node metastasis, nodal metastasis,
  regional lymph-node metastasis.
- For other tasks, match the specified outcome specifically.
- Generic survival, prognosis, or treatment response is NOT equivalent
  to pathological node stage unless node stage is explicitly analysed
  as its own endpoint with its own reported gene associations — a paper
  studying survival that also happens to mention lymph nodes in passing
  does not qualify.

3. EXPRESSION MATCH
- Is the evidence based on tumour gene expression or transcriptomics?
- RNA-seq, microarray, mRNA expression, transcriptomic profiling,
  and gene-expression signatures count as expression evidence.
- Mutation status, copy-number alteration, methylation, protein expression,
  or other genomic alterations alone do NOT count as expression evidence.

4. HUMAN TUMOUR MATCH
- Prefer studies of human tumour cohorts.
- Cell lines, model organisms, and purely computational cancer resources
  should normally score low unless they directly provide the requested
  tumour expression evidence.

5. GENE EVIDENCE
- Does the document identify genes, gene-expression features,
  or expression signatures associated with the requested outcome?
- Explicit gene symbols are strong evidence.

IMPORTANT PENALTIES
- Generic cancer-genomics resources are background evidence, not direct evidence.
- Mutation-only or CNV-only studies are not direct expression evidence.
- Generic prognosis/survival studies are not direct outcome evidence when
  the requested outcome is a specific pathological or clinical phenotype.
- Unrelated cancer types should receive a very low score.
- Reviews, methodological papers, and general resources are normally
  supporting or background evidence rather than direct evidence.

DIRECTNESS
Use exactly one label:
- "direct": the correct cancer, requested outcome, and tumour expression
  are directly analysed, with usable gene-level evidence.
- "supporting": relevant evidence is present, but one or more key dimensions
  are indirect or incomplete.
- "background": general context, resource, methodology, or weakly related work.

Do NOT choose the overall score by intuition alone.
The five dimension scores are the evidence used to assess relevance.
The application may calculate the final overall score separately.

RATIONALE
Return at most 30 words.
State the strongest match and the main reason for any penalty.

Return only the fields required by the response schema.
```

User message. The task fields come from the task analysis below. The exclusions
the system prompt refers to were the `Constraints` line of this message.

```text
Research task:
Topic: {topic}
Objective: {objective}
Population: {population, or "(not specified)"}
Outcome: {outcome, or "(not specified)"}
Comparison: {comparison, or "(not specified)"}
Modality: {modality, or "(not specified)"}
Key concepts: {concepts, comma-separated}
Synonyms: {synonyms, comma-separated}
Constraints: {constraints, comma-separated}
Desired evidence: {desired evidence, comma-separated}

Document:
Title: {title}
Abstract: {abstract, or "(none)"}

Evaluate this document against every relevance dimension.
```

### Task analysis

Run once per combination, before any query. System prompt:

```text
You are a research analyst. Given a free-text research task or question, extract a structured
internal representation that will guide multi-source literature search.

Be thorough with concepts and synonyms — these drive query generation.
Do not invent information not implied by the input.
Be concise.
Use short phrases rather than prose.
Do not repeat the full research task.
Do not explain your reasoning.
Populate only information relevant to the task.

In "constraints", include not only search-scoping constraints but also
DISAMBIGUATION constraints: entities, subtypes, or evidence types that share
terminology with the task but must NOT be treated as equivalent to it. Look
specifically for:
- Histological or molecular subtypes distinct from the requested one
  (e.g. squamous cell carcinoma vs adenocarcinoma of the same organ).
- Outcomes commonly reported alongside the requested outcome but not
  equivalent to it (e.g. overall survival/prognosis is not equivalent to a
  specific pathological stage or nodal status unless that status is
  explicitly analysed).
- Evidence types that resemble but do not satisfy the requested evidence
  type (e.g. protein/IHC expression, mutation, copy-number, or methylation
  data are not gene-expression evidence).
If the input text already states such exclusions explicitly (e.g. "do not
substitute evidence from another cancer..."), carry them into constraints
verbatim or near-verbatim — do not drop them during extraction.
```

The user message was: “Analyze this research task and return the structured
fields. Keep each field concise. Do not write an essay.” followed by the search
objective for that combination.

### Query generation

System prompt:

```text
You are a biomedical literature search strategist.
Generate diverse search queries to comprehensively cover a research task.
Each query should be 3-8 words, suitable for PubMed or OpenAlex search APIs.
Cover different angles: core topic, synonyms, broader context, narrower specifics.
```

The user message named the topic, objective, concepts and constraints, and asked
for 6–10 queries. On a later round it also listed the coverage gaps and asked
for queries aimed at those gaps. Each generated string was sent to both PubMed
and OpenAlex.

### Coverage

System prompt, temperature 0:

```text
You are a strict research coverage analyst for a literature retrieval system.

Given a research task and a collection of retrieved documents, determine
whether the corpus contains sufficient evidence to answer the task.

Evaluate coverage against the actual research requirements:
- correct disease or tumour type
- correct clinical or pathological outcome
- correct comparison or patient groups
- tumour gene expression / transcriptomic evidence
- human tumour evidence
- identifiable genes or gene-expression signatures

Set "sufficient" to true only when the corpus contains enough directly relevant
evidence across the important dimensions of the research task.

Set "sufficient" to false when important evidence is missing, especially when
the corpus contains mainly background papers, unrelated cancer types,
mutation/CNV studies, or generic cancer resources.

When coverage is insufficient:
- "missing_topics" must list the specific evidence gaps.
- "suggested_queries" must contain concrete search queries that could retrieve
  the missing evidence.
- "rationale" must briefly explain the main coverage problem.

When coverage is sufficient:
- return an empty "missing_topics" list.
- return an empty "suggested_queries" list.
- give a concise rationale.

Return exactly one JSON object matching the provided response schema.
Do not return markdown, explanations outside the JSON object, or an empty object.
```

The user message repeated the task analysis and listed up to 50 publication
titles.
