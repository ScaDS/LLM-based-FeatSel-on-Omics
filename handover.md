# Handover: session of 2026-11-24 (desktop, WSL)

Context for the next Claude Code session on this repository. Read CLAUDE.md and
README.md first; this file only records what changed today and what is open.
Delete it before merging `hpc-runs` into `main`.

## Git state

- `main` (pushed, `origin/main` = `a6b19c5`): tasks 1+2 and the RAG gap fill.
- `hpc-runs` (branched from `main`, partly pushed; push `0bbdf40` first):
  HPC setup + fresh forward selection. Not merged into `main` yet; the user reviews first.

| Commit | Branch | Content |
|---|---|---|
| `4ee2804` | main | Expert5, expert symbol revision, revised expert figures (tasks 1+2) |
| `3b35425` | main | Merge of `eb3cb67` (collaborator's RAG `--only-missing` fix, issue #2) |
| `a6b19c5` | main | Phase 2 + figures rerun with the completed RAG corpus |
| `ce30a36`, `79346c2` | hpc-runs | Split runs (`--part/--merge`), `LLMFS_DATA_ROOT`, `extends:` configs, `hpc/` scripts |
| `eea22a7`, `4977a19` | hpc-runs | Slurm `run_time` from test jobs (forward selection 3 h, TabPFN 2 h) |
| `0bbdf40` | hpc-runs | Fresh forward selection k = 1..20 merged; phase 2b (LogisticRegression) + figures rerun |

## Data / results NOT in git (must be moved to the laptop or the archive)

`data/` and `results/` are gitignored. On the desktop they hold, beyond the Nextcloud archive:

- `data/baselines/forward_selection.json` (NEW: 101 lists x 20 genes from Barnard),
  `forward_selection_meta.json` (CV AUC per step, timing, versions),
  `forward_selection_parts/` (34 part files), `forward_selection_k10_2026-11.json`
  (old 10-gene lists, kept for comparison). **Not yet uploaded to Nextcloud.**
- `data/baselines/expert_gene_selections.json`: revised (see below); already on
  Nextcloud (checked byte-identical, sha256 prefix `96be49d9774942b9`).
- `results/`: re-downloaded from Nextcloud (includes 326 filled RAG answers), then
  regenerated locally (`evaluation/LogisticRegression`, `response_analysis`, `figures`).
  Everything under `results/evaluation` and `results/figures` can be regenerated with
  `make reproduce` once `data/` is complete. Logs of today's runs: `results/logs/*2026-11-24*`.

## What was done (tasks from the user, in order)

1. **Expert5 baseline.** Already in the expert JSON; phase 2b + figures rerun.
   14 expert problems, 104 tests (7 better, 1 worse than random).
   Expert symbols that are not HGNC symbols were replaced by a representative
   family member, original kept in `symbol_original`: ALDH1 -> ALDH1A1,
   COL1A -> COL1A1 (2 lists), DNMT3 -> DNMT3A; IFI40 left as is (counts as missing).
   Documented in `data/README.md`. Decision: no extra alias matching of LLM answers
   beyond the existing pipeline.
2. **Figures.**
   - Fig. 4a: row "Expert*" + footnote "Expert lists exist for only 14 of 99 ...".
   - New `supplement/S_expert_gene_overlap` (notebook 02): top 20 expert-survey genes;
     one column per expert (lists containing the gene / lists of that expert) + "LLM"
     and "LLM (RAG)" (mean selection frequency over the expert problems, exact symbols).
   - `S_expert_comparison_lines`: one column per expert, its own 2-4 problems as rows,
     own y-range per panel, LLMs bundled into without / with RAG (mean +- SD).
   - Fix in `plotting/common.save()`: keep matplotlib's default bbox artists
     (figure-level text/legends were cropped).
3. **RAG gap fill (issue #2, collaborator).** 326 missing RAG answers filled; every
   RAG cell has 3 answers (6,120 RAG, 19,890 responses). RAG family: 1,975 tests
   (393 better, 163 worse). README updated.
   Correction (laptop, 2026-11-24): the desktop run used all 2,321 Qwen RAG answers from
   Nextcloud (first 3 per cell by timestamp) instead of the seed-42 downsampled set
   (`results/logs/rag_response_cleanup_2026-11-23.*`); 158 -> 163 worse after rerunning
   with the documented set. Apply the cleanup script (`--apply`) on the desktop and
   remove the 791 files from the Nextcloud archive.
4. **Forward selection k = 1..20 (task 3)**, fresh on Barnard (34 jobs x 26 cores,
   median 15 min per dataset, max 61 min per job). Findings:
   - PFS (30/31) and TMB (32/32) reproduce the old lists' first gene -> procedure is stable.
   - M-stage (0/17) and N-stage (8/21) differ: the old lists were apparently built on
     an earlier version of those datasets. Forward-selection z (k <= 10) rises for
     M-stage 1.07 -> 2.11, N-stage 2.16 -> 2.54; PFS/TMB unchanged. Worth telling
     whoever built the old lists and noting in the methods.
   - Head and Neck M-stage: 1 positive sample -> no list (phase 2b skips it anyway).
   - All LLM/RAG/random/expert values unchanged by this (verified).
5. **TabPFN (task 4)**, phase 2b without forward selection, on Capella
   (`config/hpc_tabpfn.yaml`, 17 single-GPU jobs x 6 datasets x 6 workers).
   Test: 1 small dataset in 198 s (3.6x faster per fit than the desktop GPU).
   **Status at handover: the user planned to submit the full run right after the
   test; whether it was submitted / finished was not confirmed in this session.
   Check on Capella (`squeue`, `$LLMFS_DATA_ROOT/results/logs/slurm/`). Not merged.** Next: copy `results/evaluation/TabPFN/parts/` into the
   local repo (workspace is `$LLMFS_DATA_ROOT` on horse), then
   `python -m llm_featsel.phase2b_ml_evaluation --config config/hpc_tabpfn.yaml --merge`
   and `make figures CONFIG=config/hpc_tabpfn.yaml` (figures -> `results/figures_TabPFN/`).

## Code changes worth knowing (branch hpc-runs)

- `phase2b_ml_evaluation`: `--part I --total-parts N` (round-robin over sorted
  datasets; parts in `<evaluation_dir>/parts/`), `--merge` (checks completeness,
  then statistics). Identical gene sets evaluated once per dataset (LogisticRegression
  outputs verified identical, ~11 % fewer evaluations). `evaluation.baselines`
  selects forward_selection / expert; `evaluation.tabpfn_workers` = processes per GPU;
  `--n-jobs` overrides it.
- `build_forward_selection`: default k = 20, same `--part/--merge` scheme,
  resumable parts, writes `_meta.json`.
- `config.py`: `extends:` (a config overrides parts of another);
  `LLMFS_DATA_ROOT` moves all data/results paths (HPC workspace), prompts/config stay.
- `hpc/`: `_env.sh` (account `p_scads_autoencodix`, reads `.env`), `setup_env.sh`
  (one shared .venv in $HOME for all clusters), `test_*.sh`, `submit_*.sh`, README.
  Jobs read `.env` at run time (TabPFN token never in job scripts).

## Environment notes

- Desktop (WSL, RTX 5060 Ti): torch > 2.10 segfaults with the installed driver
  (UMD 620.70 vs KMD 621.14); `torch==2.10.0+cu128` works (same as the radio-gaga
  `acestep` project). Not pinned in pyproject; noted in README. User does not want
  driver/WSL updates.
- TabPFN 10.2.0 needs `TABPFN_TOKEN` (in `.env`, gitignored) for the weights download.
- Measured speeds: LogisticRegression phase 2b ~3 min (12 cores); TabPFN ~0.8 s per
  fit locally (6 workers on one GPU: 3.4 fits/s), ~70x slower per fit than LR.
  TabPFN forward selection was assessed hypothetically only (~4,000 GPU-h for all
  genes; ~25-30 GPU-h with a 100-gene pre-filtered pool); not implemented.
- `gh` is authenticated as jan-forest on the desktop (credential helper set globally).

## Open items

1. Merge TabPFN parts once the Capella jobs are done (see 5.), review figures.
2. Upload the new forward-selection files (`data/baselines/forward_selection*.json`,
   parts) to the Nextcloud/Zenodo data archive.
3. Review branch `hpc-runs`, then merge into `main` (delete this file first).
4. Manuscript: note the M/N-stage forward-selection change, the expert symbol
   revision, the RAG gap fill; README "Notes for reviewers" may need a line on the
   forward-selection rebuild.
