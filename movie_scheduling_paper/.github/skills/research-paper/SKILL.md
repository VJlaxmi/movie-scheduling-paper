---
name: research-paper
description: Research academic ideas, search peer-reviewed literature with consensus-style evidence synthesis, read and critique research papers, verify BibTeX citations, and write or revise LaTeX research manuscripts. Use whenever the user asks to explore a research idea, check novelty or prior art, find papers or scientific consensus on a claim, summarize or review a paper (PDF/arXiv/URL), check citations, or draft, edit, or peer-review sections of a research paper.
---

# Research Paper Skill

Structured workflow for **idea research**, **literature & consensus synthesis**, **paper reading/critique**, and **research paper writing/editing**.

## Core Guardrails (Always Enforce)

1. **Zero fabricated citations.** Never invent paper titles, authors, venues, years, DOIs, arXiv IDs, or BibTeX entries from memory. Every new citation must come from a live tool result (Consensus MCP if connected, `scripts/search_papers.py`, `web_search`, or `web_fetch`) or already exist in `latex/main.bib` / `latex_short/main.bib`.
2. **Zero fabricated numbers.** Every metric, baseline score, runtime, and statistical test (`p`-value, Friedman, Wilcoxon, HV/IGD) written into prose or tables must match files in `experiments/` or code/logs verified in the current workspace.
3. **Plain, crisp synthesis.** Lead with concrete findings, explicit evidence balance, and actionable trade-offs. Define domain jargon briefly when helpful.

---

## Mode 1: Idea Research & Novelty Validation

Use when the user proposes a new research idea, algorithm variant, hypothesis, or extension.

1. **Frame the hypothesis**: Restate the idea as a testable research question (problem, mechanism, expected gain, and falsification condition).
2. **Map prior art**: Run a literature search (see Mode 2) covering both the exact domain (e.g., movie scene scheduling, talent scheduling, matheuristics, adaptive operator selection) and adjacent optimization/ML fields.
3. **Novelty & gap matrix**:
   - What already exists and how close is it?
   - What specific gap does this idea close (formulation, decomposition, operator design, theoretical guarantee, scalability, or empirical setting)?
   - What is the strongest skeptical objection a reviewer will raise?
4. **Present concrete options**: Give 2–3 well-defined directions with pros, cons, implementation/compute cost, and expected publishability impact so the user can choose cleanly.

---

## Mode 2: Literature Search & Consensus-Style Evidence Synthesis

Use when the user asks "what does the research say about X?", "find papers on Y", or needs related work / citations.

### Search Tool Priority
1. **Consensus MCP** (if connected in the session): query Consensus first for peer-reviewed ranking and study-level metadata.
2. **Bundled academic search script** (zero dependencies, queries **OpenAlex**, **arXiv**, and **Semantic Scholar**):
   ```powershell
   py .github\skills\research-paper\scripts\search_papers.py "your query" --sources openalex arxiv --limit 8
   ```
   *(Use `python3` instead of `py` on macOS/Linux.)*
   Useful flags:
   - `--sources openalex arxiv semantic_scholar` (default: `openalex arxiv`)
   - `--limit 10` (results per source before deduplication)
   - `--year-from 2018` (filter recent papers)
   - `--bibtex` (emit verified BibTeX entries ready for `main.bib`)
   - `--json` (machine-readable output)
3. **`web_search` / `web_fetch`**: use to check specific arXiv abstracts, publisher pages, or recent conference proceedings not yet indexed.

### Consensus Synthesis Format
When answering an empirical or methodological question across papers:
- **Consensus verdict**: State clearly whether the retrieved evidence is *strong agreement*, *mixed / context-dependent*, or *sparse*.
- **Evidence breakdown**: Group key papers into **Supporting**, **Mixed / Conditional**, and **Contradicting / Limitations**, with author, year, venue, citation count, and one-sentence finding.
- **Takeaway for our paper**: State what claim we can safely make and how to cite it.

---

## Mode 3: Reading & Critiquing a Paper

Use when the user shares a PDF, arXiv link, local file, or asks to review a draft/related paper.

Extract and report concisely:
1. **Problem & Setting**: Exact formulation, objectives, constraints, and scale tested.
2. **Core Method**: Main algorithmic or theoretical idea (what is actually new vs. standard).
3. **Empirical Evidence**: Benchmarks/datasets, baselines compared, metrics, statistical tests, and headline results.
4. **Weaknesses & Threats to Validity**: Missing baselines, small instance sizes, unverified assumptions, hyperparameter sensitivity, or weak statistical testing.
5. **Relevance to Our Work**: How to position against it in `2_related_work.tex` or whether to adopt an evaluation/baseline idea.

### Reviewer-2 Audit (When Reviewing Our Own Manuscript)
Score and flag concrete issues across:
- **Claim vs. Evidence**: Does any claim in Abstract/Intro/Conclusion overstate `experiments/` results?
- **Mathematical Consistency**: Are symbols, indices, sets, and objective definitions consistent across `3_methodology.tex`, algorithms, and code in `bdm_aos/`?
- **Experimental Rigor**: Seeds, statistical tests (`friedman_test.json`, `wilcoxon_tests.csv`), hypervolume/IGD (`hv_igd_metrics.csv`), ablation coverage, and runtime fairness.
- **Presentation**: Clarity, figure/table legibility, citation completeness, and page/style compliance (`neurips_2025.sty`).

---

## Mode 4: Writing & Editing Research Papers

### Repository Map (This Project)
- Full manuscript: `latex/main.tex`, `latex/main.bib`, `latex/Sections/0_abstract.tex` through `appendix.tex`, `latex/figures/`
- Short manuscript: `latex_short/main.tex`, `latex_short/main.bib`, `latex_short/Sections/`, `latex_short/figures/`
- Empirical ground truth: `experiments/results.csv`, `experiments/summary.csv`, `experiments/friedman_test.json`, `experiments/wilcoxon_tests.csv`, `experiments/hv_igd_metrics.csv`
- Implementation: `bdm_aos/`

*(When working in another paper repo, inspect its `*.tex`, `*.bib`, and results folders first.)*

### Writing Standards
1. **Read before writing**: Inspect the target `.tex` section, adjacent sections, `main.bib`, and matching `experiments/` data before editing so notation, terminology, and numbers stay consistent.
2. **Section discipline**:
   - **Abstract**: Problem, gap, method (2–3 concrete components), quantitative headline result, takeaway.
   - **Introduction**: Motivation -> concrete limitations of prior work -> key insight -> bulleted contributions (every bullet backed by a section/result).
   - **Related Work**: Organize thematically by method family, not paper-by-paper summaries; end each theme with how our approach differs.
   - **Methodology**: Define notation before first use; clearly separate formal problem formulation, algorithm design, and complexity/design rationale.
   - **Experiments & Discussion**: State research questions (RQ1, RQ2, ...), exact setup, fair baselines, statistical significance, and honest discussion of where the method loses as well as wins.
   - **Limitations**: Specific, technical, and honest (not generic boilerplate).
3. **BibTeX hygiene**:
   - Check `main.bib` before adding a key to avoid duplicates.
   - Use stable `authorYYYYkeyword` keys (e.g., `cheng1993talent`).
   - Verify every `\cite{...}` / `\citep{...}` / `\citet{...}` key exists in `main.bib`.
4. **LaTeX verification**: If `latex` skill or `pdflatex`/`latexmk`/`bibtex` is available, compile and check for undefined citations, broken references, or overfull boxes after substantive edits.
