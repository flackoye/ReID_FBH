# Global Working Guidance

## Default Mechanism Discipline

- By default, do not introduce new hashes or content digests, frozen contracts, baselines, or gates.
- Add one of these mechanisms only when there is a concrete failure scenario and the proposal explains why Git history, version numbers, primary keys, transactions, unique constraints, types, and ordinary tests are each insufficient or inapplicable to prevent that failure.
- Do not remove or weaken existing safety measures merely to simplify the system. This default governs new mechanisms; it does not invalidate safeguards or research controls that are already in force.
- Place new hard gates only at irreversible, cross-system, security-sensitive, or formal-release boundaries.
- Keep prerequisite and preflight checks proportionate. They must not displace the code execution, simulation, or measurement that provides the substantive evidence for the task.

# Project Instructions

## Research Governance

- Before issuing a research task, changing the research plan, implementing model code, or interpreting experiment results, read `On_Track.md`, `docs/RESEARCH_CHARTER.md`, and `docs/PROJECT_STATE.md`. Read `docs/RESEARCH_WORKFLOW.md` when defining tasks, learning requirements, experiments, literature work, compute use, or Git handoff.
- Treat those files as the project's source of truth. Resolve conflicts using the precedence recorded in `On_Track.md`, and update the documents when a verified result changes project state.
- Keep only one main `Txxx` task active. Do not publish a later task until the current task meets its written acceptance criteria.
- After T005, embed foundational learning in real engineering or research tasks. State what the user must learn, the required mastery level, and validation questions; do not turn basic learning into a click-by-click tutorial.
- Do not implement or present DERM, dual-entity tokens, reliability heads, multimodal extensions, JPM combinations, or other candidate methods as the chosen paper method before the applicable evidence gates in `docs/RESEARCH_CHARTER.md` pass.
- Do not tune against the official MoRe test identities. T006 must freeze a train-derived development split before baseline/model selection experiments.
- Distinguish smoke checks, diagnostic experiments, and formal experiments. Do not use smoke outputs as paper evidence.
- The user owns Git commits and pushes. Inspect and suggest the commit scope/message, but do not commit or push unless the user explicitly reverses this project rule.

## Academic Paper Retrieval and Reading

- When locating academic papers, prefer identifier-based, reproducible retrieval. Use the `paper-lookup` skill when it is available, select databases appropriate to the request, and report any material coverage gaps instead of silently treating an incomplete search as exhaustive.
- When the user asks for a complete reading or in-depth analysis, do not summarize from only the abstract, introduction, conclusion, search snippets, or a partial extraction.
- Inventory the source before analysis. For a PDF, record the page count and main section structure. For LaTeX, identify the root document and recursively follow relevant `\input` and `\include` files, bibliography sources, appendices, and referenced figure or table assets.
- Prefer LaTeX source for efficient, structure-aware reading of prose, equations, algorithms, labels, and citations. Use the compiled PDF to verify figures, tables, visual annotations, equation rendering, and final layout. When both are available, treat them as complementary sources rather than assuming either one is complete on its own.
- For PDF-only papers, first determine whether the PDF has reliable embedded text or requires OCR. Extract and read long papers section by section. Render and visually inspect pages when multi-column order, equations, tables, figures, captions, or extraction quality could affect the interpretation.
- Maintain a coverage ledger while reading long papers. Before answering, verify coverage of every main section and any relevant appendices, figures, tables, and supplementary material. Explicitly identify anything missing, unreadable, skipped as irrelevant, or not provided.
- Ground important claims in precise locations such as section names, page numbers, equation numbers, algorithm numbers, figure numbers, or table numbers when those identifiers are available. Clearly distinguish the paper's claims and evidence from the agent's own interpretation.
- If the available format prevents a reliable complete reading, request the missing LaTeX source package, compiled PDF, bibliography, figures, supplement, or a higher-quality text-searchable PDF as appropriate. Do not imply complete coverage when the evidence is partial.
