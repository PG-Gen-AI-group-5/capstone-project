# Submission checklist (due 30 Nov 2026)

| Item | What it is | Where |
|---|---|---|
| A. Report PDF | 12 pages in the course order: cover, team contribution table (with page numbers), table of contents, problem statement, objectives, proposed methodology, experiments and implementation, results, concluding remarks. Main content is sections 4–9, pages 4–12. | [report/Agentic_Swing_Trade_Report.pdf](../report/Agentic_Swing_Trade_Report.pdf) |
| B. Presentation | 17 slides in the same order as the report; 6 members × 2 minutes; speaker notes on every slide naming the presenter and timing. | [report/Agentic_Swing_Trade_Presentation.pptx](../report/Agentic_Swing_Trade_Presentation.pptx) |
| C. Code | Seven agents on LangGraph, point-in-time data store, retrieval, backtester with Indian costs, evaluation, Streamlit dashboard, Docker; 209 tests. | This repository ([PR #2](https://github.com/PG-Gen-AI-group-5/capstone-project/pull/2)) |
| D. Dataset | Zip of the data lake, derived tables, model forecasts, every agent run and trace, LLM cache and embeddings (115 MB). Shared as "anyone with the link can view". | `<DATASET_LINK>` |
| Dashboard walkthrough (extra) | 4-minute screen recording of the live dashboard: overview against the baselines, trade plans, the agent trace of one plan, trade journal, event timeline, calibration and ablation, data status. 1080p MP4, 11 MB. | `<VIDEO_LINK>` |
| E. Help file | Code flow, steps to run, module guide, prerequisites and dependencies, results, limitations. | [README.md](../README.md) |

## Before submitting

- [ ] Dashboard walkthrough uploaded to Drive (link sharing on); link added to README.md and this file
- [ ] Dataset zip uploaded to Drive with link sharing on; link added to README.md (section 7) and this file
- [ ] Each member checked their row in `report/contributions.csv`; if changed, rebuild with `python report/build_report.py`
- [ ] PR #2 merged into `main`
- [ ] Presentation rehearsed against the speaker notes (about 2 minutes each)

## Rebuild everything from the saved runs (no LLM cost)

```
pip install -e ".[all]"
python -m src.evaluation.compare
python -m src.evaluation.agent_eval
python report/build_report.py
python report/build_slides.py
streamlit run src/dashboard/app.py
```
