# Splunk

**Not built yet.** The Splunk dashboard comes after real runs exist (milestone 5). Nothing in this folder is a result.

When built, this folder will hold:

- `searches.spl`: the SPL behind each panel
- `dashboard.json`: the exported Dashboard Studio definition
- screenshots of each view, also linked from the README

Planned views: run comparison (quality by run), quality vs compute and estimated cost, network timing by hop, gate result history, and (once milestones 3 and 4 exist) serving health and Claude API usage and cost.

Data comes from `outputs/events/*.jsonl` (see `docs/architecture.md` for sourcetypes). The Splunk trial is time-limited, so the SPL and dashboard JSON are kept here in the repo.
