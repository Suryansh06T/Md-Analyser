# Md-Analyser

**Track an Obsidian vault as a graph — notes, links, orphans, and atomicity — over time.**

Md-Analyser walks an Obsidian vault, models notes as nodes and `[[wikilinks]]` as directed edges, computes a small set of graph-theoretic metrics, logs one snapshot per day to SQLite, and renders an interactive Plotly dashboard with a dark scientific theme and LaTeX-rendered labels.

It was built to answer a simple question: *is my note-taking system actually becoming more connected and atomic, or just bigger?*

## Metrics

| Metric | Meaning |
| --- | --- |
| `Total_Notes` | Number of notes in the vault (nodes) |
| `Total_Links` | Number of wikilink edges between notes |
| `Average_Degree` | `2E / V` — average connectivity of a note |
| `Orphan_Ratio` | Fraction of notes with degree 0 (no links in or out) |
| `Mean_Word_Count` | Mean number of words per note |
| `Std_Dev_Word_Count` | Spread of note lengths (a proxy for atomicity — lower is more atomic) |

## How it works

1. **Parse** — `parser.py` scans every `.md` file outside `.obsidian/`, extracts `[[links]]` (stripping aliases like `[[Note|Alias]]`), and counts words.
2. **Measure** — `metrics.py` computes the snapshot above.
3. **Store** — `database.py` upserts the day's row into `tracker_metrics.db` (keyed by date).
4. **Visualise** — `dashboard.py` reads the full history, resamples to a daily index with linear interpolation for missing days, and writes `output/tracker_dashboard.html`.

## Requirements

```bash
pip install -r requirements.txt
```

Requires Python 3 with `pandas`, `networkx`, and `plotly`.

## Usage

Point the tracker at your vault with an environment variable (defaults to `~/Obsidian`):

```bash
export OBSIDIAN_VAULT_PATH="$HOME/path/to/your/vault"
python3 main.py
```

The script updates `tracker_metrics.db`, writes `output/tracker_dashboard.html`, and opens the dashboard in your browser. Run it once a day (cron, systemd timer, or a hotkey) to build up the time series.

## Project layout

| File | Purpose |
| --- | --- |
| `main.py` | Entry point: parse → measure → store → dashboard |
| `config.py` | Vault path and output paths |
| `parser.py` | Obsidian vault → NetworkX directed graph + word counts |
| `metrics.py` | Graph and word-count statistics |
| `database.py` | SQLite schema and upsert |
| `dashboard.py` | Plotly time-series dashboard |

The generated database and HTML report are ignored by git, so each clone starts with a clean history.

## License

MIT — see [LICENSE](LICENSE).
