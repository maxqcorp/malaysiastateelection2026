# Malaysia State Election 2026 — Electoral Clustering Reliability

This repository contains reproducible computational experiments on constituency vote profiles in Johor, Negeri Sembilan, Melaka and Sarawak, and historical comparisons. It accompanies the research on computational reliability and electoral competition. It includes aggregated returns, code, configurations, numerical outputs and independent computational checks, not the manuscript, candidate biographies or editorial files.

## Environment and execution

The reference environment is Python 3.12 with versions in `requirements.txt`. Create a fresh virtual environment, install the dependencies, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python reproduce.py hashes
python reproduce.py check
python reproduce.py rebuild ../replication-output
```

The hash check verifies the released files. The check audits archived outputs and runs toolkit tests; the rebuild regenerates the computational experiments in a new directory and compares all 46 archived numerical CSV outputs and nine table exports (Tables 1–8 and S5), using the original tolerance of 1e-9 for the numerical checks. It requires no network connection once dependencies are installed. Run times and figure fonts can vary by environment. The check does not redownload election gazettes or independently establish political validity.

## Structure

- `code/`: vote-profile processing, comparisons, exhaustive medoid bounds, selection, uncertainty and sensitivity, figures, numerical table exports, independent checks.
- `data/`: archived election counts, earlier-election inputs, reference records and source verification ledger.
- `toolkit/`: reusable electoral-profiles Python package, simulation configurations, examples, tests and simulation results.
- `research_design_2026/`: post-pilot simulation specifications and extended runner; these are not a preregistration of later electoral selection analyses.
- `benchmarks/`: adapted external benchmark inputs, script, outputs and attribution.
- `results/`: expected computational outputs; `tables/` and `figures/` are generated research outputs.
- `ELECTORAL_SOURCES.md`, `S5_SOURCE_NOTES.md`, `DATA_DICTIONARY.md`, `DATA_LICENSES.md`: source provenance, variable definitions and data usage.

Figure 1 is black and white. Figures 2–6 retain their original styling; all numerical output is unchanged. The repository deliberately excludes Word/PDF manuscript and editorial files, candidate-biography source registers and the nonnumerical political case-study tables. The article's separately supplied supplement contains those contextual details.

## Reading outputs

Select the analysis sample before using `results/profiles.csv` (current, history, history_2to5, or a named historical state). Use a unique state/year/seat identifier. The ARI measures agreement between partitions rather than accuracy; high confidence cannot establish political validity. Uncontested returns do not have observed vote shares. Results describe constituencies rather than individual voters or future elections.

## Permissions and attribution

The author has confirmed that redistribution of the factual election extracts and derived results is authorised. No third-party source articles, images, document scans, or individual voter records are supplied. The MIT licence applies to the reusable toolkit; historical data retain MECo CC0 attribution and UCI benchmark inputs retain CC BY 4.0 attribution. No blanket software licence is assigned to the remaining study-specific code or source data. See DATA_LICENSES.md.

## Citation and assistance

Please cite the research and its data sources when reusing this repository. The computational workflow involved AI-assisted literature/source work, design, programming, analysis, checks and drafting; the scripts and numerical audit enable inspection. Authors remain responsible for the methods, evidence and interpretation.
