# Malaysia State Election 2026 — Electoral Clustering Reliability

Research code for examining the reliability of unsupervised constituency vote-profile classification and the coverage of confidence-based selection, across four Malaysian states. This is a **code-first research release**, not a manuscript repository.

## Contents

- `code/`: election-profile analysis, exact medoid agreement bounds, alternative representations and selection, sensitivity and reference comparisons, verification, research figures, and numerical table exports.
- `toolkit/`: reusable Python methods, 45 unit tests, synthetic example and simulation configurations.
- `research_design_2026/`: simulation specifications and extended validation runner.
- `benchmarks/`: explicitly licensed UCI-derived benchmark inputs, attribution and external validation code.
- `data/`: CC0 historical election extracts and source provenance. Current-election extracts and the frozen expected outputs are not distributed in this initial release, pending confirmation of redistribution conditions.
- `DATA_DICTIONARY.md`, `DATA_LICENSES.md`, `ELECTORAL_SOURCES.md` and `S5_SOURCE_NOTES.md`: variable definitions, attribution and source notes.

## Run the available tests

Use Python 3.12 and the pinned environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py hashes
python reproduce.py tests
```

The tests use synthetic fixtures, not private voter records. The simulation runner can be invoked independently from the toolkit directory after adding its src directory to PYTHONPATH:

```bash
cd toolkit
PYTHONPATH=src python ../research_design_2026/run_extended_validation.py
```

See INPUTS_REQUIRED.md for the exact additional data and frozen outputs needed for the full numerical replication. With those files placed in a local copy, use the original `python reproduce.py check` and `python reproduce.py rebuild ../replication-output` commands. Do not upload locally supplied inputs unless their redistribution is authorised. The standalone complete replication archive is available from the research author subject to relevant conditions. The published code includes the black-and-white Figure 1 generation logic.

## Interpretation

Agreement is not accuracy; clustering confidence cannot establish political validity. Uncontested returns have no observed vote shares. The analysis describes constituencies, not the preferences of individual voters or future election outcomes.

## Permissions

The existing MIT licence applies to the reusable `toolkit/`; historical extracts retain the MECo CC0 attribution, and the UCI-derived benchmark inputs retain their documented CC BY 4.0 attribution. No new blanket licence is assigned to other study-specific scripts or data in this release while the author considers licensing. Cite the original data sources and research in academic reuse.
