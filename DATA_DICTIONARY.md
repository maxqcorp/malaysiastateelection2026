# Data dictionary

| File | Key fields / meaning |
|---|---|
| data/candidates.csv | state and code (constituency), year and date, name, status (Contested/Uncontested), party (ballot affiliation), votes (valid votes for candidate; blank for unopposed), registered (electors in constituency) |
| data/historical_ballots.csv | date, state, seat, ballot_order, party_on_ballot, votes |
| data/historical_stats.csv | date, election, state, seat; electorate and ballot totals, votes rejected, valid votes, majority, candidate count, turnout and percentages |
| data/previous_assignments.csv | seat identifier; confidence rank and score, scale-specific score, group, stability and geometry; regression-check reference, not a training input |
| data/ballot_label_check.csv | state, seat code, ballot label, votes and electors for source reconciliation |
| data/electoral_source_check.csv | external vote vector, valid sum, margin and source link |
| data/gazette_vote_check.csv | earlier gazette reconciliation of candidate counts and totals |
| data/sarawak_poll_check.csv | seat code, electors, issued, valid, rejected and unreturned ballots |
| data/v8_source_ledger.csv | seat, source, record/pages, electorate, vote vector, party order, valid votes, lead, source URL |
| data/provenance.json | upstream corpus, fixed repository commit and source-file identities |
| results/profiles.csv | sample; state/year/code seat identifier, m candidate count, p columns ranked shares as fractions, gap/margin in percentage points, winner/minor shares in percent, enc effective count, below/close indicators and scale-specific arbitrary cluster labels |
| results/neighbours.csv | index/nearest seat, representation/method, fixed field-size flag, discrepancies in margin, other votes, effective count and changes in field size or majority status |
| results/coverage.csv / selected.csv / strata.csv | coverage pct, number retained n, strategy (all, m, state, joint), agreement and seat membership/composition |
| results/tests.csv | median contrasts, Cliff's delta, proportions, difference in proportions and adjusted p values |
| results/bounds.csv | attainable ARI intervals under each scale's specified objective-cost allowance |
| results/random_comparisons.csv / exact_zero.csv | Monte Carlo comparison distributions and exact calculation of zero-inclusion probability |
| results/seed_blocks.csv / independent_seeds.csv / new_seeds.csv | variation across computational starts, not new election observations |
| results/comparison/ | algorithm, representation, group count and validation/screen output |
| results/reference_sensitivity/ | simulated maximum silhouette values and summaries for each specified generator |
| toolkit/results/ | simulation outcomes by configuration, scenario, repetition, rule and ablation |
| benchmarks/ | external component rows and benchmark results; transformations and attribution in ATTRIBUTION.md |

Never encode an unopposed return as a zero-vote or 100%-support observation. Filter sample before comparing result rows; observed constituency membership is not individual-voter information.
