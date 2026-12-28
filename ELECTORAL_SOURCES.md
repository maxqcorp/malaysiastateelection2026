# Election data checks

## Scope of the comparison

The unit of comparison is a constituency in a given state election. Codes repeat across states. The audit of 26 December 2026 covered the number of candidates, their ballot labels and vote counts, the registered electorate, and which seats went unopposed. It did not link individual candidates across elections or resolve biographical differences. The statewide polling date in the candidate file identifies each election. Sarawak's unopposed members were returned on nomination day, 28 November, and their constituencies held no poll on 12 December.

Table 1 lists the sources for each state. The individual result and electorate checks use the polled and unopposed totals shown here.

**Table 1. Public sources used to check the 2026 records**

| State | Poll date | Source of candidate totals | Contested seats | Candidate counts with votes | Valid votes | Unopposed seats |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Johor | 11 July | [P.U. (B) 246, Form 16](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3615034/PUB%20246%20%282026%29.pdf) | 56 | 172 | 1,874,918 | 0 |
| Negeri Sembilan | 1 August | [P.U. (B) 291, Form 16](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3648341/P.U.%20%28B%29%20291_2026.pdf) | 36 | 103 | 638,377 | 0 |
| Melaka | 14 November | [P.U. (B) 471, Form 16](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3837718/PUB%20471_2026.pdf) | 28 | 79 | 488,737 | 0 |
| Sarawak | 12 December | [P.U. (B) 555, Form 16](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3890176/PUB%20555_2026.pdf) and [BERNAMA, final results](https://election.bernama.com/prn/sarawak/2026/keputusan/) | 53 | 139 | 730,944 | 29 |

Table 1 distinguishes the 493 candidate totals from the 29 unopposed returns. The latter contribute to assembly membership but have no vote counts, turnout, margins or shares. The original comparison files use three gazettes and BERNAMA for Sarawak. Revision 8 checks the fourth gazette directly from its complete archived PDF. The additional ledger in data/v8_source_ledger.csv links each vote vector and label to the relevant source pages. See S5_SOURCE_NOTES.md. BERNAMA also supplied underlying Sarawak data, so agreement with that site checks transcription.

## Repeating the checks

From the archive root, run python code/verify_election_sources.py and python code/verify_s5.py. The default check uses only the included files. It compares the stored extractions with the analysis data and does not retrieve new source files.

1. For the four gazettes, locate Form 16 in the second schedule. For each constituency, read the electorate from part A and the party or independent label and candidate count from part C. Check continuations against the printed page. In particular, Johor N33 and N34 both cross pages. Their PH candidates received 2,623 and 3,875 votes respectively. For a second Sarawak check use the current result for each seat in BERNAMA, excluding the historical results shown below it.
2. Compare electoral returns against `data/ballot_label_check.csv` as a collection of observations by state, seat, ballot label and votes. An independent candidate carries the label BEBAS. More than one can stand in the same seat. Keep each observation and count the electorate once per seat. The order in this file is not an analytical variable.
3. Compare sorted counts, their sum and the difference between the two largest counts with `data/electoral_source_check.csv`. Blank counts for unopposed seats remain blank. Within Johor N16 the counts for PN and PH were 3,980 and 4,982. Swapping these labels preserves every sorted count. For Melaka N02, BN received 10,443 and PH 1,100, giving a lead of 9,343. These two cases show why the checks address different errors.
4. Cross-check the 29 unopposed seats against [Election Commission notice 66/2026, Appendix A](https://spr.gov.my/wp-content/uploads/2026/12/KM-SPR-66-HARI-PENAMAAN-CALON-PRU.pdf). For the other 53 seats, verify `data/sarawak_poll_check.csv` using the BERNAMA results. Valid votes (730,944), rejected ballots (9,095) and unreturned ballots (1,574) account for the 741,613 issued ballots. Of 2,058,781 registered electors, 1,426,632 lived in seats with a poll. The quotient 741,613 / 1,426,632 is 51.98% after rounding. The [Election Commission final release](https://spr.gov.my/wp-content/uploads/2026/12/KM-BIL-72-2026-KEPUTUSAN-PENUH-PENGUNDIAN-PRU-DUN-SARAWAK-YANG-KE-13.pdf) reports turnout and final seat totals.

## Historical source files

[The Malaysian Election Corpus](https://doi.org/10.1038/s41597-025-06502-7) describes the archive through 2025. The historical data here come from [the maintained repository at commit 8cd259d](https://github.com/Thevesh/paper-meco-results/tree/8cd259d1510e5d8c1bfdf5c79cc5b21974aa095f/data). Original byte counts and Git blob identifiers are in `data/provenance.json`.

To repeat the upstream comparison, download `raw_ballots.csv` and `consol_stats.csv` as raw files from that exact commit, preserving line endings. Place the two files in one directory and run `python code/verify_election_sources.py --meco PATH_TO_DIRECTORY`. This command checks the Git identifiers and filters SE-15 records by state and date. The selections are Melaka on 20 November 2021, Johor on 12 March 2022 and Negeri Sembilan on 12 August 2023. It compares all six retained fields in 434 candidate records and all 15 fields in 120 constituency records. The historical contests differ from those held in 2026, although the sources share part of their data collection history.
