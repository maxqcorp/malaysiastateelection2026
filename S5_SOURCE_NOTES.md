# Independent checks for Supplementary Table S5

Table S5 includes the ten constituencies decided by less than five percentage points, plus Sri Tanjung, Tanjung Bidara and Gedong. These are deliberate illustrations, not a random sample. All group fits use the full set of 173 contested constituencies before selection. Ballot labels in the table provide context for interpretation. They are absent from the clustering inputs.

## Source ledger

The ledger in data/v8_source_ledger.csv records one row per seat, including a source URL and one-based PDF page numbers covering the candidate totals. Each row for a polled seat identifies the number of registered electors, the descending vote totals and corresponding ballot labels, the valid total and the lead in votes. Form 16 is in the second schedule of each gazette. Part A gives the electorate, part C lists the votes and part G reports the majority. The source checks used the following materials on 26 December 2026.

- Johor. [P.U. (B) 246/2026](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3615034/PUB%20246%20%282026%29.pdf). Re-extracted 172 candidate totals for 56 seats from archived gazette text. Jementah is on page 6, Simpang Jeram on page 17, Stulang on pages 49–50, Perling on pages 50–51 and Bukit Batu on page 56.
- Negeri Sembilan. [P.U. (B) 291/2026](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3648341/P.U.%20%28B%29%20291_2026.pdf). Re-extracted 103 candidate totals for 36 seats from archived gazette text. Sri Tanjung is on page 37 and Repah on page 40.
- Melaka. [P.U. (B) 471/2026](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3837718/PUB%20471_2026.pdf). Re-extracted 79 candidate totals for 28 seats from the archived 32-page gazette PDF. Tanjung Bidara is on page 5. The source PDF SHA-256 is 9af954de9bd7ac24f5514bfce6f4839fcf6f190e1ffd3905ac7e0fd16187721b.
- Sarawak. [P.U. (B) 555/2026](https://lom.agc.gov.my/ilims/upload/portal/akta/outputp/3890176/PUB%20555_2026.pdf). Although a fresh web retrieval failed, the complete archived 58-page gazette PDF was available for this revision. Re-extracted 139 candidate totals in 53 polled seats. Kota Sentosa is on page 10, Simanggang on page 22, Pelagus on page 41 and Tanjong Batu on page 46. The source PDF SHA-256 is 2b307e433c7e06a312bf540a8ca5b7636fcd303e091c03f30d53b2f74c57af17. Comparison with the stored Sarawak poll statements also confirmed all 53 records for ballots issued, rejected and unreturned.
- Sarawak nominations. [Election Commission notice 66/2026, Appendix A](https://spr.gov.my/wp-content/uploads/2026/12/KM-SPR-66-HARI-PENAMAAN-CALON-PRU.pdf), pages 8 and 9. The commission listed 29 unopposed GPS returns. Gedong is item 11 on page 8. No ballot distribution is observable there. The one nominee and ballot label are known. The ledger leaves vote and electorate-at-polled-seat fields empty for all 29. Table S5 uses NA for quantities that cannot be defined without a poll.

These 493 candidate vote counts and ballot labels matched the analysis input. The comparison checks aggregate results, not the identity or biography of candidates. The ledger is a transcription. It is not a substitute for direct consultation of the original gazettes. The full source documents are not redistributed here.

## Reproduction

From the archive root, run the following command after the 2026 result files exist.

~~~text
python code/verify_s5.py
~~~

Use the --write flag to regenerate tables/Table_S5.csv. The script uses only the Python standard library. It compares the archived ledger against data/candidates.csv, reconstructs each contest from integer counts, recomputes confidence and consensus from the 100 stored run assignments, checks all 173 ranks, finds the closest matches for Bukit Batu and compares the results against results/profiles.csv and results/selected.csv. The main reproduction workflow refits the underlying K-means runs separately. The script does not fetch documents or refit K-means.

In Table S5, other votes are votes below second place. The lead in percentage points divides the vote difference by the valid total and multiplies by 100. Global selection ranks the full sample by confidence. Count selection allocates seats in proportion to the counts of fields with two, three, four and five candidates by largest remainders, then takes the highest ranks within each field size. NA differs from a recorded zero. A head-to-head contest has a known zero for votes below second place. An unopposed return has no vote distribution.

The two 87-seat lists share 71 seats. Candidate-count allocation replaces 16 seats while retaining all five initially selected close contests and adding two more, Jementah and Simanggang. At 43 seats it retains only one close race, Simpang Jeram. The three close contests selected by the 43-seat global ranking are Repah, Pelagus and Tanjong Batu. These are descriptive comparisons on the original block of 50 starts per scale.
