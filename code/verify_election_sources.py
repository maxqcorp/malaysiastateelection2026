"""Check all count vectors and unopposed seats in the archived comparison.
Optional --meco path/to/data compares two full historical source files as well.
Uses only the standard library. Does not download files or modify data.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

STATE = {  # statewide poll date, seats, contested candidate totals, valid votes
    'Johor': ('2026-07-11', 56, 172, 1874918),
    'Negeri Sembilan': ('2026-08-01', 36, 103, 638377),
    'Melaka': ('2026-11-14', 28, 79, 488737),
    'Sarawak': ('2026-12-12', 82, 139, 730944),
}
# Suruhanjaya Pilihan Raya Malaysia, media release 66/2026, Appendix A, pp. 8–9
UNOPPOSED = {f'N{i:02d}' for i in (
    3, 4, 5, 6, 7, 8, 15, 16, 24, 25, 26, 27, 28, 29, 33,
    35, 36, 37, 41, 42, 43, 45, 56, 57, 62, 63, 71, 72, 82)}
SA_WINNERS = {'GPS': 77, 'DAP': 3, 'PBM': 1, 'BEBAS': 1}
SA_NOMINATIONS = {'GPS': 82, 'PBDS': 29, 'PBK': 17, 'DAP': 14,
                  'PBM': 3, 'ASPIRASI': 1, 'BEBAS': 22}


def check(ok, where):
    if not ok:
        raise ValueError(f'Data check failed at {where}')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def current(data):
    seats = defaultdict(list)
    for row in read(data / 'candidates.csv'):
        key = row['state'], row['code']
        check(row['year'] == '2026' and row['date'] == STATE[key[0]][0], key)
        seats[key].append(row)
    refs = read(data / 'electoral_source_check.csv')
    earlier = read(data / 'gazette_vote_check.csv')
    old = {r['DUN']: r for r in earlier}
    check(len(old) == len(earlier) == 173, 'archived Form 16 comparison')
    check(len(refs) == len(seats) == 202, '2026 seat count')
    sar_wins, sar_candidates = Counter(), Counter()
    sar_electors = Counter()
    totals = Counter()
    for r in refs:
        st, code = key = (r['State'], r['DUN code'])
        c = seats.pop(key)
        check(all(row['name'] == r['Constituency'] for row in c), key)
        check(len({row['registered'] for row in c}) == 1, key)
        if st == 'Sarawak':
            sar_electors[c[0]['status']] += int(c[0]['registered'])
            sar_candidates.update(row['party'] for row in c)
            sar_wins[max(c, key=lambda row: int(row['votes'] or 0))['party']] += 1
        totals[st, 'seats'] += 1
        if st == 'Sarawak' and code in UNOPPOSED:
            check(len(c) == 1 and c[0]['party'] == 'GPS', key)
            check(c[0]['votes'] == '' and c[0]['status'] == 'Uncontested', key)
            check(not any(r[k] for k in ('Ranked external vote vector', 'External valid sum', 'External margin')), key)
            continue
        check(len(c) >= 2 and all(row['status'] == 'Contested' for row in c), key)
        votes = sorted((int(row['votes']) for row in c), reverse=True)
        vector = '/'.join(map(str, votes))
        profile = vector, str(sum(votes)), str(votes[0] - votes[1])
        check(profile == (r['Ranked external vote vector'], r['External valid sum'], r['External margin']), key)
        prev = old.pop(f'{st}|2026|{code}')
        check(profile == (prev['Ranked Form 16 votes (matched)'], prev['Valid votes'], prev['Majority']), key)
        totals[st, 'candidates'] += len(votes)
        totals[st, 'valid'] += sum(votes)
    check(not old and not seats, 'unmatched rows')
    check(sar_wins == SA_WINNERS and sar_candidates == SA_NOMINATIONS, 'Sarawak parties')
    check(sar_electors == {'Contested': 1426632, 'Uncontested': 632149}, 'Sarawak electors')
    for st, expected in STATE.items():
        observed = tuple(totals[st, k] for k in ('seats', 'candidates', 'valid'))
        check(observed == expected[1:], (st, observed, expected[1:]))
    print('Matched 493 candidate counts in 173 polled seats and 29 unopposed seats.')
    print('Matched Sarawak nomination and winner counts by party and elector subtotals.')


def ballots(data):
    # Compare counts with their ballot label still attached, retaining repeated
    # independent labels as separate observations.
    names = ('state', 'code', 'party', 'votes', 'registered')
    def values(rows):
        return Counter(tuple(r[n] for n in names) for r in rows)
    candidates = read(data / 'candidates.csv')
    check(values(candidates) == values(read(data / 'ballot_label_check.csv')), 'ballot labels and electors')
    seats = defaultdict(list)
    for r in candidates:
        if r['state'] == 'Sarawak' and r['status'] == 'Contested':
            seats[r['code']].append(r)
    totals = Counter()
    for p in read(data / 'sarawak_poll_check.csv'):
        code = p.pop('code')
        poll = {k: int(v) for k, v in p.items()}
        c = seats.pop(code)
        check(int(c[0]['registered']) == poll['registered'], code)
        check(sum(int(r['votes']) for r in c) == poll['valid'], code)
        check(poll['issued'] == poll['valid'] + poll['rejected'] + poll['unreturned'], code)
        totals.update(poll)
    check(not seats and totals == {'registered': 1426632, 'issued': 741613,
                                  'valid': 730944, 'rejected': 9095, 'unreturned': 1574}, 'Sarawak ballot accounting')
    print('Matched 522 ballot labels by seat and vote count or unopposed status, 202 electorate sizes and 53 Sarawak poll statements.')


def historical(data, meco):
    meta = json.loads((data / 'provenance.json').read_text())
    key = ('date', 'election', 'state')
    selection = {tuple(row[k] for k in key) for row in meta['historical_selection']}
    for src, dst, length in [('raw_ballots.csv', 'historical_ballots.csv', 434),
                             ('consol_stats.csv', 'historical_stats.csv', 120)]:
        original = meco / src
        entry = next(item for item in meta['source_files'] if Path(item['path']).name == src)
        buf = original.read_bytes()
        check(hashlib.sha1(f'blob {len(buf)}\0'.encode() + buf).hexdigest() == entry['git_blob_sha'], src)
        saved = read(data / dst)
        fields = tuple(saved[0])
        chosen = [{k: r[k] for k in fields} for r in read(original) if tuple(r[k] for k in key) in selection]
        check(len(saved) == length and chosen == saved, dst)
        print(f'Matched {length} selected {src} records in all {len(fields)} retained fields.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--meco', type=Path, help='Optional directory holding the original MECo raw_ballots.csv and consol_stats.csv.')
    args = parser.parse_args()
    current(args.data)
    ballots(args.data)
    if args.meco is None:
        print('No --meco supplied. Upstream historical files were not compared in this run.')
    else:
        historical(args.data, args.meco)
