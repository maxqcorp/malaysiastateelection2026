import pandas as pd, numpy as np
from pathlib import Path
import csv
P=Path(__file__).resolve().parents[1]
R=P/'results'
T={}
def tab(i,title,widths,rows,note):
 assert all(len(row)==len(widths) for row in rows)
 T[i]=(title,widths,rows,note)
def dec(x):return f'{x:.3f}'.replace('0.','.').replace('-','−') if abs(x)<1 else f'{x:.3f}'
p=pd.read_csv(R/'profiles.csv').query("sample=='current'")
c=pd.read_csv(R/'coverage.csv').query("sample=='current'")
tab(1,'Measures of Competition in a Contested Constituency',[1.65,1.84,3.01],[
['Measure','Calculation','Electoral interpretation'],
['Candidate count','m','Names on the ballot'],
['Winning share (%)','100p₁','Support for the winner among valid votes'],
['Margin (points)','100(p₁ − p₂)','Lead over the nearest rival'],
['Other votes (%)','100(1 − p₁ − p₂)','Combined share below second place'],
['Effective count','1 / Σⱼ pⱼ²','Number of equally supported candidates giving the observed concentration']],
'All shares use valid votes. Candidates are ordered by votes received, irrespective of party.')
states=['Johor','Negeri Sembilan','Melaka','Sarawak']
rows=[['State','Seats','Polled','Candidates','Gap','Close','Below 50%']]
for st in states+['Total']:
 z=p if st=='Total' else p[p.state==st]
 rows.append([st,len(z)+29*(st in ['Sarawak','Total']),len(z),z.m.sum(),f'{z.gap.median():.2f}',z.close.sum(),z.below.sum()])
tab(2,'Seat Coverage and Electoral Outcomes by State in 2026',[1.68,.6,.66,1.04,.62,.71,1.09],rows,'Candidates stood in polled seats. Gap is the median winning margin in percentage points. Close counts gaps below five points. The final column counts winners below half of valid votes.')
rows=[['Candidates','Contests','Median gap','Other votes (%)','Close','Below 50%']]
for m,z in p.groupby('m'):
 rows.append([str(m),len(z),f'{z.gap.median():.2f}',f'{z.minor.median():.2f}',z.close.sum(),z.below.sum()])
tab(3,'Winning Margins and Votes Outside the Leading Pair by Field Size',[1.1,.87,1.13,1.45,.75,1.1],rows,'Gap is measured in percentage points. Other votes gives the median percentage for candidates ranked third or lower. The last two columns are counts and can overlap.')
rows=[['Basis for match','Gap','Other votes','Effective count','Field differs','50% crossing']]
for m,z in pd.read_csv(R/'neighbours.csv').query('sample=="current" and fixed==False').groupby('method'):
 rows.append([{'gap':'Margin only','root':'Square roots','raw':'Raw shares'}[m],f'{z.gap.median():.2f}',f'{z.minor.median():.2f}',f'{z.enc.median():.3f}',len(z)-z.same_m.sum(),z.below.sum()])
tab(4,'Differences Between Each Constituency and Its Closest Match',[1.38,.53,1.06,1.32,1.07,1.14],rows,'The first three numeric columns give median absolute differences across 173 matches. Gap and other votes are in points. The last two count changes in field size and in whether the winner received less than half.')
rows=[['Cost allowance','Raw triples','Hellinger triples','Pairs','Lowest ARI','Highest ARI']]
for z in pd.read_csv(R/'bounds.csv').itertuples():
 rows.append([f'{z.tolerance:.1%}',z.sets_a,z.sets_b,f'{z.pairs:,}',dec(z.lower),dec(z.upper)])
tab(5,'Attainable Agreement Between Three-Medoid Partitions',[1.29,.99,1.37,.72,1.04,1.09],rows,'Each allowance applies to each scale’s own minimum. No eligible triple produced a tied nearest medoid. Different triples may give identical partitions. ARI = adjusted Rand index.')
rows=[['Seats','Coverage','ARI','Two candidates','Larger fields','Close','Below 50%']]
for z in c.query('strategy=="all" and pct in [100,75,50,25]').itertuples():
 rows.append([str(z.n),f'{z.n/173:.1%}',dec(z.ari),z.two,z.multi,z.close,z.below])
tab(6,'Agreement and Composition Under the Global Confidence Ranking',[.6,.91,.7,1.36,1.1,.68,1.15],rows,'Coverage uses the actual number selected out of 173. The last four columns count seats. Larger fields have at least three candidates. The two consensus partitions remain fixed.')
rows=[['Measure','Kept (43)','Omitted (130)','Effect','Raw p','Holm p']]
def prob(x):return '< .001' if x<.001 else dec(x)
for z,title in zip(pd.read_csv(R/'tests.csv').itertuples(),['Candidate count','Margin (points)','Winning share (%)','Effective count','Other votes (%)','Larger field','Close race','Winner below 50%']):
 isbinary=z.feature in ['multi','close','below']
 rows.append([title,*[f'{v:.1%}' if isbinary else f'{v:.2f}' for v in [z.retained,z.excluded]],f'{z.effect*100:+.1f}'.replace('-','−') if isbinary else dec(z.effect),prob(z.p),prob(z.holm)])
tab(7,'Electoral Characteristics of Retained and Omitted Seats',[1.85,.92,1.3,.77,.78,.88],rows,'The first five rows show medians and Cliff’s delta. The final three give proportions and differences in percentage points. Effects compare retained with omitted seats. Holm adjustment covers all eight tests.')
rows=[['Seats','Allocation','ARI','Two','Larger','Close','Below 50%']]
for n in [43,87,130]:
 for z in c[c.n==n].itertuples():
  rows.append([str(n),dict(all='Global',m='Candidate count',state='State',joint='State × count')[z.strategy],dec(z.ari),z.two,z.multi,z.close,z.below])
tab(8,'Agreement and Electoral Coverage Under Four Allocation Rules',[.65,1.91,.69,.62,.8,.69,1.14],rows,'All rules take the highest scores within their allocations. Two and larger refer to fields of two and at least three candidates. Close and below 50% can overlap.')

out=P/'tables'
out.mkdir(exist_ok=True)
for i,(title,width,rows,note) in T.items():
 with open(out/f'Table_{i}.csv','w',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow([f'Table {i}. '+title]);w.writerows(rows);w.writerow([note])

