import csv,json
rows=list(csv.DictReader(open('simulation.csv')))
for x in rows:
 print(x['policy'],*[round(100*(float(x[k])/float(rows[0][k])-1),2) for k in ('mean_ms','mean_trace_p95_ms')])
print(json.load(open('metrics.json'))['student'])
