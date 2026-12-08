"""Read-only exact raw-message provenance audit for Pilot02's archived events.

Checks event and anchor timestamp/price pairs against the original ES raw parquet,
including records outside the ShockFM scoring clock. No test dates, no detector
rebuild, no training, no outcomes, no changes to source files.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DAYS = set('2024-02-'+d for d in ('12','13','14','15','16','20','21','22','23','26','27','28'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def classify(records, price):
    trades = [r for r in records if r['level']==1 and r['type']==2 and r['volume'] is not None and r['volume']>0]
    exact = [r for r in trades if r['price'] is not None and abs(r['price']-price)<1e-8]
    return {'timestamp_rows':len(records),'valid_trade_rows':len(trades),'price_matching_trade_rows':len(exact),
            'status': 'exact_trade' if exact else 'trade_price_mismatch' if trades else 'nontrade_timestamp_only' if records else 'timestamp_absent'}

def self_test():
    trade={'level':1,'type':2,'price':5000.25,'volume':1}
    assert classify([trade],5000.25)['status']=='exact_trade'
    assert classify([trade],5000.50)['status']=='trade_price_mismatch'
    assert classify([{**trade,'type':0}],5000.25)['status']=='nontrade_timestamp_only'
    assert classify([],5000.25)['status']=='timestamp_absent'
    assert classify([trade,trade],5000.25)['price_matching_trade_rows']==2
    print('PASS: exact, mismatched price, nontrade, absent, and duplicate timestamp cases.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--export-dir',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args();self_test()
    if a.self_test:return
    import polars as pl
    folder=a.export_dir or a.root/'outputs/shockfm_engineered_comparator_v1'
    out=a.out or a.root/'outputs/shockfm_engineered_alignment_v1'
    if out.exists():raise FileExistsError(out)
    c=folder/'engineered_events_pilot02.csv'; m=folder/'engineered_coverage_pilot02.json'
    manifest=json.loads(m.read_text(encoding='utf-8'))
    if sha(c)!=manifest['csv_sha256']:raise ValueError('CSV hash mismatch')
    with c.open(newline='',encoding='utf-8') as h:rows=list(csv.DictReader(h))
    if len(rows)!=manifest['rows'] or any(r['date_ymd'] not in DAYS for r in rows):raise ValueError('Unexpected source rows or date')
    targets=defaultdict(set)
    for r in rows:
        for key in ('ts_us','shock_anchor_ts_us'):
            if not r[key]:continue
            us=int(r[key]); day=(datetime(1970,1,1)+timedelta(microseconds=us)).date().isoformat()
            if day not in DAYS:raise ValueError('Anchor/event outside approved development dates')
            targets[day].add(us)
    found={}; sources=[]
    for day,times in sorted(targets.items()):
        dt=date.fromisoformat(day)
        path=a.root/'data/processed/es_t2_parquet'/f'year={dt.year:04}'/f'month={dt.month:02}'/f'day={dt.day:02}'/'part-000.parquet'
        if not path.is_file():raise FileNotFoundError(path)
        before=path.stat()
        lf=pl.scan_parquet(path)
        schema=lf.collect_schema()
        if schema['ts']!=pl.Datetime('us'):raise ValueError(f'Unexpected raw timestamp type in {path}')
        df=(lf.select(['ts','level','type','price','volume']).with_columns(pl.col('ts').cast(pl.Int64).alias('ts_us'))
            .filter(pl.col('ts_us').is_in(sorted(times))).collect())
        for row in df.to_dicts():found.setdefault(row['ts_us'],[]).append(row)
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError(f'Raw file changed: {path}')
        sources.append({'day':day,'size':before.st_size,'mtime_ns':before.st_mtime_ns,'requested_timestamps':len(times),'raw_rows_at_requested_timestamps':df.height})
        print(day,'requested',len(times),'raw timestamp rows',df.height,flush=True)
    result=[]
    for r in rows:
        z={k:r[k] for k in ('export_row_id','date_ymd','split','model_name','direction','ts_us','event_price','shock_anchor_ts_us','shock_anchor_price')}
        for label,t,p in [('event','ts_us','event_price'),('anchor','shock_anchor_ts_us','shock_anchor_price')]:
            v=classify(found.get(int(r[t]),[]),float(r[p])) if r[t] and r[p] else {'timestamp_rows':0,'valid_trade_rows':0,'price_matching_trade_rows':0,'status':'missing_archive_value'}
            z.update({label+'_'+k:v for k,v in v.items()})
        result.append(z)
    def counts(rs):
        return {k:dict(Counter(r[k+'_status'] for r in rs)) for k in ('event','anchor')}
    aligned=lambda r: int(r['ts_us'])//1_000_000+1 in range(int((datetime.fromisoformat(r['date_ymd']+'T12:01:20')-datetime(1970,1,1)).total_seconds()),int((datetime.fromisoformat(r['date_ymd']+'T19:59:59')-datetime(1970,1,1)).total_seconds())+1)
    eligible=[r for r in result if r['ts_us'] and aligned(r)]
    # Distinct tuples avoid double-counting detector variants, while retaining direction/model in detail.
    distinct=list({(r['ts_us'],r['event_price'],r['shock_anchor_ts_us'],r['shock_anchor_price']):r for r in eligible}.values())
    report={'scope':'Exact raw naive-clock timestamp/price matches, not an exchange timezone or session-coverage proof',
            'csv_sha256':sha(c),'manifest_sha256':sha(m),'script_sha256':sha(Path(__file__)),
            'raw_sources':sources,'all_archived_rows':len(result),'all_counts':counts(result),
            'clock_aligned_rows':len(eligible),'clock_aligned_counts':counts(eligible),
            'distinct_aligned_event_anchor_tuples':len(distinct),'distinct_aligned_counts':counts(distinct),
            'validation_rows':[r for r in eligible if r['split']=='val'],
            'per_day':[{'day':day,'rows':sum(r['date_ymd']==day for r in result),**counts([r for r in result if r['date_ymd']==day])} for day in sorted(DAYS)]}
    out.mkdir(parents=True,exist_ok=False)
    with (out/'raw_alignment_rows.csv').open('x',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    (out/'raw_alignment_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('all_counts','clock_aligned_counts','distinct_aligned_counts','validation_rows')},indent=2))
    print('COMPLETE',out)
if __name__=='__main__':main()
