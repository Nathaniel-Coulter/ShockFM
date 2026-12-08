"""Read-only preflight for ShockFM V2. No data or model files are modified."""
from pathlib import Path
import argparse
import json
import zipfile
import time
import polars as pl

DEFAULT_ROOT = Path(r'C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--day', default='2024-02-01')
    parser.add_argument('--sample-rows', type=int, default=200_000)
    args = parser.parse_args()
    root = args.root
    y, m, d = args.day.split('-')
    raw_path = root / 'data' / 'processed' / 'es_t2_parquet' / f'year={y}' / f'month={m}' / f'day={d}' / 'part-000.parquet'
    old = root / 'data' / 'processed' / 'shockfm_dataset'
    print(f'Polars {pl.__version__}\nRoot: {root}\nRaw file: {raw_path}')
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    scan = pl.scan_parquet(raw_path)
    print('\nRAW SCHEMA:', scan.collect_schema() if hasattr(scan, 'collect_schema') else scan.schema)
    t0 = time.perf_counter()
    df = scan.head(args.sample_rows).collect()
    print(f'Physical prefix: {df.height:,} rows, loaded in {time.perf_counter()-t0:.3f}s')
    cols = df.columns
    ts = 'ts' if 'ts' in cols else ('timestamp' if 'timestamp' in cols else None)
    if ts and df.height:
        print('Timestamp range in prefix:', df[ts].min(), 'to', df[ts].max())
        print('Nondecreasing timestamps in prefix:', df[ts].is_sorted())
        print('Null timestamps:', df[ts].null_count())
    key_cols = [c for c in ['level', 'type', 'action'] if c in cols]
    if key_cols:
        print('\nPREFIX MESSAGE COUNTS (not full-day counts):')
        print(df.group_by(key_cols).len().sort(key_cols))
    if {'level','type','depth'}.issubset(cols):
        print('\nL2 DEPTH COUNTS BY SIDE:')
        print(df.filter((pl.col('level') == 2) & pl.col('type').is_in([0,1])).group_by(['type','depth']).len().sort(['type','depth']))
    show = [c for c in [ts, 'level','type','price','volume','depth','action'] if c is not None and c in cols]
    if 'type' in cols:
        for typ, name in [(0,'BID'),(1,'ASK'),(2,'TRADE')]:
            sub = df.filter(pl.col('type') == typ)
            if typ != 2 and 'level' in cols:
                sub = sub.filter(pl.col('level') == 2)
            print(f'\n{name} SAMPLE ({sub.height:,} rows in prefix):')
            print(sub.select(show).head(8))
    print('\nEXISTING SHOCKFM ARTIFACTS:')
    for name in ['shockfm_schema.json','shockfm_token_schema.json','shockfm_sequences.npy','shockfm_meta.parquet','shockfm_tokens.npz','shockfm_tokenizer.pkl']:
        p = old / name
        print(f'{name}: {p.stat().st_size:,} bytes' if p.is_file() else f'{name}: missing')
    for name in ['shockfm_schema.json','shockfm_token_schema.json']:
        p = old / name
        if p.is_file():
            print(f'\n{name}:')
            print(json.dumps(json.loads(p.read_text(encoding='utf-8-sig')), indent=2))
    p = old / 'shockfm_tokens.npz'
    if p.is_file():
        print('\nNPZ ZIP MEMBERS (metadata only; arrays not decompressed):')
        with zipfile.ZipFile(p) as z:
            for member in z.infolist():
                print(f'{member.filename}: compressed={member.compress_size:,}, uncompressed={member.file_size:,}, method={member.compress_type}')
    out = root / 'outputs' / 'shockfm_training'
    print('\nHistorical training output names:')
    if out.is_dir():
        for p in sorted(out.iterdir()):
            print(p.name)
    else:
        print('Directory absent')
    print('\nPreflight complete. No files written by this script.')


if __name__ == '__main__':
    with pl.Config(tbl_rows=40, tbl_cols=12, tbl_width_chars=160):
        main()
