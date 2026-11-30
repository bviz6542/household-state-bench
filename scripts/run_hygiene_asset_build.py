"""CPU-only creation of original rigid hygiene props in one fresh directory."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',required=True); parser.add_argument('--out',required=True)
    parser.add_argument('--manifest',required=True)
    args=parser.parse_args();repo=Path(args.repo).resolve()
    sys.path.insert(0,str(repo/'src'))
    from household_state_bench.hygiene_assets import build
    if Path(args.manifest).exists():raise FileExistsError('Preserve manifest')
    manifest=build(repo,args.out)
    with Path(args.manifest).open('x',encoding='utf-8') as f:json.dump(manifest,f,indent=2);f.write('\n')
    print(json.dumps(dict(new_assets=len(manifest['assets']),native_ready=False)))


if __name__=='__main__':main()
