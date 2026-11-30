"""Check saved workspace reference evidence without native/model execution."""
import argparse
import json
from pathlib import Path
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from household_state_bench.workspace_evidence import audit_reference
    report=audit_reference(args.folder)
    with Path(args.out).open('x',encoding='utf-8')as f:json.dump(report,f,ensure_ascii=False,indent=2)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
