"""Copy authoring JSON into wheel resources; never modify runtime/evidence."""
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'benchmark/scenarios'
TARGET=ROOT/'src/household_state_bench/data/scenarios'


def main():
    copied=[]
    for path in sorted(SOURCE.rglob('*.json')):
        relative=path.relative_to(SOURCE)
        output=TARGET/relative
        output.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,output)
        assert path.read_bytes()==output.read_bytes()
        copied.append(relative.as_posix())
    print('\n'.join(copied))


if __name__=='__main__':main()
