"""One Native3.9 numeric representation proof; no Habitat/model imports or Env."""
import argparse
import hashlib
import importlib.abc
import json
from pathlib import Path
import sys
import time


class NoSceneOrModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'habitat', 'habitat_sim', 'torch', 'transformers', 'magnum'}:
            raise RuntimeError('Scene/model import forbidden in numeric CPU proof: '+fullname)
        return None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('repo', 'prior-repo', 'stations', 'out'):
        parser.add_argument('--'+key, required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 9):
        raise ValueError('Actual Native3.9 interpreter required')
    repo = Path(args.repo).resolve();prior = Path(args.prior_repo).resolve()
    output = Path(args.out).resolve();stations = Path(args.stations).resolve()
    if repo == prior or output.exists():
        raise ValueError('Separate new source and fresh proof required')
    validator = 'src/household_state_bench/dinner_model_input.py'
    if digest(repo/validator) != digest(prior/validator):
        raise ValueError('Shared old strict point validator must stay unchanged')
    sys.meta_path.insert(0, NoSceneOrModelImports())
    sys.path.insert(0, str(repo/'src'))
    import numpy as np
    from household_state_bench.dinner_model_input import _point
    from household_state_bench.dinner_v9_qwen_v2 import normalize_public_regions
    saved = json.loads(stations.read_text(encoding='utf-8'))['stations']
    mapping = dict(fridge='fridge', input_counter='input_counter', sink='sink',
        chopping_board='chopping_board', stove='pot', cupboard='storage',
        dining_table='dining_table', serving_counter='serving_counter')
    # Reconstruct the supplied representation from recorded old station numbers.
    # This does not replay the prior world, controller, seed or failure stack.
    supplied = {key:list(np.asarray(saved[source], dtype=float)) for key, source in mapping.items()}
    normalized = normalize_public_regions(supplied);rows = []
    for key, values in supplied.items():
        try:
            _point(values)
        except ValueError as error:
            old_error = str(error)
        else:
            raise ValueError('Expected original strict validator rejection for NumPy scalars')
        verified = _point(normalized[key])
        if verified != [float(v) for v in values] or any(type(v) is not float for v in normalized[key]):
            raise ValueError('V2 changed numeric values or retained nonbuiltin scalars')
        rows.append(dict(region=key, supplied_types=[type(v).__module__+'.'+type(v).__name__ for v in values],
            old_strict_rejection=old_error, normalized_types=[type(v).__name__ for v in verified],
            coordinates=verified, maximum_absolute_value_change=0.0))
    result = dict(status='NATIVE39_NUMERIC_PUBLIC_BOUNDARY_PASS_NO_ENV', timestamp=time.time(),
        python=sys.version, executable=sys.executable, numpy_version=np.__version__,
        repo=str(repo), prior_repo=str(prior), stations=str(stations), stations_sha256=digest(stations),
        validator_sha256=digest(repo/validator), new_binding_sha256=digest(repo/'src/household_state_bench/dinner_v9_qwen_v2.py'),
        regions=rows, scope='Saved station values plus exact supplied NumPy representation; not prior world/stack replay.',
        model_habitat_simulator_imports_forbidden=True, Env_calls=0, model_calls=0, seed_reserved=False)
    with output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'], out=str(output), sha256=digest(output))))


if __name__ == '__main__':
    main()
