"""CPU-safe staging for the separately versioned dinner native adapter.

Import the seven preserved helpers from their verified archive, never from an
unrelated checkout with the same package name. Large data remain external.
"""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types


def prepare_archive_runtime(repo, runtime, out):
    repo, out = Path(repo).resolve(), Path(out).resolve()
    archive = repo / 'vendor/prototypes/dinner_preparation_v3'
    manifest = json.loads((archive / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        path = archive / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise RuntimeError('Historical dinner archive changed: ' + row['path'])
    if 'partnr_bridge' in sys.modules:
        raise RuntimeError('Dinner helper namespace already imported; use an isolated native child')
    package = types.ModuleType('partnr_bridge')
    package.__path__ = [str(archive / 'source/partnr_bridge')]
    sys.modules['partnr_bridge'] = package
    for name in ('dinner_native_setup', 'dinner_visuals', 'dinner_visuals_v2',
                 'dinner_visuals_v3', 'dinner_containers_v2'):
        module = importlib.import_module('partnr_bridge.' + name)
        if Path(module.__file__).resolve().parent != archive / 'source/partnr_bridge':
            raise RuntimeError('Dinner archive import escaped its pinned source')
    config = json.loads(Path(runtime).read_text(encoding='utf-8'))
    partnr = Path(config['partnr_root']).resolve()
    scaffold = Path(config.get('dinner_scaffold_dataset',
        partnr.parent.parent / 'partnr_data/v0_0/train_2k.json.gz')).resolve()
    if not (partnr / 'habitat_llm/conf').is_dir() or not scaffold.is_file():
        raise FileNotFoundError('Dinner needs the existing PARTNR install and official train_2k scaffold')
    for key, relative in (('scenes_dir', 'data/hssd-partnr-ci'),
                          ('humanoid_urdf', 'data/humanoids/humanoid_data/female_0/female_0.urdf'),
                          ('humanoid_motion', 'data/humanoids/humanoid_data/female_0/female_0_motion_data_smplx.pkl')):
        if (partnr / relative).resolve() != Path(config[key]).resolve() or not Path(config[key]).exists():
            raise RuntimeError('Archived initializer alias differs from reviewed runtime: ' + key)
    overlay = out / 'bootstrap_inputs'
    (overlay / 'third_party').mkdir(parents=True, exist_ok=False)
    (overlay / 'partnr_data/v0_0').mkdir(parents=True)
    (overlay / 'third_party/partnr-planner').symlink_to(partnr, target_is_directory=True)
    (overlay / 'partnr_data/v0_0/train_2k.json.gz').symlink_to(scaffold)
    (out / 'bootstrap_inputs_receipt.json').write_text(json.dumps(dict(
        historical_sources_verified=True, official_dataset_modified=False,
        partnr_root=str(partnr), scaffold=str(scaffold),
        scaffold_sha256=hashlib.sha256(scaffold.read_bytes()).hexdigest(),
        helper_import_root=str(archive / 'source/partnr_bridge')), indent=2), encoding='utf-8')
    return overlay
