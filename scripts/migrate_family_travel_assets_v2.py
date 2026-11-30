"""Import the pinned local 16-prop collection without simulator or network work.

Nine existing mesh/config pairs are reused. Only seven missing pairs are
copied. Source-record projections retain original record hashes and URLs.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

ROOT = Path(__file__).resolve().parents[1]
PREPARED_SHA = 'c58ba70c686b126cdfada26b824e0341ebd708b6c3d15fbb3477b28e3454e41c'
BUNDLE_SHA = '47d0490c741bfdac5a41b61d10ae086a6d976db4f4ef8fd3e1f2fdd735a9144e'
GROUPS = {
    'backpack': ['reading_book', 'crayons', 'handheld_game'],
    'suitcase': ['hat', 'hand_towel', 'sneaker'],
    'lunch_cooler': ['snack_cup', 'chocolate_bar', 'raisin_chocolate'],
    'toiletry_bag': ['conditioner_tube', 'boxed_cleanser', 'boxed_moisturizer'],
}
MISSING = {'reading_book', 'hat', 'hand_towel', 'sneaker', 'snack_cup',
           'chocolate_bar', 'raisin_chocolate'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def portable(value):
    """Omit machine-local acquisition references, retaining source URLs/hashes."""
    omitted = {'full_asset_downloaded_by', 'extracted_root', 'downloads', 'likes'}
    if isinstance(value, dict):
        result = {}
        for key, entry in value.items():
            if key in omitted or ':\\' in key or key.startswith(('C:', '/NHNHOME/')):
                continue
            cleaned = portable(entry)
            if cleaned is not None:
                result[key] = cleaned
        return result
    if isinstance(value, list):
        return [v for item in value if (v := portable(item)) is not None]
    if isinstance(value, str):
        if ':\\' in value or value.startswith(('C:', 'artifacts\\', 'artifacts/', '/NHNHOME/')):
            return None
    return value


def config_links(path):
    data = read(path)
    for name in ('render_asset', 'collision_asset'):
        text = data[name]
        relative = PurePosixPath(text)
        assert not relative.is_absolute() and '..' not in relative.parts and '\\' not in text
        assert (path.parent / text).is_file()
    assert data['scale'] == [1., 1., 1.]


def main(source):
    source = source.resolve()
    bundle = source / 'bundle/travel_packing_assets_v1'
    prepared_path, bundle_path = source / 'prepared_asset_manifest.json', bundle / 'manifest.json'
    assert sha(prepared_path) == PREPARED_SHA and sha(bundle_path) == BUNDLE_SHA
    prepared = {a['key']: a for a in read(prepared_path)['assets']}
    selected = read(bundle_path)['assets']
    expected = set(GROUPS) | {key for members in GROUPS.values() for key in members}
    assert len(selected) == len(prepared) == 16 and {a['key'] for a in selected} == expected
    manifest_path = ROOT / 'assets/manifest.json'
    manifest = read(manifest_path)
    previous = deepcopy(manifest['files'])
    for row in previous:
        path = ROOT / row['path']
        assert path.stat().st_size == row['size_bytes'] and sha(path) == row['sha256']
    inventory_path = ROOT / 'assets/family_travel_packing_v2.json'
    if inventory_path.exists():
        raise FileExistsError('Preserve an existing migration; choose a new version.')
    records = ROOT / 'assets/sources/family_travel_packing_v2'
    evidence = records / 'evidence'
    evidence.mkdir(parents=True, exist_ok=False)
    new_metadata, new_payload = [], []

    def copy_metadata(origin, destination):
        shutil.copyfile(origin, destination)
        new_metadata.append(destination)
        return destination.relative_to(ROOT).as_posix()

    attribution_evidence = copy_metadata(bundle / 'ATTRIBUTION.txt', evidence / 'original_ATTRIBUTION.txt')
    static_pages = {
        'suitcase': ('rolling-suitcase-ee9d7578.html', 'suitcase_source_page.html'),
        'toiletry_bag': ('wash-kit-travel-storage-9c78c63f.html', 'toiletry_bag_source_page.html'),
    }
    page_paths = {key: copy_metadata(source / 'bag_candidates' / original, evidence / target)
                  for key, (original, target) in static_pages.items()}
    assets = []
    for a in selected:
        key = a['key']
        p = prepared[key]
        original_mesh, original_config = bundle / a['mesh'], bundle / a['object_config']
        assert sha(original_mesh) == p['mesh_sha256'] and sha(original_config) == p['config_sha256']
        if key in MISSING:
            destination = ROOT / 'assets/payloads/family_travel_packing_v2/objects' / key
            destination.mkdir(parents=True, exist_ok=False)
            mesh, config = destination / 'mesh.glb', destination / original_config.name
            shutil.copyfile(original_mesh, mesh)
            shutil.copyfile(original_config, config)
            new_payload.extend([mesh, config])
        else:
            destination = ROOT / 'assets/payloads/travel_packing_assets_v1/objects' / key
            mesh, config = destination / 'mesh.glb', destination / original_config.name
        assert sha(mesh) == p['mesh_sha256'] and sha(config) == p['config_sha256']
        config_links(config)
        origin = bundle / a['source_record']
        record = portable(read(origin))
        record['source_record_original_sha256'] = sha(origin)
        record['record_projection'] = 'Portable projection of pinned original source JSON; machine-local acquisition paths/counters omitted; original source URLs and hashes retained.'
        record['original_attribution_evidence'] = attribution_evidence
        if key in static_pages:
            source_evidence = page_paths[key]
        else:
            raw = source / Path(p['source'].replace('\\', '/'))
            source_evidence = copy_metadata(raw / 'metadata.pbtxt', evidence / (key + '_metadata.pbtxt'))
        record['source_license_evidence'] = source_evidence
        record_path = records / (key + '.json')
        write(record_path, record)
        new_metadata.append(record_path)
        bag = key if key in GROUPS else next(b for b, members in GROUPS.items() if key in members)
        assets.append(dict(id=key, key=key, label_ko=a['label_ko'], kind=a['kind'],
            bag_assignment=bag, source_group=p['group'], mesh=mesh.relative_to(ROOT).as_posix(),
            object_config=config.relative_to(ROOT).as_posix(), source_record=record_path.relative_to(ROOT).as_posix(),
            mesh_sha256=sha(mesh), mesh_bytes=mesh.stat().st_size,
            config_sha256=sha(config), config_bytes=config.stat().st_size,
            source_record_original_sha256=sha(origin), source_record_sha256=sha(record_path),
            extents_xyz_m=a['extents_xyz_m'], arbitrary_resize=False,
            migration='added_missing_exact_bytes' if key in MISSING else 'reused_existing_exact_bytes',
            resource_available=True, repo_payload_included=True,
            source_CPU_preparation='PASS_NOT_NATIVE',
            historical_one_backpack_pilot_used=key in {'backpack', 'reading_book', 'crayons', 'handheld_game'},
            historical_pilot_scope='Standing timed static reach and hidden same-ID membership; not four-bag seated packing.',
            new_four_bag_native_validated=False, seated_packing_motion_applied=False,
            interior_or_opening_affordance_validated=False))
    inventory = dict(schema='family_travel_packing_asset_inventory_v2',
        status='RESOURCES_INCLUDED_NEW_NATIVE_LAYOUT_PENDING', asset_count=16, bag_count=4, content_count=12,
        groups=[dict(bag=key, member_ids=members) for key, members in GROUPS.items()],
        source_bundle_manifest_sha256=BUNDLE_SHA, source_prepared_manifest_sha256=PREPARED_SHA,
        reused_mesh_config_pairs=9, added_mesh_config_pairs=7, added_payload_files=14,
        bytes_no_resize=True, new_native_runs=0, new_model_runs=0,
        historical_pilot='One backpack with reading_book, crayons and handheld_game; standing static packing abstraction only.',
        requested_motion_status='Seated packing, seat transitions, four-bag working layout and native hand/foot fitting remain pending.',
        assets=assets)
    write(inventory_path, inventory)
    new_metadata.append(inventory_path)
    attribution_path = ROOT / 'assets/ATTRIBUTION.md'
    with attribution_path.open('a', encoding='utf-8', newline='') as stream:
        stream.write('\n## Family travel packing v2 resource selection\n\n'
            '`family_travel_packing_v2.json` restores the original four-bag, twelve-content selection. '
            'Nine exact mesh/config pairs reuse the existing travel payloads; seven missing pairs are copied without resizing. '
            'The 14 Google Scanned Objects models (including the reading book, hat, hand towel, single sneaker, snack cup '
            'and two chocolate products) retain Copyright 2020 Google LLC and CC BY 4.0 attribution. '
            'The suitcase and toiletry pouch retain their original Innerscene CC0 declarations.\n\n'
            'All sixteen portable source records in `sources/family_travel_packing_v2/` retain original-record SHA256, '
            'upstream URLs and license metadata. Saved GSO license metadata, the two Innerscene source pages and the '
            'original attribution notice accompany them in `evidence/`. No bag opening, interior geometry, seated human '
            'motion or four-bag native task validation is established by including these resources.\n')
    for row in manifest['files']:
        if row['path'] == 'assets/ATTRIBUTION.md':
            row.update(size_bytes=attribution_path.stat().st_size, sha256=sha(attribution_path))
    for path in new_metadata + new_payload:
        manifest['files'].append(dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                                     size_bytes=path.stat().st_size,
                                     kind='payload' if path in new_payload else 'metadata'))
    payload = [r for r in manifest['files'] if r['kind'] == 'payload']
    manifest.update(payload_file_count=len(payload), local_payload_file_count=len(payload),
                    payload_bytes=sum(r['size_bytes'] for r in payload))
    write(manifest_path, manifest)
    assert len(new_payload) == 14 and len({r['path'] for r in manifest['files']}) == len(manifest['files'])
    for before, after in zip(previous, manifest['files']):
        if before['path'] != 'assets/ATTRIBUTION.md':
            assert before == after
    for row in manifest['files']:
        path = ROOT / row['path']
        assert path.stat().st_size == row['size_bytes'] and sha(path) == row['sha256']
    print(json.dumps(dict(status='PASS', assets=len(assets), reused_pairs=9, added_pairs=7,
        new_payload_files=len(new_payload), new_metadata_files=len(new_metadata),
        inventory_rows=len(manifest['files']), payload_files=len(payload), payload_bytes=manifest['payload_bytes'],
        all_original_payload_hashes_preserved=True, all_16_config_links_valid=True,
        native_or_model_runs=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='Pinned completed local travel collection root')
    main(parser.parse_args().source)
