"""Synthetic receipt contract tests; no actual native result is registered."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
import uuid

from household_state_bench.family_tasks import (
    REFERENCE_AUDIT_CHECKS, VALIDATED_REFERENCE_STATUS,
    load_family_definition, validate_family_definition,
)

ROOT = Path(__file__).resolve().parents[1]


def fixture(edit=None):
    directory = ROOT/'build/family-reference-evidence-tests'/uuid.uuid4().hex
    directory.mkdir(parents=True)
    values = {name: {} for name in REFERENCE_AUDIT_CHECKS}
    values['clean_complete_reference_scope'] = dict(model_calls=0, optimizer_steps=0, progress_complete=True)
    values['actual_twenty_human_work_completions'] = dict(SelectBag=4, PackItem=12, FinishBag=4)
    values['preserved_native_identity_and_release_events'] = dict(preserved_native_objects=16, native_pack_releases=12, native_deliveries=4)
    values['twelve_seated_packing_endpoint_pairs'] = dict(seated_packing_pairs=12, verified_endpoints=24)
    values['current_entrance_floor_nonoverlap_and_hands'] = dict(
        entrance_center_errors_m={bag: .001 for bag in ('backpack','suitcase','lunch_cooler','toiletry_bag')},
        pair_overlaps=[], native_hands_empty=True)
    values['conditional_wait_and_ownership_replay'] = dict(final_claims=0)
    values['owned_cleanup'] = dict(owned_environment_closed=True, other_process_signals=0)
    values['uncut_three_view_recording_and_two_second_hold'] = dict(
        frames=121, final_hold_frames=20, presentation_hold_seconds=2., native_hold_time_seconds=0.)
    values['source_video_hash_and_optional_actual_decode'] = dict(
        decoded=True, decode_status='PASS', sha256='2'*64, dimensions=[1600,1200], fps=10, decoded_frames=121)
    receipt = dict(schema='independent_family_reference_output_audit_v1', status='PASS',
        synthetic_contract_fixture=True, reference_scope='scripted_kinematic_native_reference',
        result_status='COMPLETE', selected_private_policy='private_priority_01', decode_video_requested=True,
        checks=[dict(name=name,status='PASS',evidence=value) for name,value in values.items()],
        source_receipts={name:dict(sha256='3'*64,bytes=1) for name in (
            'result.json','events.json','private_actual_sequence.json','frame_metadata.jsonl','cleanup.json',
            'owned_cleanup.json','initial_geometry.json','execution_freeze.json','human_pose_audit.json')})
    if edit:
        edit(receipt)
    data = (json.dumps(receipt, sort_keys=True)+'\n').encode()
    (directory/'synthetic_audit.json').write_bytes(data)
    task = deepcopy(load_family_definition())
    task.update(status=VALIDATED_REFERENCE_STATUS, validation_status=VALIDATED_REFERENCE_STATUS,
        native_reference_evidence=dict(scope='scripted_kinematic_native_reference',private_policy='private_priority_01',
            audit_receipt='synthetic_audit.json',audit_receipt_sha256=hashlib.sha256(data).hexdigest()))
    task['evaluation_plan']['validated_complete_native_reference_runs'] = 1
    task['roles']['human']['seated_pose_native_validated'] = True
    task['initial_setting']['new_layout_validated'] = True
    return task,directory


class FamilyReferenceEvidence(unittest.TestCase):
    def test_pending_definition_remains_pending_without_any_registered_result(self):
        task = deepcopy(load_family_definition())
        task.update(status='SCRIPTED_REFERENCE_IMPLEMENTED_PENDING_NATIVE_VALIDATION',validation_status='PENDING_NATIVE_REFERENCE_VALIDATION')
        task.pop('native_reference_evidence',None)
        task['evaluation_plan']['validated_complete_native_reference_runs']=0
        task['roles']['human']['seated_pose_native_validated']=False
        task['initial_setting']['new_layout_validated']=False
        report = validate_family_definition(task)
        self.assertEqual(report['native_reference_evidence']['validated_reference_runs'],0)
        self.assertNotIn('native_reference_evidence',task)
        self.assertFalse(task['native_ready'])

    def test_actual_registered_primary_receipt_bytes_match_and_are_decoded(self):
        task=load_family_definition()
        report=validate_family_definition(task)
        self.assertEqual(report['native_reference_evidence']['validated_reference_runs'],1)
        self.assertTrue(report['native_reference_evidence']['primary_policy_validated'])
        self.assertFalse(report['models_executed'])
        self.assertTrue(report['experimental_qwen_adapter_source_available'])

    def test_bound_decoded_primary_receipt_can_support_scoped_reference_only(self):
        task,directory = fixture()
        before = deepcopy(task)
        report = validate_family_definition(task,evidence_root=directory)
        self.assertEqual(task,before)
        self.assertEqual(report['stage'],VALIDATED_REFERENCE_STATUS)
        self.assertEqual(report['native_reference_evidence']['validated_reference_runs'],1)
        self.assertFalse(report['native_ready'])
        self.assertFalse(report['models_executed'])

    def test_failed_undecoded_wrong_policy_incomplete_or_model_receipts_fail(self):
        def group(receipt,name):
            return next(row for row in receipt['checks'] if row['name']==name)
        edits = (
            lambda r:r.update(status='FAIL'),
            lambda r:r.update(decode_video_requested=False),
            lambda r:r.update(selected_private_policy='private_priority_02'),
            lambda r:r['checks'].pop(),
            lambda r:r['checks'][0].update(status='FAIL'),
            lambda r:group(r,'source_video_hash_and_optional_actual_decode')['evidence'].update(decoded=False),
            lambda r:group(r,'clean_complete_reference_scope')['evidence'].update(model_calls=1),
            lambda r:group(r,'current_entrance_floor_nonoverlap_and_hands')['evidence'].update(pair_overlaps=[['backpack','suitcase']]),
        )
        for edit in edits:
            task,directory=fixture(edit)
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                validate_family_definition(task,evidence_root=directory)

    def test_receipt_binding_path_and_counts_fail_closed(self):
        edits = (
            lambda t:t['native_reference_evidence'].update(audit_receipt_sha256='0'*64),
            lambda t:t['native_reference_evidence'].update(audit_receipt='../outside.json'),
            lambda t:t['native_reference_evidence'].update(audit_receipt='C:outside.json'),
            lambda t:t['evaluation_plan'].update(validated_complete_native_reference_runs=2),
            lambda t:t.update(native_ready=True),
            lambda t:t['evaluation_plan'].update(new_Qwen_runs=1),
        )
        for edit in edits:
            task,directory=fixture()
            edit(task)
            with self.subTest(edit=edit),self.assertRaises(ValueError):
                validate_family_definition(task,evidence_root=directory)


if __name__=='__main__':
    unittest.main()
