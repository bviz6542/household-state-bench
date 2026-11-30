"""Synthetic saved-source resolver tests; no real inference or task claim."""
import base64
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import unittest
import uuid
import zlib

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('observation_resolver',ROOT/'scripts/resolve_family_observation_probe.py')
RESOLVE=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(RESOLVE)


def png(color):
    def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    scan=b''.join(b'\0'+bytes(color)*64 for _ in range(64))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',64,64,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(scan))+chunk(b'IEND',b'')


class ObservationResolverTests(unittest.TestCase):
    def setUp(self):
        self.base=ROOT/'build/observation-resolver-tests'/uuid.uuid4().hex;self.base.mkdir(parents=True)
        self.source=self.base/'source';self.source.mkdir();self.output=self.base/'resolved'
        self.plan=deepcopy(json.loads((ROOT/'configs/family_observation_probe_v1.plan.json').read_text(encoding='utf-8')))
        self.planfile=self.base/'plan.json';self.save(self.planfile,self.plan)
        self.protocols={}
        for version in ('v2','v4'):
            raw=(ROOT/'benchmark/scenarios/family_travel_packing_v2'/('inference_protocol_'+version+'.json')).read_bytes()
            path=self.source/'src/household_state_bench/data/scenarios/family_travel_packing_v2'/('inference_protocol_'+version+'.json')
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw);self.protocols[version]=json.loads(raw)
        context=self.source/self.plan['model_visible_input']['static_context_source'];context.parent.mkdir(parents=True,exist_ok=True)
        context.write_bytes((ROOT/self.plan['model_visible_input']['static_context_source']).read_bytes())
        for i,case in enumerate(self.plan['operator_only_cases']):self.case(i,case)

    def save(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')

    def sample(self,index):
        case=self.plan['operator_only_cases'][index]
        return self.source/case['source_run']/case['episode']/'decisions/0063'

    def case(self,index,case):
        batch=self.source/case['source_run'];episode=batch/case['episode'];sample=episode/'decisions/0063';sample.mkdir(parents=True)
        version=case['source_input_protocol']
        self.save(batch/'controller_config.json',dict(condition='identity_captioned',protocol_version=version,
            PRIVATE_OPERATOR_SECRET='PRIVATE_FUTURE_SECRET'))
        self.save(batch/'summary.json',dict(status='COMPLETED_THREE_PILOTS',error=None))
        self.save(batch/'controller_state.json',dict(status='COMPLETED_THREE_PILOTS',gpu_lock_held=False))
        self.save(episode/'result.json',dict(status='DECISION_LIMIT',success=False,completed_model_calls=64))
        self.save(episode/'owned_cleanup.json',dict(owned_environment_closed=True))
        history=[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=i-1,tick_end=i,
                      detail='past '+str(i))for i in range(1,11)]
        history[4]['detail']='literal nested '+RESOLVE.ACK_HEADER+' text, not the extraction boundary'
        later=dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=10,tick_end=10,detail='FUTURE_NOT_ALLOWED')
        self.save(episode/'robot_feedback.json',history+[later])
        events=[dict(event='qwen_execution_feedback',tick=row['tick_end'],native_time_seconds=row['tick_end']/10.,**row)for row in history]
        events.append(dict(event='qwen_execution_feedback',tick=10,native_time_seconds=1.,**later))
        self.save(episode/'events.json',events)
        self.save(episode/'model_decisions.json',[dict(decision_index=63,tick=10,native_time_seconds=1.,raw_text='ORIGINAL_ANSWER_NEVER_INPUT')])
        self.save(episode/'private_analysis/decision_contexts.json',[dict(active_bag='PRIVATE_FUTURE_SECRET')])
        self.save(episode/'initial_geometry.json',dict(private_reference_only='PRIVATE_FUTURE_SECRET'))
        prompt='ORIGINAL_ACTION_INSTRUCTIONS_NOT_PROBE\n';(sample/'prompt.txt').write_bytes(prompt.encode())
        rows=[];content=[]
        for j,(view,name)in enumerate(zip(RESOLVE.IMAGE_ORDER,('model_bird.png','human.png','robot.png'))):
            raw=png([20+index,50+j,80]);(sample/name).write_bytes(raw)
            rows.append(dict(view=view,path=name,sha256=RESOLVE.sha(raw),width=64,height=64))
            content.append(dict(type='image_url',image_url={'url':'data:image/png;base64,'+base64.b64encode(raw).decode()}))
        protocol=self.protocols[version];bags=[r['id']for r in protocol['bag_assignments']]
        items=[x for x in protocol['object_ids']if x not in bags]
        actions=['SUPPLY_ITEM '+x for x in items]+['RETURN_ITEM '+x for x in items]+['DELIVER_READY_BAG '+x for x in bags]+['WAIT']
        content.append(dict(type='text',text=prompt+RESOLVE.ACK_HEADER+json.dumps(history[-8:],ensure_ascii=False)
                            +RESOLVE.ACTION_HEADER+'\n'.join(actions)))
        self.save(sample/'inference_request.json',dict(model='qwen3.8-27b',messages=[dict(role='user',content=content)]))
        proto=self.source/'src/household_state_bench/data/scenarios/family_travel_packing_v2'/('inference_protocol_'+version+'.json')
        self.save(sample/'metadata.json',dict(condition='identity_captioned',protocol_version=version,
            model_image_order=RESOLVE.IMAGE_ORDER,raw_image_order=RESOLVE.IMAGE_ORDER,model_images=rows,
            viewer_progress_in_model_inputs=False,future_human_plan_included=False,privileged_current_state=False,
            tick=10,native_time_seconds=1.,ack_id=10,prompt={'sha256':RESOLVE.sha(prompt.encode())},
            protocol_sha256_kind='packaged_file_bytes',protocol_sha256=RESOLVE.sha(proto.read_bytes()),
            current_source_provenance={'camera_metadata':{'different_per_case':index}}))

    def test_six_exact_images_and_original_prequery_acks_not_final_last8(self):
        before={str(p):RESOLVE.sha(p.read_bytes())for p in self.source.rglob('*')if p.is_file()}
        report=RESOLVE.resolve(self.planfile,self.source,self.output)
        self.assertEqual(report['eligible_cases'],6);self.assertEqual(report['skipped_cases'],0)
        self.assertEqual(report['annotation_status'],'PENDING');self.assertFalse(report['model_query_permitted'])
        self.assertEqual(report['model_requests'],0)
        for i in range(6):
            dest=self.output/('case%02d'%(i+1));sample=self.sample(i)
            for n,name in enumerate(('model_bird.png','human.png','robot.png'),1):
                self.assertEqual((dest/('image'+str(n)+'.png')).read_bytes(),(sample/name).read_bytes())
            public=json.loads((dest/'prompt.json').read_text(encoding='utf-8'))
            text=(dest/'prompt.txt').read_text(encoding='utf-8')
            self.assertNotIn('FUTURE_NOT_ALLOWED',text);self.assertNotIn('PRIVATE_FUTURE_SECRET',text)
            self.assertNotIn('ORIGINAL_ACTION_INSTRUCTIONS',text);self.assertNotIn('private_priority_',text)
            self.assertNotIn(str(self.source),text);self.assertNotIn('Choose exactly one action',text)
            self.assertEqual(public['own_prior_robot_feedback'][-1]['detail'],'past 10')
            self.assertEqual(len(public['own_prior_robot_feedback']),8)
            self.assertEqual(len(public['questions']),4)
            private=json.loads((self.output/'operator'/('case%02d'%(i+1))/'source_provenance.json').read_text())
            self.assertEqual(private['ack_id'],10);self.assertEqual(private['pre_query_ack_count'],10)
            self.assertEqual(private['camera_metadata'],{'different_per_case':i})
        self.assertEqual(before,{str(p):RESOLVE.sha(p.read_bytes())for p in self.source.rglob('*')if p.is_file()})

    def test_history_mismatch_same_tick_future_ack_is_rejected(self):
        path=self.sample(0)/'inference_request.json';request=json.loads(path.read_text())
        text=request['messages'][0]['content'][3]['text'];start=text.index(RESOLVE.ACK_HEADER)+len(RESOLVE.ACK_HEADER)
        _,end=json.JSONDecoder().raw_decode(text[start:])
        episode=self.sample(0).parents[1]
        final=json.loads((episode/'robot_feedback.json').read_text())[-8:]
        request['messages'][0]['content'][3]['text']=text[:start]+json.dumps(final)+text[start+end:];self.save(path,request)
        report=RESOLVE.resolve(self.planfile,self.source,self.output)
        self.assertEqual(report['status'],'SOURCE_BINDING_ERRORS_PENDING_REVIEW')
        self.assertEqual(report['cases'][0]['reason'],'SOURCE_BINDING_MISMATCH')
        self.assertFalse((self.output/'case01').exists())

    def test_missing63_and_infrastructure_are_skips_not_replacement_or_wrong_answers(self):
        (self.sample(1)/'metadata.json').unlink()
        alternate=self.sample(1).parent/'0062';alternate.mkdir();(alternate/'metadata.json').write_text('{}')
        episode=self.sample(2).parents[1];self.save(episode/'failure.json',{'error':'synthetic infrastructure error'})
        report=RESOLVE.resolve(self.planfile,self.source,self.output)
        self.assertEqual(report['eligible_cases'],4)
        self.assertEqual(report['cases'][1]['reason'],'MISSING_NOT_SELECTED_INCOMPLETE')
        self.assertEqual(report['cases'][2]['reason'],'SKIP_INFRASTRUCTURE_NOT_COMPARABLE')
        self.assertFalse((self.output/'case02').exists());self.assertFalse((self.output/'case03').exists())

    def test_image_tamper_and_existing_output_fail_closed(self):
        path=self.sample(0)/'human.png';path.write_bytes(png([1,2,3]))
        report=RESOLVE.resolve(self.planfile,self.source,self.output)
        self.assertEqual(report['cases'][0]['reason'],'SOURCE_BINDING_MISMATCH')
        before=(self.output/'resolved_manifest.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'already exists'):RESOLVE.resolve(self.planfile,self.source,self.output)
        self.assertEqual((self.output/'resolved_manifest.json').read_bytes(),before)

    def test_output_inside_immutable_batch_is_rejected_and_annotation_is_blank(self):
        batch=self.source/self.plan['operator_only_cases'][0]['source_run']
        with self.assertRaisesRegex(ValueError,'immutable'):RESOLVE.resolve(self.planfile,self.source,batch/'new_output')
        RESOLVE.resolve(self.planfile,self.source,self.output)
        template=json.loads((self.output/'operator/annotation_manifest.template.json').read_text())
        self.assertEqual(template['status'],'PENDING')
        self.assertTrue(all(q['reference']is None and q['scorable']is None for case in template['cases']for q in case['questions']))


if __name__=='__main__':unittest.main()
