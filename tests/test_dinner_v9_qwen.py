"""New bridge boundaries only: no Habitat/model/server/native launch."""
from copy import deepcopy
import json
from pathlib import Path
from contextlib import contextmanager
import uuid
from types import SimpleNamespace as NS
import unittest

from household_state_bench.dinner_v9_qwen import (
    CATALOG, INGREDIENT_IDS, TABLE_SETTING_IDS, REGIONS, PROTOCOL_ID,
    DinnerV9Dispatcher, DinnerV9ModelLoop, build_request, export_sample,
    parse_action, protocol, validate_full112_args,
)
from household_state_bench.dinner_workflow import DinnerWorkflow, DinnerConfig


def flow():
    f=DinnerWorkflow(DinnerConfig(ingredients=INGREDIENT_IDS,table_settings=TABLE_SETTING_IDS,
        wash_seconds=5.,chop_seconds=4.,cook_seconds=25.,require_human_stir=True,
        stir_after_each_add_seconds=4.,human_can_supply_ingredients=True,chop_uses_tool_grasp=True,
        require_postcook_cleanup=True,serve_in_bowls=True,shared_postcook_tasks=True,
        portion_seconds=12.,retain_qualified_work_for_release=True),private_policy='private_dinner_priority_03')
    keys=INGREDIENT_IDS+TABLE_SETTING_IDS+('meal_pot',)
    f.bind_native_ids({k:i+100 for i,k in enumerate(keys)})
    f.bind_cleanup_tools(dict(kitchen_knife=200,cutting_board=201))
    f.bind_serving_bowls(dict(soup_bowl_1=202,soup_bowl_2=203),ladle_native_id=204,
        initial_locations=dict(soup_bowl_1='serving_counter',soup_bowl_2='serving_counter'))
    return f


def kwargs(f):
    return dict(tick=0,native_time_seconds=0.,actual_locations=dict(f.locations),
        native_held_object=lambda a:None,native_at_source=lambda k,s:True,native_bowl_filled=lambda k:True)


def packet():
    from PIL import Image
    I=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
    frames={k:Image.new('RGB',(1200,900)if k=='bird'else(776,400),(40,60,80))for k in('bird','human','robot')}
    cameras={k:dict(view=I,projection=I,width=v.width,height=v.height)for k,v in frames.items()}
    return dict(tick=0,native_time_seconds=0.,frame_id=0,frames=frames,cameras=cameras,
        identity_positions=[dict(key='plate_1',world_point=[0.,0.,0.])],
        fixed_kitchen_observation=dict(tick=0,native_time_seconds=0.,
            image=Image.new('RGB',(600,600),(50,70,90)),camera=dict(view=I,projection=I,width=600,height=600)))


class DinnerV9Bridge(unittest.TestCase):
    def test_common_terminal_requires_raw_success_error_free_and_actual_close(self):
        import runpy
        worker=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/run_dinner_v9_qwen_worker_v1.py'))
        check=worker['closed_current_terminal'];raw=dict(success=True,current_terminal=True)
        self.assertTrue(check(raw,None,True))
        for error,closed in((None,False),('cleanup error',True),('runtime error',False)):
            self.assertFalse(check(raw,error,closed))
        self.assertFalse(check(None,None,True))
        self.assertFalse(check(dict(success=False,current_terminal=True),None,True))
        self.assertEqual(raw,dict(success=True,current_terminal=True))

    def test_child_output_aliases_cannot_diverge(self):
        import runpy
        worker=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/run_dinner_v9_qwen_worker_v1.py'))
        validate=worker['output_from_plan']
        self.assertEqual(validate(dict(output='outputs/a',out='outputs/a')),Path('outputs/a').resolve())
        for p in(dict(out='outputs/a'),dict(output='outputs/a',out='outputs/b')):
            with self.assertRaises(ValueError):validate(p)

    def test_full_static_catalog_has_all17_actions_without_old_serve_pot(self):
        self.assertEqual(len(CATALOG),17)
        self.assertIn('SUPPLY_INGREDIENT onion',CATALOG)
        self.assertIn('DELIVER_FILLED_BOWL soup_bowl_2',CATALOG)
        self.assertIn('CLEAR_USED_TOOL cutting_board',CATALOG)
        for raw in('SERVE_POT','```\nWAIT\n```','I will wait\nWAIT','WAIT\nPLACE_SETTING plate_1'):
            with self.assertRaises(ValueError):parse_action(raw)
        self.assertEqual(parse_action(' WAIT ')['text'],'WAIT')

    def test_settings_before_cooking_accepted_but_no_premature_success(self):
        f=flow();d=DinnerV9Dispatcher(f);self.assertFalse(f.meal_ready)
        r=d.dispatch('PLACE_SETTING spoon_2',**kwargs(f))
        self.assertEqual(r['status'],'ACCEPTED');self.assertEqual(d.feedback,[])
        self.assertEqual(len(f.pending_transports),1)
        self.assertEqual(r['transport']['destination'],'dining_table')
        with self.assertRaises(ValueError):
            d.finish_transport(r['transport_id'],tick=10,actual_location='dining_table',native_evidence={})
        self.assertEqual(d.feedback,[]);self.assertIsNotNone(d.pending)

    def test_bowl_requires_both_current_fill_and_native_fill(self):
        f=flow();d=DinnerV9Dispatcher(f)
        self.assertEqual(d.dispatch('DELIVER_FILLED_BOWL soup_bowl_1',**kwargs(f))['status'],'REJECTED_PRECONDITION')
        f.filled_bowls.add('soup_bowl_1');k=kwargs(f);k['native_bowl_filled']=lambda x:False
        self.assertEqual(d.dispatch('DELIVER_FILLED_BOWL soup_bowl_1',**k)['status'],'REJECTED_PRECONDITION')
        r=d.dispatch('DELIVER_FILLED_BOWL soup_bowl_1',**kwargs(f))
        self.assertEqual(r['status'],'ACCEPTED');self.assertEqual(r['transport']['source'],'serving_counter')
        self.assertEqual(d.catalog,CATALOG)

    def test_cleanup_waits_for_real_cooking_precondition_not_menu_mask(self):
        f=flow();d=DinnerV9Dispatcher(f)
        r=d.dispatch('CLEAR_USED_TOOL cutting_board',**kwargs(f))
        self.assertEqual(r['status'],'REJECTED_PRECONDITION')
        self.assertIn('CLEAR_USED_TOOL cutting_board',d.catalog)
        self.assertEqual(d.pending,None);self.assertEqual(f.pending_transports,{})

    def test_WAIT_ACK_is_elapsed_time_only_and_no_early_ack(self):
        f=flow();d=DinnerV9Dispatcher(f)
        d.dispatch('WAIT',**kwargs(f));self.assertEqual(d.feedback,[])
        with self.assertRaises(ValueError):d.finish_wait(tick=9,native_time_seconds=.9)
        d.finish_wait(tick=10,native_time_seconds=1.)
        self.assertEqual(d.feedback[-1]['outcome'],'WAIT_COMPLETED');self.assertFalse(f.meal_ready)

    @contextmanager
    def fixture(self):
        base=Path(__file__).resolve().parents[1]/'build/unit-fixtures/dinner-v9-qwen'
        base.mkdir(parents=True,exist_ok=True)
        # Windows managed tempfile mode0700 can deny the same runner access.
        # A unique ordinary workspace directory stays as ignored CPU evidence.
        path=base/('case_'+uuid.uuid4().hex);path.mkdir()
        yield str(path)

    def test_static_public_request_has3images_no_private_metadata_and_truthfulACK(self):
        with self.fixture()as tmp:
            p=Path(tmp)/'sample';regions={k:[0.,0.,0.]for k in REGIONS}
            export_sample(p,packet(),[],regions,999)
            meta=json.loads((p/'metadata.json').read_text());meta['secret_human_future']='DO_NOT_SEND'
            (p/'metadata.json').write_text(json.dumps(meta))
            req=build_request(p,[]);content=req['messages'][0]['content'];text=content[-1]['text']
            self.assertEqual([x['type']for x in content],['image_url']*3+['text'])
            self.assertNotIn('DO_NOT_SEND',text);self.assertNotIn('999',text)
            self.assertEqual(req['chat_template_kwargs'],dict(enable_thinking=False))
            self.assertEqual(req['max_tokens'],192)
            self.assertIn('table setting does not require cooking to finish',text)
            (p/'robot.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):build_request(p,[])

    def test_private_or_future_ACK_fields_cannot_enter_request(self):
        with self.fixture()as tmp:
            p=Path(tmp)/'sample';export_sample(p,packet(),[],{k:[0.,0.,0.]for k in REGIONS},0)
            bad=dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=0,tick_end=0,detail='elapsed',future_human='secret')
            with self.assertRaises(ValueError):build_request(p,[bad])
            future=dict(bad);future.pop('future_human');future['tick_end']=1
            with self.assertRaises(ValueError):build_request(p,[future])

    def test_inference_timeout_or_clock_drift_never_dispatches_or_fabricatesACK(self):
        class Model:
            def choose(self,*a):raise TimeoutError('unreturned HTTP')
        class Dispatcher:
            pending=None;feedback=[]
            def dispatch(self,*a,**k):raise AssertionError('Must not dispatch after timeout')
        with self.fixture()as tmp:
            loop=DinnerV9ModelLoop(tmp,port=1,model_root='unused',region_anchors={k:[0.,0.,0.]for k in REGIONS},native_clock=lambda:0.,model=Model())
            with self.assertRaises(TimeoutError):loop.choose(tick=0,recorder=NS(capture_for_model=lambda tick:packet()),
                dispatcher=Dispatcher(),event_prefix_length=0,dispatch_kwargs={})
            self.assertEqual(loop.decisions,[]);self.assertEqual(Dispatcher.feedback,[])
        with self.fixture()as tmp:
            clocks=iter([0.,.1]);loop=DinnerV9ModelLoop(tmp,port=1,model_root='unused',region_anchors={},native_clock=lambda:next(clocks),model=Model())
            with self.assertRaises(RuntimeError):loop.choose(tick=0,recorder=NS(capture_for_model=lambda tick:packet()),
                dispatcher=Dispatcher(),event_prefix_length=0,dispatch_kwargs={})
            self.assertEqual(loop.decisions,[])

    def test_full112_arguments_reject_old_task_shorter_deadline_and_motion_switch(self):
        args=NS(scenario_version='v8',human_motion_profile='natural_v9',portion_motion_profile='legacy',
            private_policy='private_dinner_priority_03',wash_seconds=5.,chop_seconds=4.,cook_seconds=25.,seconds=900.,
            max_decisions=64,protocol_version=PROTOCOL_ID,robot_controller='frozen_qwen27b',setup_only=False,
            bird_camera='original',stove_closeup_qa=True,portion_stance_plan='preserved',wash_stance_plan='preserved')
        validate_full112_args(args)
        for key,value in(('seconds',500.),('scenario_version','v4'),('portion_motion_profile','natural_v9')):
            changed=deepcopy(args);setattr(changed,key,value)
            with self.assertRaises(ValueError):validate_full112_args(changed)


if __name__=='__main__':unittest.main()
