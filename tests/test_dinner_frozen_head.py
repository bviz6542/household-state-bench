"""CPU/NumPy data contracts only; fixtures never train or emulate real features."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import unittest
import uuid

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('dinner_frozen_head_contract_tests',ROOT/'scripts/dinner_frozen_head.py')
HEAD=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(HEAD)


class FrozenHeadContractTests(unittest.TestCase):
    def setUp(self):
        self.base=(ROOT/'build/frozen-head-contract-tests'/uuid.uuid4().hex).resolve()
        self.assertTrue(self.base.is_relative_to((ROOT/'build').resolve()));self.base.mkdir(parents=True)
        self.addCleanup(lambda:shutil.rmtree(self.base))

    def save(self,name,value):
        path=self.base/name;path.write_text(json.dumps(value),encoding='utf8');return path

    def dataset(self):
        episodes=[]
        for i,(policy,split)in enumerate(HEAD.SPLITS.items()):
            episodes.append(dict(episode_id='teacher%d'%i,private_policy=policy,split=split,
                status='COMPLETE',native_reference_success=True,
                usage='TRAINING'if split=='train'else'REFERENCE_ONLY_NOT_TRAINING',model_calls=0,
                samples=[dict(sample_id='sample%d'%i,sample_dir='outputs/teacher%d/decision_0000'%i,
                    metadata_sha256='a'*64,own_ack_prefix_sha256='b'*64,target_action='WAIT',
                    native_outcome='WAIT_COMPLETED',teacher_decision_index=0,ack_index=0)]))
        return dict(schema='dinner_frozen_head_dataset_v1',protocol_version='v3',teacher_only=True,model_calls=0,
            status='COMPLETE',native_reference_success=True,episodes=episodes)

    def cache(self):
        dataset=self.dataset()
        for i,episode in enumerate(dataset['episodes']):
            directory=self.base/('outputs/teacher%d'%i);packet=directory/'decision_0000';packet.mkdir(parents=True)
            (packet/'metadata.json').write_text(json.dumps(dict(tick=0,native_time_seconds=0.)),encoding='utf8')
            (packet/'own_ack_prefix.json').write_text('[]',encoding='utf8')
            sample=episode['samples'][0];sample['metadata_sha256']=HEAD.sha(packet/'metadata.json');sample['own_ack_prefix_sha256']=HEAD.sha(packet/'own_ack_prefix.json')
            values={'execution_freeze.json':dict(private_policy=episode['private_policy']),
                'result.json':dict(private_policy=episode['private_policy'],status='COMPLETE',success=True,model_calls=0),
                'owned_cleanup.json':dict(owned_environment_closed=True),
                'teacher_decisions.json':[dict(index=0,sample='decision_0000',target_action='WAIT',native_outcome='WAIT_COMPLETED',ack_index=0,tick=0,native_time_seconds=0.)],
                'robot_feedback.json':[dict(action='WAIT',outcome='WAIT_COMPLETED',success=True,tick_start=0,tick_end=10)]}
            for name,value in values.items():(directory/name).write_text(json.dumps(value),encoding='utf8')
            episode['source_dir']='outputs/teacher%d'%i;episode['source_files']={name:HEAD.sha(directory/name)for name in values}
        source=self.save('dataset.json',dataset);rows=[]
        for i,row in enumerate(HEAD.dataset_rows(dataset)):
            name='contract_only_%d.npy'%i;np.save(self.base/name,np.full(4,i+1,dtype=np.float32),allow_pickle=False)
            rows.append(dict(row,feature_file=name,feature_sha256=HEAD.sha(self.base/name)))
        cache=dict(schema='dinner_frozen_head_feature_cache_v1',status='COMPLETE',feature_origin=HEAD.FEATURE_ORIGIN,
            model=HEAD.MODEL_ID,revision=HEAD.REVISION,action_catalog=list(HEAD.ACTIONS),hidden_dim=4,
            samples=rows,actual_forward_calls=3,trainable_backbone_parameters=0,backbone_training=False,optimizer_steps=0,
            labels_passed_to_backbone=False,private_policy_passed_to_backbone=False,dataset_path=str(source),dataset_sha256=HEAD.sha(source))
        cache.update(repo=str(self.base),teacher_sources_verified=True)
        return self.save('cache.json',cache),cache,source

    def test_explicit_teacher_split_rejects_heldout_training_and_failed_labels(self):
        data=self.dataset();rows=HEAD.dataset_rows(data)
        self.assertEqual([r['split']for r in rows],['train','train','heldout'])
        for mutate in(lambda d:d['episodes'][2].update(split='train',usage='TRAINING'),
            lambda d:d['episodes'][0]['samples'][0].update(native_outcome='REJECTED_PRECONDITION'),
            lambda d:d['episodes'][0]['samples'][0].update(target_action='CLEAN potato'),
            lambda d:d['episodes'][0].update(status='TASK_TIMEOUT',native_reference_success=False),
            lambda d:d.update(teacher_only=False)):
            bad=deepcopy(data);mutate(bad)
            with self.assertRaises(ValueError):HEAD.dataset_rows(bad)

    def test_cross_split_duplicate_and_noncanonical_packet_paths_fail(self):
        for path in('outputs/../secret','outputs/./teacher0/decision_0000','C:/external/packet','outputs\\packet'):
            bad=self.dataset();bad['episodes'][0]['samples'][0]['sample_dir']=path
            with self.subTest(path=path),self.assertRaises(ValueError):HEAD.dataset_rows(bad)
        bad=self.dataset();bad['episodes'][2]['samples'][0]['sample_dir']=bad['episodes'][0]['samples'][0]['sample_dir']
        with self.assertRaisesRegex(ValueError,'repeated source'):HEAD.dataset_rows(bad)

    def test_forward_contract_requires_explicit_memory_bounded_logits_support(self):
        def actual_signature_shape(input_ids=None,logits_to_keep=0,**kwargs):pass
        self.assertEqual(HEAD.feature_forward_options(actual_signature_shape),
            dict(output_hidden_states=True,use_cache=False,return_dict=True,logits_to_keep=1))
        def unsupported(**kwargs):pass
        with self.assertRaisesRegex(ValueError,'actual HF forward'):HEAD.feature_forward_options(unsupported)

    def test_numpy_vector_contract_rejects_nan_zero_wrong_shape_or_precision(self):
        self.assertEqual(HEAD.validate_feature(np.ones(4,dtype=np.float32),4).shape,(4,))
        for value in(np.zeros(4,dtype=np.float32),np.array([1,2,np.nan,4],dtype=np.float32),np.ones(3,dtype=np.float32),np.ones(4,dtype=np.float64)):
            with self.subTest(shape=value.shape,dtype=value.dtype),self.assertRaises(ValueError):HEAD.validate_feature(value,4)

    def test_cache_cannot_relabel_policy03_as_training_or_change_target(self):
        path,cache,source=self.cache();_,features,labels=HEAD.load_feature_cache(path)
        self.assertEqual(features.shape,(3,4));self.assertEqual(labels.tolist(),[11,11,11])
        cache['samples'][2].update(private_policy='private_dinner_priority_01',split='train')
        self.save('cache.json',cache)
        with self.assertRaisesRegex(ValueError,'original teacher manifest'):HEAD.load_feature_cache(path)

    def test_original_dataset_or_cached_array_change_is_not_silent(self):
        path,cache,source=self.cache();np.save(self.base/cache['samples'][0]['feature_file'],np.ones(4,dtype=np.float32)*99,allow_pickle=False)
        with self.assertRaisesRegex(ValueError,'path/hash changed'):HEAD.load_feature_cache(path)
        source.write_text('{}',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'split/label manifest changed'):HEAD.load_feature_cache(path)

    def test_policy03_source_cannot_be_renamed01_even_with_rehashed_dataset(self):
        path,cache,source=self.cache();dataset=HEAD.read(source)
        episode=dataset['episodes'][2];episode.update(private_policy='private_dinner_priority_01',split='train',usage='TRAINING')
        with self.assertRaisesRegex(ValueError,'Native private-policy receipt'):HEAD.attested_dataset_rows(dataset,self.base)
        dataset=HEAD.read(source);dataset['episodes'][0]['samples'][0]['target_action']='SERVE_POT'
        dataset['episodes'][0]['samples'][0]['native_outcome']='SUCCESS'
        with self.assertRaisesRegex(ValueError,'actual completed teacher action'):HEAD.attested_dataset_rows(dataset,self.base)


if __name__=='__main__':unittest.main()
