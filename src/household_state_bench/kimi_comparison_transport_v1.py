"""Explicit model-interface binding for source-frozen household comparison arms.

Only model identity, media token and the provenance/HTTP constructor change.
Original public-request builders, parsers, own-history windows, dispatchers,
native skills and human policies remain untouched. Call only in an explicitly
launched comparison child; imports alone have no effect.
"""
import hashlib
import importlib
import json
from pathlib import Path

MODEL = 'moonshotai/Kimi-VL-A3B-Instruct'
REVISION = '398eede0903cd983a2bfa0cc634e9ac1d843f375'
SERVED = 'kimi-vl-a3b-instruct'
MEDIA_TOKEN = 163605


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bind_transport(root, *, receipt, expected_port):
    """Bind actual Kimi metadata while retaining exact original request logic."""
    root = Path(root).resolve()
    source = json.loads(Path(receipt).read_text(encoding='utf-8'))
    assert source['status'] == 'DOWNLOAD_VERIFIED'
    assert source['revision'] == REVISION and source['target'] == str(root)
    config = json.loads((root/'config.json').read_text(encoding='utf-8'))
    assert config['model_type'] == 'kimi_vl'
    assert config['media_placeholder_token_id'] == MEDIA_TOKEN
    modules = []
    for name in ('family_qwen_policy', 'family_livingroom_inputs',
                 'dinner_qwen_policy', 'dinner_v9_qwen', 'public_scene_qwen'):
        module = importlib.import_module('household_state_bench.'+name)
        before = {}
        for key, value in (('MODEL_ID',MODEL), ('MODEL_REVISION',REVISION),
                           ('SERVED_MODEL',SERVED), ('IMAGE_TOKEN',MEDIA_TOKEN)):
            if hasattr(module,key):
                before[key] = getattr(module,key)
                setattr(module,key,value)
        modules.append(dict(module=module.__name__, before=before,
                            unchanged_file_sha256=sha(module.__file__)))
    base = importlib.import_module('household_state_bench.family_qwen_policy')
    old_constructor = base.LocalFamilyQwen.__init__

    def constructor(self, port, *, model_root=None, served_model=SERVED,
                    timeout=1200., transport=None):
        if int(port)!=int(expected_port) or (model_root and Path(model_root).resolve()!=root):
            raise ValueError('Comparison arm must use its actual owned Kimi endpoint/root')
        if served_model!=SERVED:
            raise ValueError('Do not disguise Kimi under a Qwen served name')
        self.base='http://127.0.0.1:'+str(int(port))
        self.model_root,self.served_model=str(root),SERVED
        self.timeout,self.transport=float(timeout),transport
        models=self.request('/v1/models')['data']
        if len(models)!=1 or models[0]['id']!=SERVED or models[0]['root']!=str(root):
            raise ValueError('Different model at comparison endpoint')
        health=self.request('/health')
        if (health['model']!=MODEL or health['revision']!=REVISION
                or health['physical_gpu']!=0 or health['training'] is not False):
            raise ValueError('Actual original Kimi/GPU0 health required')
        self.provenance=dict(repo_id=MODEL,revision=REVISION,model_root=str(root),
            config_sha256=sha(root/'config.json'),verification_receipt=str(receipt),
            verification_sha256=sha(receipt),model_identity_is_not_legacy_class_name=True)

    base.LocalFamilyQwen.__init__=constructor
    return dict(schema='kimi_interface_only_binding_v1',model=MODEL,revision=REVISION,
        served_model=SERVED,media_token=MEDIA_TOKEN,modules=modules,
        replaced_method='LocalFamilyQwen.__init__ provenance/HTTP only',
        prior_constructor_module=old_constructor.__module__,
        public_request_builders_or_parsers_modified=False,
        native_skills_or_human_policy_modified=False,output_repair=False,training=False)
