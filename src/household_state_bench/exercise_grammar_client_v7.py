"""Same three-image/public-text client with declared static decoding metadata."""
import json
from pathlib import Path
import time
from urllib.request import Request,urlopen
from urllib.error import HTTPError

from .public_scene_qwen import PublicSceneQwenClient,public_request,save
from .exercise_static_grammar_v7 import request_condition

def grammar_request(sample,feedback,protocol,contract,max_tokens=192):
    payload,receipt=public_request(sample,feedback,protocol,max_tokens)
    payload['decoding_condition']=request_condition(contract)
    return payload,dict(receipt,static_decoding_condition=payload['decoding_condition'])

class ExerciseGrammarQwenClientV7(PublicSceneQwenClient):
    def __init__(self,*args,grammar_contract,**kwargs):
        super().__init__(*args,**kwargs);self.contract=grammar_contract
    def choose(self,sample_dir,feedback,protocol):
        self.count+=1;folder=self.out/('model_call_%04d'%self.count);folder.mkdir(exist_ok=False)
        payload,receipt=grammar_request(sample_dir,feedback,protocol,self.contract,self.max_tokens)
        save(folder/'request.json',payload);save(folder/'input_receipt.json',receipt)
        raw=json.dumps(payload,ensure_ascii=False,allow_nan=False).encode();started=time.monotonic()
        try:
            with urlopen(Request(self.url,data=raw,headers={'Content-Type':'application/json'}),timeout=self.timeout)as response:
                body=response.read()
            (folder/'response_bytes.json').write_bytes(body);response=json.loads(body)
            text=response['choices'][0]['message']['content']
            if not isinstance(text,str):raise ValueError('Missing literal model text')
            if response.get('decoding_condition')!=payload['decoding_condition']:
                raise ValueError('Server static decoding contract differs')
            valid=text.strip()in protocol['complete_static_grammar']
            result=dict(raw_text=text,action=text.strip()if valid else None,valid=valid,
                parse_error=None if valid else'NOT_ONE_STATIC_COMMAND',raw_response_path=str(folder/'response_bytes.json'),
                prompt_token_ids=response.get('prompt_token_ids'),suffix_token_ids=response['choices'][0].get('token_ids'),
                request_index=self.count,wall_seconds=time.monotonic()-started,output_repaired=False,
                hardmask=True,hardmask_scope='STATIC_TOKEN_GRAMMAR_ALL_SIX_NOT_CURRENT_CORRECTNESS',
                state_dependent_action_mask=False,decoding_condition=payload['decoding_condition'])
            save(folder/'decision.json',result);return result
        except BaseException as error:
            if isinstance(error,HTTPError):(folder/'response_error_bytes.json').write_bytes(error.read())
            save(folder/'error.json',dict(error=repr(error),request_index=self.count,wall_seconds=time.monotonic()-started,
                retry=False,output_repaired=False));raise
