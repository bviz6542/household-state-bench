from pathlib import Path
import os
import hashlib,json,subprocess,tempfile,time,urllib.request,urllib.error,traceback,sys
R=Path(__file__).resolve().parent;OUT=R/'actor_observations';OUT.mkdir(exist_ok=False)
URL='http://127.0.0.1:18790/';CLI=os.environ['HSB_CODEX_CLI']
def save(p,v):
 with p.open('x',encoding='utf8')as f:json.dump(v,f,ensure_ascii=False,indent=2)
def get(path):
 with urllib.request.urlopen(URL+path,timeout=15)as r:return r.read()
def post(route,v):
 req=urllib.request.Request(URL+route,data=json.dumps(v,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=20)as r:return json.load(r)
last=0;threads=set();started=time.monotonic()
try:
 while True:
  try:pending=json.loads(get('pending.json'))
  except (urllib.error.URLError,TimeoutError):
   if time.monotonic()-started>600:raise
   time.sleep(1);continue
  if pending['status']=='EPISODE_CLOSED':save(OUT/'closure.json',pending);print(json.dumps(pending),flush=True);break
  if pending['status']!='WAITING_FOR_ACTION' or pending['request_index']==last:time.sleep(.4);continue
  n=pending['request_index'];assert n==last+1
  step=OUT/('step_%04d'%n);step.mkdir();save(step/'public_manifest.json',pending);images=[]
  for item in pending['images']:
   data=get(item['path']);assert hashlib.sha256(data).hexdigest()==item['sha256']
   target=step/(item['view']+'.png');target.write_bytes(data);images.append(target)
  prompt=get(pending['prompt_path']);(step/'prompt.txt').write_bytes(prompt)
  args=[CLI,'exec','--ephemeral','--ignore-user-config','--skip-git-repo-check','--sandbox','read-only','--model','gpt-6-astra','-c','model_reasoning_effort="low"','--json','--output-last-message',str(step/'last_message.txt')]
  for im in images:args+=['--image',str(im)]
  save(step/'attempt.json',dict(request_index=n,request_sha256=pending['request_sha256'],model='gpt-6-astra',reasoning_effort='low',started_unix=time.time(),fresh_ephemeral=True,automatic_retry=False))
  start=time.monotonic()
  with tempfile.TemporaryDirectory(prefix='astra-h3-decision-')as isolated:
   args+=['--cd',isolated,'-']
   with (step/'events.jsonl').open('xb')as stdout,(step/'stderr.txt').open('xb')as stderr:
    process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=stdout,stderr=stderr)
    save(step/'owned_cli_pid.json',dict(pid=process.pid))
    process.stdin.write(prompt);process.stdin.close()
    try:process.wait(timeout=1100)
    except BaseException:
     if process.poll()is None:process.kill();process.wait()
     raise
  process.stdout=(step/'events.jsonl').read_bytes();process.stderr=(step/'stderr.txt').read_bytes()
  # Event and error streams were persisted live during inference.
  events=[json.loads(line) for line in process.stdout.decode('utf8',errors='strict').splitlines()if line.strip()]
  messages=[x['item']['text']for x in events if x.get('type')=='item.completed'and x.get('item',{}).get('type')=='agent_message']
  tools=[x for x in events if x.get('item',{}).get('type')in ('command_execution','mcp_tool_call','web_search','file_change')]
  thread=[x['thread_id']for x in events if x.get('type')=='thread.started']
  assert process.returncode==0 and len(messages)==1 and len(thread)==1 and not tools and thread[0]not in threads,(process.returncode,messages,tools)
  threads.add(thread[0]);raw=messages[0];assert (step/'last_message.txt').read_text(encoding='utf8').strip()==raw.strip()
  result=dict(request_index=n,request_sha256=pending['request_sha256'],raw_text=raw,thread_id=thread[0],elapsed=time.monotonic()-start,model='gpt-6-astra',reasoning_effort='low',fresh_context=True,tools_used=False,output_repaired=False)
  save(step/'result.json',result)
  ack=post('reply',dict(request_index=n,request_sha256=pending['request_sha256'],raw_text=raw));save(step/'ack.json',ack);last=n
  with (OUT/'actions.jsonl').open('a',encoding='utf8')as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
  print(json.dumps(result,ensure_ascii=False),flush=True)
except BaseException as e:
 error=dict(error=repr(e),last_submitted=last,traceback=traceback.format_exc(),created_unix=time.time());save(OUT/'controller_error.json',error);print(json.dumps(error),flush=True)
 try:print(json.dumps(post('abort',error)),flush=True)
 except BaseException as fail:print('Abort notification failed: '+repr(fail),flush=True)
 sys.exit(1)
