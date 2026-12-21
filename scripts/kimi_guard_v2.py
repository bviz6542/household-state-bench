"""Literal parser. Uses only static menu and the model's own public history."""
import re,json
HEADER=re.compile(r'(?im)^complete static action (?:catalog|grammar|list)[: ]*\r?$')
LINE=re.compile(r'[A-Z][A-Z_0-9]*(?: [a-zA-Z0-9_.-]+){0,3}')
REMINDER=("\nYou are controlling Spot right now. Read the images and latest feedback. "
          "Choose ONE useful command from the menu. Reply with that single line only. "
          "Stop after one command. Do not copy the list or explain. Reconsider rejected commands.")
FORMAT=("\nInvalid format. Nothing was executed. Try again with ONE exact command from the menu. "
        "No JSON, explanation or list. Answer with one line only.")
REPEAT=("\nThe same command just failed in the previous feedback. Check the current images and "
        "choose one command again. Reply with a single exact command line only.")
def inspect_public(text):
    catalogs=[]
    for h in HEADER.finditer(text):
        block=[]
        for line in text[h.end():].strip().splitlines():
            if not LINE.fullmatch(line.strip()):break
            block.append(line.strip())
            if line.strip()=='WAIT':break
        if len(block)>1 and block[-1]=='WAIT':catalogs.append(frozenset(block))
    if len(set(catalogs))!=1:raise ValueError('No unambiguous public catalog')
    history=[]
    for line in text.splitlines():
        if not line.lstrip().startswith('['):continue
        try:rows=json.loads(line)
        except ValueError:continue
        if isinstance(rows,list) and rows and all(isinstance(x,dict) and 'action' in x for x in rows):
            history=rows
    return catalogs[0],history
def ask(text,generate):
    menu,hist=inspect_public(text)
    trace=[]
    suffix=REMINDER
    for k in range(2):
        raw=generate(text+suffix,k)
        command=raw.strip()
        reason=None
        if command not in menu:reason='INVALID_OUTPUT'
        elif (not k and command!='WAIT' and hist and hist[-1].get('success') is False
              and hist[-1]['action']==command and 'REJECT' in hist[-1].get('outcome','')):
            reason='REPEAT_AFTER_REJECTION'
        trace.append(dict(attempt=k+1,raw_text=raw,reason=reason,prompt_suffix=suffix))
        if not reason:break
        suffix=FORMAT if reason=='INVALID_OUTPUT' else REPEAT
    # If malformed twice, the unedited final answer follows the native invalid-output path.
    return trace
