"""Validate pre-rendered prompt IDs against the vocabulary in the exact GGUF under test."""
from pathlib import Path
import struct, json, hashlib, sys
def vocabulary(f):
    def read(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
    def string():return f.read(read('Q')).decode()
    def val(t):
        if t==8:return string()
        if t==9:
            q=read('I');return [val(q) for _ in range(read('Q'))]
        return read({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
    assert f.read(4)==b'GGUF' and read('I')==3
    n=read('Q');m=read('Q')
    for _ in range(m):
        key=string();v=val(read('I'))
        if key=='tokenizer.ggml.tokens':return v
    raise ValueError('no vocabulary')
def decoder(filename):
    with open(filename,'rb') as f:v=vocabulary(f)
    assert len(v)==202048
    valid=list(range(33,127))+list(range(161,173))+list(range(174,256))
    inv={chr(x):x for x in valid}
    inv.update({chr(256+i):q for i,q in enumerate(b for b in range(256) if b not in valid)})
    def decode(ids):
        return bytes(inv[c] for i in ids for c in v[i]).decode('utf8',errors='replace')
    return decode
def test(src,write=False):
    decode=decoder(src);allrows=[]
    for m,n in [('jobs.json','questions.json'),('cal.json','calibration-questions.json')]:
        a=json.loads(Path(m).read_bytes());z=json.loads(Path(n).read_bytes())
        for k,j in a.items():
            text=z[k][0] if isinstance(z[k],list) else z[k]
            s=decode(j['prompt_ids'])
            assert text in s,(k,text,s)
            r=dict(id=k,calibration=m=='cal.json',tokens=len(j['prompt_ids']),text=text,
                   rendered=s,sha256_rendered=hashlib.sha256(s.encode()).hexdigest())
            allrows.append(r)
    assert len({r['rendered'] for r in allrows})==len(allrows)==36
    if write:Path('prompt_ids_verified.json').write_text(json.dumps(allrows,ensure_ascii=False,indent=1),encoding='utf8')
    print('Verified 28 evaluation prompts and 8 separate calibration prompts against GGUF')
    return allrows
if __name__=='__main__':test(sys.argv[1] if len(sys.argv)>1 else 'muse.gguf',True)
