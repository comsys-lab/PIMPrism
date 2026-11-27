import re, glob
def strip_comments(t):
    t = re.sub(r'/\*.*?\*/','',t,flags=re.S)
    return re.sub(r'//[^\n]*','',t)
def split_top(s):                      # split on top-level commas only
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '{([': depth += 1
        elif ch in '})]': depth -= 1
        if ch == ',' and depth == 0: out.append(cur); cur=''
        else: cur += ch
    if cur.strip(): out.append(cur)
    return out
def parse(path):
    txt = strip_comments(open(path,encoding='utf-8',errors='replace').read())
    m = re.search(r'ImplDef\s+m_timings\s*=\s*\{(.*?)\};', txt, re.S)
    if not m: return None
    names = re.findall(r'"([^"]+)"', m.group(1))
    pf = re.search(r'm_internal_prefetch_size\s*=\s*(\d+)', txt)
    m2 = re.search(r'timing_presets\s*=\s*\{(.*?)\n\s*\};', txt, re.S)
    if not m2 or not pf: return None
    presets={}
    for pm in re.finditer(r'\{\s*"([A-Za-z0-9_.]+)"\s*,\s*\{(.*?)\}\s*\}', m2.group(1), re.S):
        toks = split_top(pm.group(2))
        try: vals=[eval(t.strip()) for t in toks]
        except Exception: continue
        presets[pm.group(1)]=vals
    return names, int(pf.group(1)), presets

print(f"{'file':16}{'preset':24}{'BL(pf)':>7}{'rate':>6}{'tCK':>6}{'b/CK':>7}{'BL/b':>7}{'nBL':>5}  verdict")
print("-"*84)
stat={}
for f in sorted(glob.glob('src/dram/impl/*.cpp')):
    if 'VRR' in f: continue
    r=parse(f)
    if not r: continue
    names,pf,presets=r
    nbl=next((n for n in names if n.startswith('nBL')),None)
    if not nbl or 'tCK_ps' not in names or 'rate' not in names: continue
    i_n,i_t,i_r=names.index(nbl),names.index('tCK_ps'),names.index('rate')
    fam=f.split('/')[-1]
    for pn,v in presets.items():
        if len(v)!=len(names): continue
        rate,tck,val=v[i_r],v[i_t],v[i_n]
        b=rate*tck/1e6
        calc=pf/b if b else 0
        ok = round(calc)==val and abs(calc-round(calc))<0.05
        stat.setdefault(fam,[0,0]); stat[fam][0]+=1; stat[fam][1]+=ok
        print(f"{fam:16}{pn:24}{pf:>7}{rate:>6}{tck:>6}{b:>7.3g}{calc:>7.3g}{val:>5}  {'OK' if ok else 'X'}")
print("-"*84)
for fam,(n,k) in sorted(stat.items()): print(f"  {fam:16} {k}/{n} match")
