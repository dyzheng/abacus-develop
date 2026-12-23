"""Cross-check CSV records against supplied raw outputs. Standard Python 3."""
import csv, hashlib, math, re, json
from pathlib import Path
root = Path(__file__).resolve().parent

def table(path):
    lines=path.read_text().splitlines()
    return [dict(zip(lines[0].split(), map(float, r.split()))) for r in lines[1:] if r.strip()]

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

inputs=list(csv.DictReader((root/'fecases/manifest.tsv').open(), delimiter='\t'))
for r in inputs:
    data=(root/'fecases'/r['local_path']).read_bytes()
    blob=b'blob '+str(len(data)).encode()+b'\x00'+data
    check(hashlib.sha256(data).hexdigest()==r['sha256'] and hashlib.sha1(blob).hexdigest()==r['git_blob_id'],r['local_path'])
rows=list(csv.DictReader((root/'summary.csv').open()))
npass=0
for v in rows:
    name=v['group']+'_'+v['case'][:2]
    d=root/'runs'/name
    env=json.loads((d/'env.json').read_text())
    log=(d/'OUT.autotest/running_scf.log').read_text()
    check((d/'exit').read_text().split()[0]=='0' and v['job_status']=='finished',name)
    check(('#SCF IS CONVERGED#' in log)==bool(int(v['ABACUS_flag'])),name)
    check(float(re.findall(r'!FINAL_ETOT_IS\s+([-.0-9]+)',log)[-1])==float(v['etot_eV']),name)
    if not env.get('ABA_ENSEMBLE'):
        seq=re.findall(r'\[dassp-outer\] iter=(\d+) drho=(\S+) qres=(\S+)',log)
        check(tuple(map(float,seq[-1]))==tuple(float(v[k]) for k in ['last_evaluated_scf','drho','qres']), name)
        check(float(seq[99][1])==float(v['at_100_drho']),name)
        continue
    check('[dassp-dense]' not in log and 'falling back to BFGS' not in log, name)
    t=table(d/'ensemble.tsv')
    r=t[-1]
    check(r['step']==len(t)==int(v['n_split']) and r['scf']==r['step']+1,name)
    for col,key in [('drho','drho'),('qres','q_mi'),('kkt_or_frozen_res','kkt'),('split','split')]:
        check(float(v[col])==r[key], name+' '+col)
    first=next((int(u['scf']) for u in t if u['drho']<1e-6 and max(u['q_mi'],u['q_dmk'])<1e-4), '')
    check(str(first)==v['first_AB_pair_scf'],name)
    if env.get('ENS_RELEASE'):
        check([x['use_axis'] for x in t[-5:]]==[1,0,0,0,0],name)
        check(max(t[-5]['kkt'],t[-5]['split'])<1.e-8,name)
    passed=False
    if (d/'verify.tsv').exists():
        ver=list(map(float,(d/'verify.tsv').read_text().splitlines()[-1].split()))
        if ver[0]+int('use_axis' not in r)==r['step']:
            check(ver[3]==float(v['D_ref_error']) and ver[4]==float(v['ref_M_error']),name)
            passed=('ENS_FROZEN' not in env and v['ABACUS_flag']=='1'
              and max(r['drho'],r['kkt'],r['split'])<1e-6
              and max(r['q_mi'],r['q_dmk'],ver[3],ver[4])<1e-4
              and max(r['ne_error'],r['axis_removed'])<1e-9
              and max(r['ndiff'],r['droundtrip'])<1e-8)
    check(passed==bool(int(v['target_verified'])),name)
    if (d/'final_occupation.tsv').exists() and v['ref_M_error']:
        f=table(d/'final_occupation.tsv')
        check(len(f)==432,name)
        for key in ('f_first_KS','f_spectral','f_verified'):
            check(abs(math.fsum(x[key]*x['weight'] for x in f)-32)<1.e-8,name)
        df=max(abs(x['f_spectral']-x['f_first_KS']) for x in f)
        check(abs(df-float(v['first_KS_max_delta_f']))<1e-12,name)
        if env.get('ENS_RELEASE'):
            check(sum(1e-6<x['f_spectral']<1-1e-6 for x in f)==12,name)
            check(max(abs(x['f_spectral']-x['f_verified']) for x in f)<3e-7,name)
    if passed:
        npass+=1
        print('%-12s steps=%3d   drho=%.3g   KKT=%.3g   refill moment error=%.3g'%(name,len(t),r['drho'],r['kkt'],ver[4]))
check(npass>=8 and len(inputs)==14, 'unexpected data set')
print('Verified %d input hashes, %d jobs and %d accepted ensemble runs.'%(len(inputs),len(rows),npass))
