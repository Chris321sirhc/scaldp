#!/usr/bin/env python3
"""Compare the eight gate-27 cells without bypassing compare_trials admission.

This is a restructure regression audit across intentionally different runtimes.
Every metric and episode must match exactly. Identity changes are printed and
limited to the declared source pins and canonical module relocation strings.
A mismatch requires repeated-reference H100 runs before any tolerance proposal.
"""
import argparse,json,sys
from pathlib import Path

def diffs(a,b,path=''):
 if type(a)!=type(b):return [[path,a,b]]
 if isinstance(a,dict):
  out=[]
  for k in sorted(set(a)|set(b)):
   if k not in a or k not in b:out.append([path+'/'+k,a.get(k),b.get(k)])
   else:out+=diffs(a[k],b[k],path+'/'+k)
  return out
 if isinstance(a,list):
  if len(a)!=len(b):return [[path,a,b]]
  return [d for i,(x,y) in enumerate(zip(a,b)) for d in diffs(x,y,path+'/'+str(i))]
 return [] if a==b else [[path,a,b]]

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 root=Path(__file__).resolve().parents[2]
 sys.path.insert(0,str(root))
 sys.path.insert(0, str(root / "src"))
 from scaldp.eval.cli import saved
 import yaml
 candidate_parent=yaml.safe_load((root/'configs/architecture/rs_gate27/native-pair.yaml').read_text())['runtime']['parent_commit']
 manifest=json.loads((root/'configs/architecture/concerns.json').read_text())
 mappings={k:v['owner'] for k,v in manifest['migrations'].items() if v.get('owner')}
 for k,v in manifest['compatibility'].items():
  owners=v.get('owners',[])
  if len(owners)==1:mappings[k]=owners[0]
 def module_move(old,new):
  if not isinstance(old,str) or not isinstance(new,str):return False
  return any(new==owner+old[len(alias):] for alias,owner in mappings.items() if old.startswith(alias+'.'))
 rows=[]
 for profile in ('scan','depth'):
  for row in (0,3,6,9):
   name=f'ef8-native-pair-96c3f7d--{profile}--stairs--r{row}--terrain0-command0-sensor0-actor0'
   before=args.reference/name;after=args.candidate/name
   entry={'cell':name,'status':'FAIL','differences':[]};rows.append(entry)
   try:
    load=lambda d,n:json.loads((d/n).read_text())
    verification=load(after,'runtime-verification.json')
    entry['runtime_verified']=verification.get('verified') is True
    if not entry['runtime_verified']:
     raise ValueError('candidate runtime-verification.json must have verified=true')
    _,_,a=saved(before);_,_,b=saved(after)
    iddiff=diffs(a,b);entry['identity_differences']=iddiff
    invalid=[]
    for path,x,y in iddiff:
     if path=='/identity_sha256':continue
     if path=='/runtime/parent_commit' and x=='96c3f7db2caf2015cb310928f96dd1e4ca57f095' and y==candidate_parent:continue
     if path=='/runtime/env_commit' and x=='4513b535650b8fc9ab1f33806708bcc80afaea37' and y=='63905a61e8ea2346f4b39a590ac5b7bd3288f4a5':continue
     if module_move(x,y):continue
     invalid.append([path,x,y])
    sa,sb=load(before,'summary.json'),load(after,'summary.json')
    for key in ('metrics','actual_count','episodes_actual','episodes_requested','analysis','failure_reason'):
     entry['differences']+=diffs(sa.get(key),sb.get(key),'/summary/'+key)
    ea=[json.loads(x) for x in (before/'episodes.jsonl').read_text().splitlines()];eb=[json.loads(x) for x in (after/'episodes.jsonl').read_text().splitlines()]
    entry['differences']+=diffs(ea,eb,'/episodes')
    entry['unapproved_identity_changes']=invalid
    entry['input_hash_changes']=diffs(sa['input_hashes'],sb['input_hashes'])
    st=load(after,'status.json');entry['complete']=st['state']=='complete' and st['actual_count']==200
    entry['status']='PASS' if not invalid and not entry['differences'] and entry['complete'] else 'FAIL'
   except (OSError,KeyError,ValueError) as exc:entry['error']=str(exc)
 result={'schema':'rs-gate27-comparison/v1','tolerance':None,'cells':rows,'status':'PASS' if len(rows)==8 and all(x['status']=='PASS' for x in rows) else 'FAIL'}
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n');print(result['status']);raise SystemExit(result['status']!='PASS')
if __name__=='__main__':main()
