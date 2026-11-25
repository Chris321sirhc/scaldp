#!/usr/bin/env python3
"""Completion-gate runtime probes. Reuses native constructors and checkpoint codecs.

Bounded runtime overrides shrink rollout, terrain and hidden widths, never inputs.
The reference run uses the same file with imports translated to frozen owners.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(os.environ['SCALDP_SMOKE_ROOT']) if 'SCALDP_SMOKE_ROOT' in os.environ else Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

def small_grid(cfg):
 g=getattr(getattr(cfg.scene,'terrain',None),'terrain_generator',None)
 if g:g.num_rows,g.num_cols=2,4

def hashes(value,path=''):
 import torch,numpy as np
 rows=[]
 if isinstance(value,torch.Tensor):
  v=value.detach().cpu().contiguous(); rows.append([path,str(v.dtype),list(v.shape),hashlib.sha256(v.numpy().tobytes()).hexdigest()])
 elif isinstance(value,np.ndarray):rows.append([path,str(value.dtype),list(value.shape),hashlib.sha256(value.tobytes()).hexdigest()])
 elif isinstance(value,dict):
  rows.append([path,'ordered_keys',list(map(str,value))])
  for k,v in value.items():rows+=hashes(v,path+'/'+str(k))
 elif isinstance(value,(tuple,list)):
  for k,v in enumerate(value):rows+=hashes(v,path+'/'+str(k))
 elif value is None or isinstance(value,(str,int,float,bool)):rows.append([path,value])
 else: rows.append([path,'type',type(value).__name__])
 return rows

def learner(args,case):
 import torch
 from scaldp.trainers.base import create_base_trainer,create_base_trainer_from_checkpoint
 from scaldp.checkpoints.io import load_checkpoint,save_checkpoint
 from scaldp.config import load_config
 from scaldp.envs.mjlab import build_mjlab_env
 from scaldp.supervision.guided_kd import resolve_guided_config,TeacherGate
 config=load_config(ROOT/case['config']);config['seed']=args.seed
 config['training'].update(rollout_steps=4,epochs=1,minibatches=1)
 config['network'].update(actor_width=8,critic_width=8,critic_atoms=5,auxiliary_feature_dim=4)
 if 'guided_distillation' in config:resolve_guided_config(config,ROOT/case['teacher'] if case.get('teacher') else None,repo_root=ROOT)
 import random,numpy as np
 random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 if config.get('guided_distillation',{}).get('teacher',{}).get('families'):
  from scaldp.envs.builders import build_routed_mixed_env
  config['terrain'].update(num_rows=2,num_cols=4)
  env=build_routed_mixed_env(config,args.num_envs,args.device,args.seed,terrain_levels_curriculum=False)
 else:
  env=build_mjlab_env(case['task'],args.num_envs,args.device,args.seed,play=True,configure_env_cfg=small_grid,trudi_config=config)
 try:
  trainer=create_base_trainer(config,args.num_envs,args.device)
  gate=None;queries=0
  if getattr(trainer,'guided_settings',None):
   gate=TeacherGate(trainer.guided_settings,task_id=config['task_id'],terrain_family=config['terrain_family'],teacher_observation_dim=config['contract'].get('teacher_observation_dim',config['contract']['actor_observation_dim']),device=args.device)
   gate.validate_environment(env)
   if trainer.guided_settings.routing:gate.validate_routing(env.oracle.families)
  encoder_initial=hashes({k:v for k,v in trainer.actor.state_dict().items() if any(x in k for x in ('encoder','camera','conv'))})
  raw,craw=env.reset();shapes=[list(raw.shape),list(craw.shape)]
  trace=[];states=[];losses=[];gradients=[];reloads=[];nonfinite_metrics=[]
  boundary_counts={'terminated':0,'truncated':0}
  for iteration in range(2):
   for step in range(4):
    episode_length=env.episode_length_buf.clone()
    a,c=trainer.normalize_collection(raw,craw)
    with torch.no_grad():action,value=trainer.action_and_value(a,c)
    assert torch.isfinite(action).all()
    columns={};labels=torch.zeros(args.num_envs,dtype=torch.long,device=args.device)
    if gate and trainer.guided_settings.active:
     teacher_raw=env.teacher_observations() if case.get('teacher') else raw
     valid=torch.ones(args.num_envs,dtype=torch.bool,device=args.device)
     if trainer.guided_settings.routing:
      routing=env.terrain_labels();labels=routing.labels;valid=routing.valid
     targets=gate.query(teacher_raw,labels if trainer.guided_settings.routing else None);queries+=1
     columns={'guided_kd_columns':{'teacher_actions':targets,'teacher_valid':valid}}
     if trainer.guided_settings.routing:columns['guided_kd_columns']['teacher_labels']=labels
    nr,nc,reward,term,trunc,_=env.step(action)
    # Directed learner replay: exercise both bootstrap branches using real
    # simulator observations/actions. These flags do not claim a natural fall
    # or a simulator reset; the ordinary simulator rollout continues below.
    if iteration==0 and step==1:
     term=term.clone();trunc=trunc.clone();term[0]=True;trunc[1]=True
    boundary_counts['terminated']+=int(term.sum())
    boundary_counts['truncated']+=int(trunc.sum())
    na,nv=trainer.normalize_collection(nr,nc)
    with torch.no_grad():_,boot=trainer.action_and_value(na,nv)
    trainer.add_transition(a,c,na,nv,action,reward,term,trunc,value,boot,episode_length,**columns)
    trace.append(hashes({'action':action,'reward':reward,'terminated':term,'truncated':trunc,'actor':raw,'critic':craw}))
    raw,craw=nr,nc
   metrics=trainer.update();losses.append(metrics)
   gradients.append(hashes({k:p.grad for k,p in trainer.actor.named_parameters()}))
   for key in ('actor_loss','critic_loss','auxiliary_loss'):assert torch.isfinite(torch.tensor(metrics[key])),(key,metrics[key])
   nonfinite=[k for k,v in metrics.items() if not torch.isfinite(torch.tensor(v))]
   allowed={f'unmasked_{term}_{mask}' for term in ('reward','alpha_logp','beta_kl') for mask in ('violated','compliant')}|{'guided_kd/grad/kl_cosine_total','guided_kd/grad/cosine_q_kl','guided_kd/grad/cosine_entropy_kl','guided_kd/grad/cosine_kl_duals','guided_kd/grad/cosine_kl_kd'}
   assert set(nonfinite)<=allowed,nonfinite
   nonfinite_metrics.append(nonfinite)
   path=args.output_root/f'checkpoint-{iteration+1}.pt';payload=trainer.checkpoint_payload();save_checkpoint(path,payload)
   states.append(hashes(payload))
   restored,_=create_base_trainer_from_checkpoint(load_checkpoint(path,args.device),args.num_envs,args.device,load_training_state=True,restore_rng=True)
   # Check policy inference without consuming the collection stream.
   rng=torch.get_rng_state();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
   with torch.no_grad():
    expected=trainer.actor.sample(trainer.actor_normalizer(raw),sampler='ode',generator=torch.Generator(device=args.device).manual_seed(17))
    actual=restored.actor.sample(restored.actor_normalizer(raw),sampler='ode',generator=torch.Generator(device=args.device).manual_seed(17))
   assert torch.equal(expected,actual)
   torch.set_rng_state(rng)
   if cuda is not None:torch.cuda.set_rng_state_all(cuda)
   reloads.append({'iteration':restored.iteration,'transitions':restored.global_transitions,'actions_exact':True})
   trainer=restored
  if config.get('algorithm_profile')=='gaussian_reverse_base':
   from scaldp.training_eval.policy_adapters import load_policy
   policy=load_policy('gaussian-gate',{'loader':'trudi_gaussian','checkpoint':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'action_bounds':config['diffusion']['action_bounds']},device=args.device)
   with torch.inference_mode():loaded_action=policy.act(raw)
   assert torch.isfinite(loaded_action).all()
   assert policy.metadata['profile']=='gaussian_reverse_base'
  if 'Depth' in case['task']:
   from scripts.viewers.depth import load_policy as load_viewer_policy
   viewer_policy,viewer_loader,_=load_viewer_policy(path,case['task'],'ode',args.device)
   with torch.inference_mode():viewer_action=viewer_policy({'actor':raw[:,:47],'camera':raw[:,47:].reshape(-1,1,58,87)})
   assert torch.isfinite(viewer_action).all()
   assert viewer_loader=='go2_depth_trudi'
  if gate and not trainer.guided_settings.active:assert queries==0
  assert all(boundary_counts.values()),boundary_counts
  receipt={'case':args.case,'status':'PASS','device':args.device,'seed':args.seed,'num_envs':args.num_envs,'rollout_steps':4,'updates':2,'shapes':shapes,'teacher_collection_queries':queries,'teacher_hashes':hashes(config.get('guided_distillation',{}).get('teacher')),'encoder_initial':encoder_initial,'encoder_final':hashes({k:v for k,v in trainer.actor.state_dict().items() if any(x in k for x in ('encoder','camera','conv'))}),'reloads':reloads,'trace':trace,'states':states,'losses':losses,'gradients':gradients,'nonfinite_metrics':nonfinite_metrics}
  receipt['boundary_replay']={'injection':'update 0 step 1: terminated[0], truncated[1]; learner flags only','counts':boundary_counts}
  if args.device.startswith('cuda') and 'Depth' in case['task']:receipt['render']=render_clip(env.env,args.output_root,action)
  (args.output_root/'evidence.json').write_text(json.dumps(receipt,indent=2,allow_nan=True)+'\n')
  return {k:v for k,v in receipt.items() if k not in ('trace','states','losses','gradients')}
 finally:env.close()

def ppo(args,case):
 import torch,mjlab.tasks,src.tasks
 from dataclasses import asdict
 from mjlab.envs import ManagerBasedRlEnv
 from mjlab.rl import RslRlVecEnvWrapper
 from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
 from mjlab.rl import MjlabOnPolicyRunner
 import random,numpy as np
 random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
 cfg=load_env_cfg(case['task']);cfg.scene.num_envs=args.num_envs;cfg.seed=args.seed;small_grid(cfg)
 agent=asdict(load_rl_cfg(case['task']));agent.update(num_steps_per_env=4,save_interval=100,logger='tensorboard',seed=args.seed)
 agent['algorithm'].update(num_learning_epochs=1,num_mini_batches=1)
 baseline=json.loads(json.dumps({'agent':agent,'env':asdict(cfg)},default=str))
 env=RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg,device=args.device))
 try:
  runner_type=load_runner_cls(case['task']) or MjlabOnPolicyRunner
  import copy
  native_agent=copy.deepcopy(agent)
  runner=runner_type(env,copy.deepcopy(native_agent),str(args.output_root),args.device)
  runner.learn(num_learning_iterations=2,init_at_random_ep_len=False)
  path=args.output_root/'model_2.pt'
  infos=None
  if 'Depth' in case['task']:
   from scaldp.training_eval.depth_adapters import native_depth_checkpoint_stamp
   infos={'depth_schema':native_depth_checkpoint_stamp(case['task'])}
  runner.save(str(path),infos=infos)
  restored=runner_type(env,copy.deepcopy(native_agent),None,args.device)
  restored.load(str(path))
  obs=env.get_observations();policy=runner.get_inference_policy(device=args.device)
  with torch.inference_mode():
   actions=policy(obs);actual=restored.get_inference_policy(device=args.device)(obs)
  assert torch.equal(actions,actual),'PPO fresh-reload actions differ'
  assert torch.isfinite(actions).all()
  assert all(torch.isfinite(p).all() for p in runner.alg.get_policy().parameters())
  from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  runner.logger.writer.flush()
  events=EventAccumulator(str(args.output_root));events.Reload()
  loss_rows={k:[e.value for e in events.Scalars(k)] for k in events.Tags()['scalars'] if 'loss' in k.lower()}
  assert loss_rows,'no native PPO loss evidence'
  assert all(torch.isfinite(torch.tensor(v)).all() for v in loss_rows.values()),loss_rows
  result={'case':args.case,'status':'PASS','device':args.device,'updates':2,'num_envs':args.num_envs,'obs_groups':{k:list(v.shape) for k,v in obs.items()},'actions':hashes(actions),'checkpoint':str(path),'losses':loss_rows,'fresh_reload_actions_exact':True}
  result['native_eval']=eval_new_ppo(args,case,path,baseline,runner)
  if args.device.startswith('cuda') and 'Depth' in case['task']:result['render']=render_clip(env.unwrapped,args.output_root,actions)
  (args.output_root/'evidence.json').write_text(json.dumps(result,indent=2)+'\n');return result
 finally:env.close()

def eval_new_ppo(args,case,path,baseline,runner):
 import torch
 from dataclasses import replace
 from scaldp.eval.interfaces import PolicyRef,FileRef,RuntimePins,RuntimeOptions,EvalCell
 from scaldp.eval.spec import load_suite
 from scaldp.eval.adapters import describe_policy,load_actor
 from scaldp.eval.resolve import resolve_cell
 from scaldp.eval.runner import run_cell
 from scaldp.eval.metrics import MetricSink
 from scaldp.eval.identity import build_trial_identity
 checkpoint_sha=hashlib.sha256(path.read_bytes()).hexdigest()
 payload=torch.load(path,map_location='cpu',weights_only=False)
 transitions=(payload['iter']+1)*args.num_envs*4
 assert transitions==2*args.num_envs*4,(payload['iter'],transitions)
 depth='Depth' in case['task'];profile='depth' if depth else 'scan'
 record={'schema':'rs-gate-ppo-producer/v1','run_name':args.case,'baseline_config':baseline,'producer_provenance':'bounded native PPO in completion-gate image; two actual updates'}
 if not depth:
  record.update(contract={'actor_observation_dim':234,'action_dim':12,'control_frequency_hz':50},normalizer_eps=float(runner.alg.get_policy().obs_normalizer.eps),trainer={'num_envs':args.num_envs,'rollout_steps_per_env_per_iteration':4},specialists={'smoke':{'checkpoint':{'sha256':checkpoint_sha},'task_id_as_trained':case['task'],'seed':args.seed,'transitions':transitions}})
 source=args.output_root/'producer.json';source.write_text(json.dumps(record,indent=2)+'\n')
 ref=PolicyRef(args.case,'go2_depth_ppo' if depth else 'ppo_rsl_rl',profile,FileRef(path,checkpoint_sha),'deterministic_mean',{'training_task_id':case['task'],'training_seed':args.seed,'transitions':transitions,'source':FileRef(source,hashlib.sha256(source.read_bytes()).hexdigest())})
 suite=load_suite(ROOT/'eval/configs/suites/go2-native-stairs-v1.yaml');c=replace(suite.conditions['stairs'],episodes=args.num_envs,batch_envs=args.num_envs,horizon_steps=4,rows=(0,),row_weights=(1.0,))
 cell=EvalCell(args.case,'rs-gate-ppo',suite.id,ref,c,0,args.num_envs,1.0)
 pins=RuntimePins(os.environ.get('SCALDP_WORKING_COMMIT','96f49a236f1107ee7adba72b7fc627957a314115'),'63905a61e8ea2346f4b39a590ac5b7bd3288f4a5','sha256:a580149c25606988f17dcc82f1ebff412272348d01a9f4c06444f80940b17ecf')
 trial=resolve_cell(cell,describe_policy(ref),pins,runtime_options=RuntimeOptions(args.device))
 outcome=run_cell(trial,load_actor(ref,trial,args.device),MetricSink(c.metrics))
 assert outcome.state=='complete',outcome.error
 return {'checkpoint_sha256':checkpoint_sha,'transitions':transitions,'episodes':len(outcome.records),'identity':build_trial_identity(trial),'status':'PASS','device':args.device}

def render_clip(base,output,action):
 from mjlab.viewer import OffscreenRenderer
 import imageio.v2 as imageio
 renderer=OffscreenRenderer(model=base.sim.mj_model,cfg=base.cfg.viewer,scene=base.scene)
 try:
  renderer.initialize();frames=[]
  for _ in range(4):
   base.step(action);renderer.update(base.sim.data);frame=renderer.render()
   assert frame.ndim==3 and frame.shape[2]==3 and frame.size>0
   frames.append(frame.copy())
  imageio.mimsave(output/'clip.mp4',frames,fps=50)
  return {'frame_shape':list(frame.shape),'clip_frames':4,'clip_kind':'four real steps holding the last finite policy action'}
 finally:renderer.close()

def viewer(args,case):
 import torch,mjlab.tasks,src.tasks
 from scripts.viewers.shared import play_env_cfg,make_play_env,unwrap_actor_obs
 cfg=play_env_cfg(case['task']);small_grid(cfg)
 env=make_play_env(case['task'],args.device,cfg)
 try:
  server=None
  if case.get('loader')=='ctrudi':
   import viser
   from scripts.viewers.trudi import LiveSampler
   from scripts.viewers.shared import deployment_generator
   from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint
   trainer,payload=load_ctrudi_checkpoint(ROOT/case['checkpoint'],args.device)
   server=viser.ViserServer(host='127.0.0.1',port=0)
   sampler=LiveSampler(server.gui,deployment_generator(trainer.config,args.device))
   policy=lambda obs:sampler.sample(trainer.actor,trainer.actor_normalizer(unwrap_actor_obs(obs)))
   loader='ctrudi'
  elif 'Depth' in case['task']:
   from scripts.viewers.depth import load_policy
   policy,loader,digest=load_policy(ROOT/case['checkpoint'],case['task'],'ode',args.device)
  else:
   from scaldp.supervision.ppo import load_ppo_teacher
   from scaldp.tasks import teacher_contract_for_task
   teacher=load_ppo_teacher(ROOT/case['checkpoint'],device=args.device,expected_contract=teacher_contract_for_task(case['task']))
   policy=lambda obs:teacher(unwrap_actor_obs(obs));loader='ppo'
  obs=env.reset()[0]
  for _ in range(4):
   with torch.inference_mode():action=policy(obs)
   assert torch.isfinite(action).all()
   obs=env.step(action)[0]
  # The actual viewer constructor uses render_mode=None. Render its live model
  # through mjlab's offscreen renderer rather than replacing env construction.
  from mjlab.viewer import OffscreenRenderer
  base=env.unwrapped
  renderer=OffscreenRenderer(model=base.sim.mj_model,cfg=base.cfg.viewer,scene=base.scene)
  renderer.initialize();renderer.update(base.sim.data);frame=renderer.render();renderer.close()
  import numpy as np
  np.save(args.output_root/'frame.npy',frame)
  import imageio.v2 as imageio
  imageio.imwrite(args.output_root/'frame.png',frame)
  assert frame.max()>frame.min(),'blank viewer frame'
  if server is not None:server.stop()
  result={'case':args.case,'status':'PASS','loader':loader,'frame_shape':list(frame.shape),'interactive_controls':'OPEN: requires local interactive check'}
  (args.output_root/'evidence.json').write_text(json.dumps(result,indent=2)+'\n');return result
 finally:env.close()

def evaluation(args,case):
 from dataclasses import replace,asdict
 from scaldp.eval.spec import load_spec,load_suite,expand_cells
 from scaldp.eval.adapters import describe_policy,load_actor
 from scaldp.eval.resolve import resolve_cell
 from scaldp.eval.interfaces import RuntimeOptions
 from scaldp.eval.runner import run_cell
 from scaldp.eval.metrics import MetricSink
 from scaldp.eval.identity import build_trial_identity
 spec=load_spec(Path(os.environ.get('SCALDP_SMOKE_SPEC',ROOT/'configs/architecture/rs_gate27/native-pair.yaml')))
 suite=load_suite(ROOT/'eval/configs/suites/go2-terrain-transfer-v1.yaml')
 # Reuse ratified native/mixed conditions with a bounded episode horizon and grid.
 condition=suite.conditions['mixed' if case['mixed'] else 'stairs']
 terrain=dict(condition.terrain,num_rows=2,num_cols=4) if case['mixed'] else None
 condition=replace(condition,episodes=max(4,args.num_envs) if case['mixed'] else args.num_envs,batch_envs=args.num_envs,horizon_steps=4,rows=(0,),row_weights=(1.0,),terrain=terrain)
 source=load_suite(spec.suite.path)
 seed_cell=next(c for c in expand_cells(spec,source) if c.policy.id==case['policy'] and c.row==0)
 cell=replace(seed_cell,condition=condition,episodes=condition.episodes)
 description=describe_policy(cell.policy)
 trial=resolve_cell(cell,description,spec.runtime,runtime_options=RuntimeOptions(args.device))
 outcome=run_cell(trial,load_actor(cell.policy,trial,args.device),MetricSink(condition.metrics))
 assert outcome.state=='complete',outcome.error
 assert len(outcome.records)==cell.episodes
 identity=build_trial_identity(trial)
 # A depth policy may never be admitted as the scan input profile.
 incompatible=replace(cell,policy=replace(cell.policy,observation_profile='scan' if case['policy']=='depth' else 'depth'))
 refused=False
 try:resolve_cell(incompatible,description,spec.runtime,runtime_options=RuntimeOptions(args.device))
 except ValueError:refused=True
 assert refused,'incompatible observation profile admitted'
 result={'case':args.case,'status':'PASS','episodes':len(outcome.records),'horizon_steps':4,'num_envs':args.num_envs,'identity':identity,'outcome':asdict(outcome),'incompatible_profile_refused':True,'runtime_verification':'direct bounded API probe; no deployment receipt claim'}
 (args.output_root/'evidence.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
 return {k:v for k,v in result.items() if k not in ('identity','outcome')}

def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--case',required=True);parser.add_argument('--device',default='cpu');parser.add_argument('--seed',type=int,default=1);parser.add_argument('--num-envs',type=int,default=2)
 parser.add_argument('--output-root',type=Path,required=True);parser.add_argument('--reference-manifest',type=Path)
 args=parser.parse_args(argv);args.output_root.mkdir(parents=True,exist_ok=True)
 (args.output_root/'evidence.json').unlink(missing_ok=True)
 cases=json.loads(Path(os.environ.get('SCALDP_SMOKE_CASES',ROOT/'configs/architecture/gate_smokes.json')).read_text());case=cases[args.case]
 if case['kind']=='learner':result=learner(args,case)
 elif case['kind']=='ppo':result=ppo(args,case)
 elif case['kind']=='eval':result=evaluation(args,case)
 else:result=viewer(args,case)
 print(json.dumps(result),flush=True)
 if args.reference_manifest:
  old=json.loads(args.reference_manifest.read_text());new=json.loads((args.output_root/'evidence.json').read_text())
  for key in ('trace','states','losses','gradients'):
   # NaN diagnostics compare as their canonical JSON encoding, never allclose.
   assert json.dumps(old[key],sort_keys=False,allow_nan=True)==json.dumps(new[key],sort_keys=False,allow_nan=True),key+' differential mismatch'
  print('EXACT CPU DIFFERENTIAL PASS',flush=True)
if __name__=='__main__':main()
