"""Adapters for additional supplied Fisher baselines; original algorithms untouched."""
from __future__ import annotations
import ast
from dataclasses import asdict
import hashlib
import importlib.util
import json
import linecache
from pathlib import Path
import sys
import time
import types
import numpy as np
import torch


def notebook_module(path, name):
    notebook=json.loads(path.read_text())
    source='\n\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type']=='code')
    source='\n'.join(line for line in source.splitlines() if not line.lstrip().startswith(('!','%')))
    tree=ast.parse(source)
    keep=[]
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef,ast.Try)):
            keep.append(node)
        elif isinstance(node,ast.Assign):
            names={target.id for target in node.targets if isinstance(target,ast.Name)}
            if names & {'Tensor','DEVICE','CONFIG','BPN','FEATURES','GROUP_SPECS'}:keep.append(node)
    tree.body=keep
    filename=str(path)+'_definitions'
    linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
    module=types.ModuleType(name)
    module.__file__=filename
    sys.modules[name]=module
    exec(compile(tree,filename,'exec'),module.__dict__)
    return module


def run_multiadam(args,data_path,root,source,quiet_progress):
    from fisher_runner import target_reaction
    mod=notebook_module(source/'fisher_multiadam_final.ipynb','fisher_original_multiadam')
    seed=1234 if args.seed is None else args.seed
    out=args.output/args.candidate/f'seed_{seed}'/'multiadam'
    cfg=mod.Config(seed=seed,data_path=str(data_path),device=args.device,
        optimizer_u='multiadam',lr_u=3e-4,lr_r=1e-3,group_mode='3group',
        output_dir=str(out),epochs=args.epochs)
    out.mkdir(parents=True,exist_ok=True)
    (out/'manifest.json').write_text(json.dumps({'problem':'fisher','method':'multiadam','target':args.candidate,
        'original_notebook':str(source/'fisher_multiadam_final.ipynb'),'config':asdict(cfg),
        'source_sha256':hashlib.sha256((source/'fisher_multiadam_final.ipynb').read_bytes()).hexdigest(),
        'data_sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'source_caveat':'Original standalone MultiAdam uses reaction MLP, data weights20/10/1, seed1234; these differ from core comparison and are preserved unless seed explicitly supplied.',
        'run_type':'timing_probe' if args.stop_after else 'full_original_budget'},indent=2))
    stop=args.stop_after or args.epochs
    mod.trange=lambda start,end,**kw:quiet_progress(range(start,min(end,stop)))
    start=time.perf_counter()
    logs,mu,mr,problem=mod.train(cfg,show_plots=False,resume=False,require_gpu=args.device!='cpu')
    metrics=mod.full_metrics(mu,mr,problem)
    elapsed=time.perf_counter()-start
    aborted=not (np.isfinite(logs['loss_total'][-1]) and np.isfinite(logs['reaction_rel_l2'][-1]))
    actual_steps=logs['epoch'][-1]+1 if aborted else stop
    summary={'problem':'fisher','method':'multiadam','seed':seed,'target':args.candidate,
        'err_u':metrics['state_final_rel_l2'],'err_target':metrics['reaction_rel_l2'],
        'epochs':actual_steps,'wall_seconds':elapsed,'is_complete_original_budget':actual_steps==400000 and not aborted,
        'aborted_nonfinite':aborted,**metrics}
    with torch.no_grad():rpred=mr(problem.eval_xy).cpu().numpy().ravel()
    truth=target_reaction(problem.eval_xy.cpu().double().numpy(),args.candidate)
    summary['err_target_analytic']=float(np.linalg.norm(rpred-truth)/np.linalg.norm(truth))
    torch.save({'model_u':mu.state_dict(),'model_r':mr.state_dict()},out/'final_checkpoint.pt')
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


def run_varpro(args,data_path,root):
    from fisher_runner import target_reaction
    parent=next((root/'source/aaai/varpro').rglob('fisher_kpp_varpro_f1.py')).parent
    sys.path.insert(0,str(parent))
    spec=importlib.util.spec_from_file_location('fisher_original_varpro',parent/'fisher_kpp_varpro_f1.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    # The source numerical method, random features and solver remain unchanged.
    # Only the externally generated target-dependent dataset is substituted.
    mod.generate_dataset=lambda config:data_path
    seed=43 if args.seed is None else args.seed
    out=args.output/args.candidate/f'seed_{seed}'/'varprof1'
    out.mkdir(parents=True,exist_ok=True)
    (out/'manifest.json').write_text(json.dumps({'problem':'fisher','method':'varprof1','seed':seed,'target':args.candidate,
        'data_path':str(data_path),'data_sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'source_sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [parent/'fisher_kpp_varpro_f1.py',parent/'common.py']},
        'max_nfev':args.stop_after or args.epochs,'source_hyperparameters_note':'The original metrics data.output_path records the planned generator destination; actual substituted canonical dataset is data_path in this manifest.'},indent=2))
    start=time.perf_counter()
    mod.run(output_dir=str(out),seed=seed,projection_solver='lstsq',max_nfev=args.stop_after or args.epochs,verbose=0)
    elapsed=time.perf_counter()-start
    metrics=json.loads((out/'metrics.json').read_text())
    summary={'problem':'fisher','method':'varprof1','seed':seed,'target':args.candidate,
        'err_u':metrics['err_u'],'err_target':metrics['err_r'],'epochs':None,
        'nfev':metrics['solver']['nfev'],'njev':metrics['solver']['njev'],'max_nfev':args.stop_after or args.epochs,
        'solver_success':metrics['solver']['success'],'solver_message':metrics['solver']['message'],
        'iteration_units':'maximum nonlinear least-squares function evaluations, not neural-gradient epochs',
        'wall_seconds':elapsed,'is_complete_original_budget':not args.stop_after and args.epochs==400000,
        'source_caveat':'Original frozen random feature state and unconstrained reaction projection preserved; algorithm may terminate before max_nfev.'}
    with np.load(out/'predictions.npz') as a:
        truth=target_reaction(a['reaction_xy'],args.candidate)
        summary['err_target_analytic']=float(np.linalg.norm(a['r_prediction'].ravel()-truth)/np.linalg.norm(truth))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)


def run_bpn(args,data_path,root,source,quiet_progress,target_reaction,replace_target):
    if args.stop_after:
        raise ValueError('BPN timing probes require explicit inner/outer accounting; use full original400k state updates.')
    if args.epochs!=400000:
        raise ValueError('BPN adapter preserves original5000+7900*50=400000 state updates.')
    mod=notebook_module(source/'bpn_fisher_final.ipynb','fisher_original_bpn')
    seed=42 if args.seed is None else args.seed
    cfg=mod.CONFIG;cfg.seed=seed
    bpn=mod.BPN
    mod.make_problem_data=replace_target(mod.make_problem_data,'r_true','target_function(xy)',
        {'target_function':lambda xy:target_reaction(xy,args.candidate)})
    out=args.output/args.candidate/f'seed_{seed}'/'bpn'
    out.mkdir(parents=True,exist_ok=True)
    (out/'manifest.json').write_text(json.dumps({'problem':'fisher','method':'bpn','seed':seed,'target':args.candidate,
        'config':asdict(cfg),'bpn_config':asdict(bpn),
        'source_sha256':hashlib.sha256((source/'bpn_fisher_final.ipynb').read_bytes()).hexdigest(),
        'canonical_evaluation_data_sha256':hashlib.sha256(data_path.read_bytes()).hexdigest(),
        'training_data_note':'Original BPN own tensor-grid sampler and noise generator retained. Canonical data file used only for final common-grid evaluation.',
        'source_caveat':'Original BPN has12x12 basis, unconstrained coefficients, plain tanh state network, different tensor-grid sampling and seed42. Original behavior retained; not a fully matched optimization-only comparator.',
        'truth_caveat':'Returned c_true contains original-reference coefficients only; modified reaction is outside that span.'},indent=2))
    mod.trange=lambda *a,**kw:quiet_progress(range(*a))
    start=time.perf_counter()
    features=mod.FEATURES()
    logs,model,coeff,data=mod.train_bpn(cfg,bpn,features,device=torch.device(args.device),monitor=None)
    metrics=mod.evaluate(model,features,coeff,data,cfg)
    elapsed=time.perf_counter()-start
    # Compare final-time state on correctly ordered common evaluation grid too;
    # retain original all-space-time metric separately because the notebook's
    # all_txy ordering differs from its snapshots flattening.
    from fisher_core.training import FisherKPPBenchmark
    from fisher_core.config import TrainConfig
    benchmark=FisherKPPBenchmark(data_path,TrainConfig(seed=seed,device=args.device,n_basis_x=8,n_basis_y=8))
    with torch.no_grad():
        uhat=model(benchmark.state_eval_txy)
        rhat=cfg.reaction_floor+features(benchmark.eval_xy)@coeff
        eu=float(torch.linalg.vector_norm(uhat-benchmark.state_true_eval)/torch.linalg.vector_norm(benchmark.state_true_eval))
        er=float(torch.linalg.vector_norm(rhat-benchmark.r_true_eval)/torch.linalg.vector_norm(benchmark.r_true_eval))
    summary={'problem':'fisher','method':'bpn','seed':seed,'target':args.candidate,'err_u':eu,'err_target':er,
        'epochs':400000,'wall_seconds':elapsed,'is_complete_original_budget':True,
        'original_space_time_err_u':metrics['err_u'],'original_grid_err_target':metrics['err_r']}
    truth=target_reaction(benchmark.eval_xy.cpu().double().numpy(),args.candidate)
    summary['err_target_analytic']=float(np.linalg.norm(rhat.cpu().numpy().ravel()-truth)/np.linalg.norm(truth))
    torch.save({'model':model.state_dict(),'coeff':coeff.detach().cpu(),'logs':logs,
        'data':{k:v.detach().cpu() if isinstance(v,torch.Tensor) else v for k,v in data.items()}},out/'checkpoint.pt')
    (out/'logs.json').write_text(json.dumps(logs))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
