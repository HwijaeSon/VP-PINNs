"""Original Darcy baseline updates exposed through the common timing interface.

No original source is edited. One step is one state-network update. For BPN,
the hypergradient/coefficient update preceding each 50-step inner block is
charged to its first state update, preserving all 7900 outer updates.
"""
from __future__ import annotations
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from darcy_runner import Target, grid, load_notebook, patch_truth, write_json

VERSION = "darcy_native_cost_v1"


def fingerprint(values):
    h=hashlib.sha256()
    for key,value in sorted(values.items()):
        h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_native_stepper(a):
    from rebuttal_darcy import resolve_target,NullTiming,timing_metadata
    setup_wall=time.perf_counter();setup_cpu=time.process_time()
    freeze=resolve_target(a)
    if a.basis_family!="rbf" or a.ridge:
        raise ValueError("Native baseline protocols retain their original RBF/MLP representation and no added ridge")
    if a.method=="hpinn" and a.epochs%20:
        raise ValueError("Original hPINN divides its epoch budget into 20 equal AL rounds")
    torch.set_num_threads(a.threads)
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    method=a.method
    source_method="vanilla" if method=="vanilla100" else method
    m,source=load_notebook(source_method)
    target=Target(m,a.target,a.amplitude,a.frequency)
    patch_truth(m,target,source_method)
    if a.compute_budget_from_summary is not None:
        reference=json.loads(a.compute_budget_from_summary.read_text())
        if reference.get("target")!=json.loads(json.dumps(target.metadata())):
            raise ValueError("Compute reference target mismatch")
        if reference.get("source_protocol") is not True:
            raise ValueError("Native baseline cost requires native vanilla100 reference")
        if not a.smoke_test and reference.get("freeze",{}).get("sha256")!=freeze.get("sha256"):
            raise ValueError("Compute reference freeze mismatch")
        for key,value in (("n_obs",a.n_obs),("observation_noise",a.noise)):
            if reference.get(key)!=value:raise ValueError("Compute reference condition mismatch: "+key)
    common=dict(seed=a.seed,device=a.device,n_obs=a.n_obs,observation_noise=a.noise,output_dir=str(out))
    field=None;coeff=None;bpn=None
    if method in {"vanilla","vanilla100","hpinn"}:
        config=m.BaselineConfig(**common,method="100vanilla" if method=="vanilla100" else method,
            kappa_mode="nn",n_basis_x=a.basis_size,n_basis_y=a.basis_size,epochs=a.epochs,plot_every=0)
        dtype=m.torch_dtype(config.dtype)
        basis=m.PositivePartitionRBF2D(a.basis_size,a.basis_size,config.rbf_width_scale).to(device=a.device,dtype=dtype)
        coeff_true=m.make_true_coefficients(basis,a.device,dtype).detach()
        m.set_seed(a.seed)
        data=m.sample_training_data(config,basis,coeff_true,dtype)
        model,field,optimizer,coefficient_optimizer=m.build_models(config,basis)
    elif method=="multiadam":
        config=m.DarcyMultiAdamConfig(**common,n_basis_x=a.basis_size,n_basis_y=a.basis_size,
            epochs=a.epochs,plot_every=0)
        m.set_seed(a.seed);dtype=m.torch_dtype(config.dtype)
        basis=m.PositivePartitionRBF2D(a.basis_size,a.basis_size,config.rbf_width_scale).to(device=a.device,dtype=dtype)
        coeff_true=m.make_true_coefficients(basis,a.device,dtype).detach()
        data=m.sample_training_data(config,basis,coeff_true,dtype)
        model=m.HardDirichletState(config.hidden_dims).to(device=a.device,dtype=dtype)
        coeff=nn.Parameter(torch.zeros(basis.output_dim,1,device=a.device,dtype=dtype))
        optimizer=m.MultiAdam(model.parameters(),n_groups=2,lr=config.lr_u,betas=config.multiadam_betas,eps=config.eps)
        coefficient_optimizer=torch.optim.Adam([coeff],lr=config.lr_coeff,betas=config.coeff_adam_betas,eps=config.eps)
    elif method=="bpn":
        config=m.DarcyConfig(**common)  # original native12x12 dictionary
        bpn=m.BPNConfig()
        if a.smoke_test:
            # Explicit development-only shortened warmup, matching the prior
            # target-only runner; every inner/hypergradient formula is native.
            bpn.warmup_epochs=min(5000,max(1,a.epochs-50))
            bpn.outer_iters=max(1,(a.epochs-bpn.warmup_epochs)//50)
        data,basis,model,coeff_true=m.setup(config)
        dtype=m.torch_dtype(config.dtype)
        optimizer=torch.optim.Adam(model.parameters(),lr=config.lr_u)
        coeff=nn.Parameter(torch.full((basis.output_dim,1),bpn.c_init_value,device=a.device,dtype=dtype))
        coefficient_optimizer=torch.optim.Adam([coeff],lr=bpn.lr_c)
    else:
        raise ValueError(method)
    data_keys=("xy_pde","source_pde","xy_obs","u_obs")
    initial_state_hash=fingerprint(model.state_dict())
    initial_target_hash=fingerprint(field.state_dict()) if field is not None else fingerprint({"coeff":coeff})
    data_hash=fingerprint({k:data[k] for k in data_keys})
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/"initial_state.pt")
    np.savez_compressed(out/"training_data.npz",**{k:data[k].detach().cpu().numpy() for k in data_keys})
    milestones={int(v) for v in a.checkpoint_milestones.split(",") if v}
    if bpn is not None:milestones.add(bpn.warmup_epochs)
    manifest={"problem":"darcy","method":method,"seed":a.seed,"target":target.metadata(),"freeze":freeze,
        "source_protocol":True,"adapter_version":VERSION,"configuration":dataclasses.asdict(config),
        "bpn_configuration":dataclasses.asdict(bpn) if bpn is not None else None,
        "basis_family":"neural_network" if field is not None else "rbf","basis_size":None if field is not None else config.n_basis_x,
        "basis_dimension":None if field is not None else basis.output_dim,
        "comparison_reference_basis_size":a.basis_size,"n_obs":a.n_obs,"observation_noise":a.noise,
        "source":str(source),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
        "adapter_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "state_initialization_sha256":initial_state_hash,"target_initialization_sha256":initial_target_hash,
        "training_points_sha256":data_hash,"checkpoint_milestones":sorted(milestones),
        "run_kind":"compute_profile" if a.profile_only else "matched_compute_budget" if a.max_compute_seconds is not None else "development_probe" if a.smoke_test or a.epochs!=400000 else "full_original_budget",
        "epoch_definition":"one state-network update; BPN includes preceding hypergradient/coefficient work on the first update of each50-update inner block",
        "bpn_profile_rule":"Steady measured windows must contain a multiple of50 state updates, hence every outer hypergradient is charged" if bpn else None,
        "extension_policy":"After400k: same constant optimizers; hPINN retains its final multiplier/penalty; BPN continues its original50-inner-update cadence",
        "timing_policy":"cpu_thread_v2: native CUDA kernel interval union plus scoped CPU numerical compute; transfers, synchronization, diagnostics and IO excluded"}
    identity={k:manifest[k] for k in ["problem","method","seed","target","source_protocol","adapter_version",
        "configuration","bpn_configuration","training_points_sha256"]}
    identity["frozen_target_sha256"]=freeze.get("sha256")
    identity["configuration"]={k:v for k,v in identity["configuration"].items() if k not in {"output_dir","device"}}
    identity=json.loads(json.dumps(identity))
    # Exact data and optimizer/AL/BPN phase state are all checkpointed.
    iteration=0;al_round=0;mu=config.mu_init if method=="hpinn" else None
    lambda_obs=torch.zeros_like(data["u_obs"]) if method=="hpinn" else None
    outer_updates=0;logs=[]
    eval_xy=grid(101,dtype,a.device);validation_xy=grid(41,dtype,a.device,midpoint=True)
    eval_true=target(eval_xy)[0].detach();eval_u=m.exact_state(eval_xy).detach()
    validation_source=m.exact_forcing(validation_xy,basis,coeff_true,config.kappa_floor).detach()
    runtime=SimpleNamespace(args=a,model=model,field=field,basis=basis,config=config,bpn=bpn,
        data=data,target=target,manifest=manifest,optimizer=optimizer,coefficient_optimizer=coefficient_optimizer,
        start_iteration=0,suppress_diagnostics=False,output_dir=out)
    training_start=time.perf_counter()

    def prediction(xy):
        return field.value_only(xy) if field is not None else config.kappa_floor+basis(xy)@coeff

    def residual_at(xy,source_value):
        if field is not None:return m.darcy_residual(model,field,xy,source_value)
        return m.darcy_residual(model,xy,source_value,basis,coeff,config.kappa_floor)

    def evaluate():
        with torch.no_grad():
            up=model(eval_xy);kp=prediction(eval_xy)
            result={"err_u":float(torch.linalg.vector_norm(up-eval_u)/torch.linalg.vector_norm(eval_u)),
                "err_target":float(torch.linalg.vector_norm(kp-eval_true)/torch.linalg.vector_norm(eval_true))}
            obs=float((up-eval_u).square().mean())
        with torch.enable_grad():
            xy=validation_xy.detach().clone().requires_grad_(True)
            pde=float(residual_at(xy,validation_source).detach().square().mean())
        result.update(common_validation_pde_mse=pde,common_validation_observation_mse=obs,
            common_loss=pde+100*obs,common_loss_unweighted=pde+obs,
            common_loss_definition="PDE MSE on fixed41x41 midpoint grid +100*clean state MSE on fixed101x101 grid; no representation penalty")
        return result

    def save_checkpoint(path,epoch=None):
        if epoch is not None and int(epoch)!=iteration:raise ValueError("Checkpoint epoch differs from actual update count")
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"identity":identity,"manifest":manifest,"epoch":iteration,"model":model.state_dict(),
            "field":None if field is None else field.state_dict(),"coeff":None if coeff is None else coeff.detach().cpu(),
            "basis":basis.state_dict(),"optimizer":optimizer.state_dict(),
            "coefficient_optimizer":coefficient_optimizer.state_dict(),
            "data":{k:v.detach().cpu() for k,v in data.items()},
            "phase_state":{"al_round":al_round,"mu":mu,"lambda_obs":None if lambda_obs is None else lambda_obs.detach().cpu(),
                "bpn_outer_updates":outer_updates},"cpu_rng_state":torch.random.get_rng_state()},path)

    def load_checkpoint(path,require_optimizer=True):
        nonlocal iteration,al_round,mu,lambda_obs,outer_updates
        saved=torch.load(path,map_location=a.device,weights_only=False)
        if saved.get("identity")!=identity:raise ValueError("Native checkpoint identity/config/data mismatch; legacy checkpoints are not exact-resume artifacts")
        model.load_state_dict(saved["model"]);basis.load_state_dict(saved["basis"])
        if field is not None:field.load_state_dict(saved["field"])
        else:
            with torch.no_grad():coeff.copy_(saved["coeff"].to(device=a.device,dtype=dtype))
        if method=="multiadam":
            # The supplied standalone MultiAdam exports state_dict but has no
            # loader. Restore exactly those native fields; params stay bound
            # to the current state network.
            for key,value in saved["optimizer"].items():setattr(optimizer,key,value)
        else:optimizer.load_state_dict(saved["optimizer"])
        coefficient_optimizer.load_state_dict(saved["coefficient_optimizer"])
        for key,value in saved["data"].items():data[key]=value.to(a.device)
        phase=saved["phase_state"];al_round=phase["al_round"];mu=phase["mu"]
        lambda_obs=None if phase["lambda_obs"] is None else phase["lambda_obs"].to(a.device)
        outer_updates=phase["bpn_outer_updates"];iteration=int(saved["epoch"])
        torch.random.set_rng_state(saved["cpu_rng_state"].cpu())
        runtime.start_iteration=iteration
        return iteration

    def step(timing,requested_iteration):
        nonlocal iteration,al_round,mu,lambda_obs,outer_updates
        if int(requested_iteration)!=iteration:raise ValueError("Native step iteration must match its checkpoint state")
        scope=timing.cpu_compute if torch.device(a.device).type=="cpu" else timing.phase
        with scope("native_training_update"):
            if method in {"vanilla","vanilla100","hpinn"}:
                if method=="hpinn":
                    next_round=min(iteration//(config.epochs//config.k_outer),config.k_outer-1)
                    if next_round>al_round:
                        if next_round!=al_round+1:raise RuntimeError("Skipped hPINN AL boundary")
                        previous_mu=mu;mu=config.beta*mu
                        with torch.no_grad():lambda_obs=(lambda_obs+2.*previous_mu*(model(data["xy_obs"])-data["u_obs"])).detach()
                        al_round=next_round
                optimizer.zero_grad(set_to_none=True);coefficient_optimizer.zero_grad(set_to_none=True)
                xy=data["xy_pde"].detach().clone().requires_grad_(True)
                pde=m.darcy_residual(model,field,xy,data["source_pde"]).square().mean()
                obs_res=model(data["xy_obs"])-data["u_obs"];obs=obs_res.square().mean()
                loss=(mu*pde+mu*obs+(lambda_obs*obs_res).mean()) if method=="hpinn" else pde+(100. if method=="vanilla100" else 1.)*obs
                loss.backward();optimizer.step();coefficient_optimizer.step()
            elif method=="multiadam":
                coefficient_optimizer.zero_grad(set_to_none=True)
                xy=data["xy_pde"].detach().clone().requires_grad_(True)
                pde=m.darcy_residual(model,xy,data["source_pde"],basis,coeff,config.kappa_floor).square().mean()
                obs=(model(data["xy_obs"])-data["u_obs"]).square().mean()
                wp=config.weight_pde*pde;wo=config.weight_obs*obs
                coeff.grad=torch.autograd.grad(wp,coeff,retain_graph=True,create_graph=False)[0]
                optimizer.step([wp,wo]);coefficient_optimizer.step()
                with torch.no_grad():coeff.clamp_(min=0)
            else:
                if iteration>=bpn.warmup_epochs and (iteration-bpn.warmup_epochs)%bpn.finetune_epochs==0:
                    hyper,_=m.hypergradient(model,data,basis,coeff,config,bpn)
                    coefficient_optimizer.zero_grad(set_to_none=True);coeff.grad=hyper.clone();coefficient_optimizer.step()
                    if bpn.project_nonnegative:
                        with torch.no_grad():coeff.clamp_(min=0)
                    outer_updates+=1
                # Exactly the source train_inner update, without its discarded
                # diagnostic scalar copies inside the measured training step.
                optimizer.zero_grad(set_to_none=True)
                energy,_=m.inner_objective(model,data,basis,coeff.detach(),config,bpn.inner_tikhonov)
                energy.backward();optimizer.step()
        iteration+=1
        if not runtime.suppress_diagnostics:
            if iteration==1 or iteration%a.log_every==0 or iteration==a.epochs:
                row={"epoch":iteration,"wall_seconds":time.perf_counter()-training_start,
                    "al_round":al_round if method=="hpinn" else None,"bpn_outer_updates":outer_updates if bpn else None,**evaluate()}
                logs.append(row);write_json(out/"logs.json",logs);write_json(out/"status.json",row)
                print("PROGRESS",json.dumps(row),flush=True)
            if a.checkpoint_every>0 and iteration%a.checkpoint_every==0:save_checkpoint(out/"checkpoint.pt",iteration)
            if iteration in milestones:save_checkpoint(out/f"checkpoint_{iteration}.pt",iteration)

    def finalize(epochs,windows=None):
        if epochs!=iteration:raise ValueError("Final iteration count mismatch")
        windows=windows or [];metrics=evaluate()
        with torch.no_grad():np.savez_compressed(out/"predictions.npz",xy=eval_xy.cpu(),u_prediction=model(eval_xy).cpu(),
            u_truth=eval_u.cpu(),k_prediction=prediction(eval_xy).cpu(),k_truth=eval_true.cpu())
        save_checkpoint(out/"final_model.pt",iteration)
        summary={**{k:manifest[k] for k in ["problem","method","seed","target","freeze","source_protocol","adapter_version",
            "basis_family","basis_size","basis_dimension","n_obs","observation_noise","epoch_definition","extension_policy"]},
            "run_kind":manifest["run_kind"],"completed":True,"epochs":iteration,"maximum_epochs":a.epochs,
            "wall_seconds":time.perf_counter()-training_start,"timing_windows":windows,
            "is_complete_original_budget":iteration==400000 and a.epochs==400000 and not a.smoke_test and a.max_compute_seconds is None,
            "state_initialization_sha256":initial_state_hash,"training_points_sha256":data_hash,
            "native_bpn_outer_updates":outer_updates if bpn else None,"native_bpn_warmup_updates":min(iteration,bpn.warmup_epochs) if bpn else None,
            "native_hpinn_round":al_round if method=="hpinn" else None,"native_hpinn_mu":mu,
            "setup_wall_seconds":runtime.setup_wall_seconds,"setup_cpu_process_seconds":runtime.setup_cpu_process_seconds,**metrics}
        if windows:
            total=sum(t["compute_only_seconds"] for t in windows);count=sum(t["measured_steps"] for t in windows)
            summary.update(timing_metadata(windows),profiled_compute_only_seconds=total,profiled_training_steps=count,
                mean_profiled_compute_seconds_per_step=total/count,estimated_full_compute_only_seconds=iteration*total/count)
            if a.max_compute_seconds is not None or a.measure_full_compute:
                summary.update(compute_only_seconds=total,compute_coverage="all_training_updates",
                    profile_valid=all(t["profile_valid"] for t in windows) and count==iteration,
                    cpu_numeric_seconds=sum(t["cpu_numeric_seconds"] for t in windows),
                    gpu_kernel_seconds=sum(t["gpu_kernel_seconds"] for t in windows))
            if a.max_compute_seconds is not None:summary.update(compute_budget_seconds=a.max_compute_seconds,
                actual_compute_only_seconds=total,budget_reached=total>=a.max_compute_seconds,
                budget_overshoot_seconds=max(0,total-a.max_compute_seconds),budget_stopping_resolution_steps=a.budget_profile_block)
        if any(not math.isfinite(summary[k]) for k in ("err_u","err_target","common_loss")):raise RuntimeError("Nonfinite native baseline metric")
        write_json(out/"summary.json",summary);print("FINAL",json.dumps(summary),flush=True)
        return summary

    runtime.step=step;runtime.train_one_step=step;runtime.evaluate=evaluate;runtime.save_checkpoint=save_checkpoint
    runtime.load_checkpoint=load_checkpoint;runtime.finalize=finalize;runtime.get_coefficients=lambda:coeff
    runtime.phase_state=lambda:{"iteration":iteration,"al_round":al_round,"mu":mu,"lambda_obs":lambda_obs,"outer_updates":outer_updates}
    if a.resume is not None:load_checkpoint(a.resume)
    elif not a.profile_only:save_checkpoint(out/"checkpoint_0.pt",0)
    if bpn is not None and a.profile_only and runtime.start_iteration+a.profile_warmup>=bpn.warmup_epochs:
        if a.profile_steps%bpn.finetune_epochs:raise ValueError("BPN steady profile must measure a complete multiple of50 state updates")
        a.profile_memory_steps=max(a.profile_memory_steps,bpn.finetune_epochs) if a.profile_memory_steps else 0
        a.profile_wall_steps=max(a.profile_wall_steps,bpn.finetune_epochs) if a.profile_wall_steps else 0
    if bpn is not None and not a.profile_only and a.profile_every>0 and a.profile_steps%bpn.finetune_epochs:
        raise ValueError("BPN sampled profiles require --profile-steps50 or a multiple; use --profile-every0 for accuracy-only runs")
    runtime.setup_wall_seconds=time.perf_counter()-setup_wall;runtime.setup_cpu_process_seconds=time.process_time()-setup_cpu
    write_json(out/"manifest.json",manifest);write_json(out/"config.json",manifest)
    return runtime
