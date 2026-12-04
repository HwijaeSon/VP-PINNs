"""Fisher rebuttal bases, source-preserving instrumentation, and common objectives."""
from __future__ import annotations
import ast
from contextlib import nullcontext
import inspect
import json
import math
import time
import numpy as np
import torch
from scipy.optimize import nnls
from fisher_runner import ft, fb, target_reaction


class TensorBSpline2D(torch.nn.Module):
    """Clamped uniform cubic tensor B-splines: nonnegative, partition of unity."""
    def __init__(self,n=8,degree=3):
        super().__init__()
        if n<degree+1:raise ValueError('At least degree+1 basis functions required')
        self.n_x=self.n_y=n;self.degree=degree
        knots=torch.cat((torch.zeros(degree+1,dtype=torch.float64),
            torch.linspace(0,1,n-degree+1,dtype=torch.float64)[1:-1],torch.ones(degree+1,dtype=torch.float64)))
        self.register_buffer('knots',knots)
    @property
    def output_dim(self):return self.n_x*self.n_y
    def _values(self,x):
        t=self.knots.to(x);n=self.n_x;p=self.degree
        values=((x[:,None]>=t[:-1])&(x[:,None]<t[1:])).to(x.dtype)
        for d in range(1,p+1):
            count=len(t)-d-1
            left_den=t[d:d+count]-t[:count]
            right_den=t[d+1:d+1+count]-t[1:1+count]
            left=(x[:,None]-t[:count])/left_den.clamp_min(torch.finfo(x.dtype).eps)
            right=(t[d+1:d+1+count]-x[:,None])/right_den.clamp_min(torch.finfo(x.dtype).eps)
            values=left*(left_den>0)*values[:,:count]+right*(right_den>0)*values[:,1:count+1]
        endpoint=torch.zeros_like(values);endpoint[:,-1]=1
        return torch.where((x==1)[:,None],endpoint,values)
    def forward(self,xy):
        bx,by=self._values(xy[:,0]),self._values(xy[:,1])
        return (by[:,:,None]*bx[:,None,:]).reshape(len(xy),-1)
    def numpy(self,xy):
        with torch.no_grad():return self(torch.as_tensor(xy,dtype=torch.float64,device=self.knots.device)).cpu().numpy()


class ProjectedCoefficients(torch.nn.Module):
    def __init__(self,q,initial_offset,dtype):
        super().__init__();self.coeff=torch.nn.Parameter(torch.full((q,1),initial_offset,dtype=dtype))
    def forward(self):return self.coeff
    def project(self):
        with torch.no_grad():self.coeff.clamp_(min=0)


class NullTiming:
    def phase(self,*a,**kw):return nullcontext()
    def cpu_compute(self,*a,**kw):return nullcontext()
    def transfer(self,*a,**kw):return nullcontext()


class TrainingHook:
    def __init__(self,benchmark,*,diagnostic_every=1000,time_budget=None,max_steps=None,active_tol=1e-10,output_dir=None,resume_checkpoint=None):
        self.benchmark=benchmark;self.diagnostic_every=diagnostic_every
        self.time_budget=time_budget;self.max_steps=max_steps;self.active_tol=active_tol
        self.iteration_limit=None;self.measurement_mode=False;self.stop_requested=False;self.phase_steps={}
        self.latest_optimizer=None;self.latest_scheduler=None
        self.output_dir=output_dir;self.resume_checkpoint=resume_checkpoint;self.start_epoch=1
        if resume_checkpoint:self.start_epoch=int(torch.load(resume_checkpoint,map_location="cpu",weights_only=False)["epoch"])+1
        self.timing=NullTiming();self.epoch=0;self.start=None;self.steps=self.start_epoch-1
        self.latest_model=None;self.latest_coeff=None;self.latest_module=None
        self.previous_active=None;self.occupancy=np.zeros(benchmark.q,dtype=np.int64)
        self.nnls_calls=0;self.flip_events=0;self.flipped_coefficients=0;self.max_kkt=0.;self.kkt_sum=0.
        self.samples=[];self.latest_d=None;self.latest_A=None;self.latest_phase=None
    def setup(self,model,module,optimizer,scheduler):
        if self.resume_checkpoint:
            saved=torch.load(self.resume_checkpoint,map_location=self.benchmark.device,weights_only=False)
            if saved["epoch"]>self.benchmark.config.staged_warmup_epochs:raise ValueError("Resume/profile currently requires initial or warmup-stage checkpoint; final checkpoint is for evaluation")
            for key,value in saved.get("experiment_metadata",{}).items():
                if key in getattr(self,"experiment_metadata",{}) and self.experiment_metadata[key]!=value:raise ValueError("Checkpoint experiment mismatch: "+key)
            model.load_state_dict(saved["model_state"])
            if module is not None and saved.get("coefficient_module") is not None:module.load_state_dict(saved["coefficient_module"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.step_index=saved["scheduler"]["step_index"]
            scheduler.initial_lrs=saved["scheduler"]["initial_lrs"]
        elif self.output_dir is not None:
            self.save_checkpoint(0,"initial",model,module,optimizer,scheduler)
    def save_checkpoint(self,epoch,phase,model,module,optimizer,scheduler):
        from pathlib import Path
        coefficient=(module().detach() if module is not None else self.latest_coeff)
        if coefficient is None:coefficient=torch.full((self.benchmark.q,1),.5,device=self.benchmark.device,dtype=self.benchmark.dtype)
        torch.save({"epoch":epoch,"phase":phase,"experiment_metadata":getattr(self,"experiment_metadata",{}),"model_state":model.state_dict(),"coeff":coefficient.cpu(),
            "coefficient_module":module.state_dict() if module is not None else None,"optimizer":optimizer.state_dict(),
            "scheduler":{"step_index":scheduler.step_index,"initial_lrs":scheduler.initial_lrs,"total_steps":scheduler.total_steps,"min_lr":scheduler.min_lr}},Path(self.output_dir)/f"profile_checkpoint_{epoch}.pt")
    def begin_step(self,epoch):
        if self.start is None:self.start=time.perf_counter()
        self.epoch=epoch
    def neural_scope(self,name):
        return self.timing.cpu_compute(name+"_cpu") if self.benchmark.device.type=="cpu" else self.timing.phase(name)
    def backward(self,total):
        with self.neural_scope("backward"):total.backward()
    def optimizer_step(self,optimizer,module):
        with self.neural_scope('optimizer'):
            optimizer.step()
            if isinstance(module,ProjectedCoefficients):module.project()
    def observe_nnls(self,c,kkt):
        active=c<=self.active_tol;self.occupancy+=active;self.nnls_calls+=1
        if self.previous_active is not None:
            count=int(np.count_nonzero(active!=self.previous_active))
            self.flipped_coefficients+=count;self.flip_events+=int(count>0)
        self.previous_active=active.copy();self.max_kkt=max(self.max_kkt,float(kkt));self.kkt_sum+=float(kkt)
    def after_step(self,epoch,phase,model,coeff,module,optimizer,scheduler):
        self.steps=epoch;self.latest_model=model;self.latest_module=module;self.latest_phase=phase
        self.latest_coeff=(module.coeff.detach() if isinstance(module,ProjectedCoefficients) else coeff.detach())
        self.latest_optimizer=optimizer;self.latest_scheduler=scheduler
        self.phase_steps[phase]=self.phase_steps.get(phase,0)+1
        if not self.measurement_mode and self.output_dir is not None and epoch in (1000,self.benchmark.config.staged_warmup_epochs,self.benchmark.config.epochs):
            self.save_checkpoint(epoch,phase,model,module,optimizer,scheduler)
        if not self.measurement_mode and self.diagnostic_every>0 and (epoch%self.diagnostic_every==0 or epoch==self.benchmark.config.epochs):
            self.sample_diagnostics()
    def should_stop(self):
        return (self.stop_requested or (self.max_steps is not None and self.steps>=self.max_steps) or
            (self.time_budget is not None and time.perf_counter()-self.start>=self.time_budget))
    def sample_diagnostics(self):
        b=self.benchmark
        if self.latest_A is None:return
        A=self.latest_A.cpu().double().numpy();d=self.latest_d.cpu().double().numpy().ravel()
        c=self.latest_coeff.cpu().double().numpy().ravel();n=len(A)
        aug=math.sqrt(b.config.weight_pde/n)*A;rhs=math.sqrt(b.config.weight_pde/n)*d
        if b.config.smoothness_lambda>0:
            aug=np.vstack((aug,math.sqrt(b.config.smoothness_lambda/len(b.smooth_matrix_np))*b.smooth_matrix_np))
            rhs=np.concatenate((rhs,np.zeros(len(b.smooth_matrix_np))))
        s=np.linalg.svd(aug,compute_uv=False);raw=np.linalg.svd(A,compute_uv=False)
        grad=aug.T@(aug@c-rhs);active=c<=self.active_tol
        kkt=max(np.maximum(-c,0).max(initial=0),np.maximum(-grad,0).max(initial=0),np.abs(c*grad).max(initial=0))/(1+np.linalg.norm(rhs))
        self.samples.append({'epoch':self.steps,'phase':self.latest_phase,
            'condition_design':float(raw[0]/raw[-1]) if raw[-1]>0 else float('inf'),
            'condition_augmented':float(s[0]/s[-1]) if s[-1]>0 else float('inf'),
            'effective_rank_design':int((raw>raw[0]*max(A.shape)*np.finfo(float).eps).sum()),
            'active_count':int(active.sum()),'kkt_latest_design':float(kkt),
            'note':'Final trained-state design and final coefficients.' if self.latest_phase=='posthoc_final' else 'Design is from the pre-update state; projected-Adam coefficients are post-update; source softplus coefficients retain their native logging convention.'})
    def payload(self):
        return {'active_threshold':self.active_tol,'nnls_solve_count':self.nnls_calls,
            'active_set_flip_events':self.flip_events,'active_coefficients_flipped_total':self.flipped_coefficients,
            'active_occupancy_fraction':(self.occupancy/max(1,self.nnls_calls)).tolist(),
            'nnls_kkt_max':self.max_kkt,'nnls_kkt_mean':self.kkt_sum/max(1,self.nnls_calls),
            'sample_every_epochs':self.diagnostic_every,'condition_samples':self.samples,'phase_steps':self.phase_steps}


def instrument_benchmark(benchmark,hook):
    original_pde=benchmark.pde_terms;original_data=benchmark.data_losses
    def pde(model):
        with hook.neural_scope('assemble'):
            result=original_pde(model)
        hook.latest_d=result[0].detach();hook.latest_A=result[1].detach()
        return result
    def data(model):
        with hook.neural_scope('data_forward'):return original_data(model)
    benchmark.pde_terms=pde;benchmark.data_losses=data
    # inspect includes indentation on following lines; dedent all lines first.
    import textwrap
    tree=ast.parse(textwrap.dedent(inspect.getsource(ft.FisherKPPBenchmark.solve_vp_coefficients)))
    body=tree.body[0].body
    def assignment_name(node):
        return node.targets[0].id if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) else None
    ai=next(i for i,x in enumerate(body) if assignment_name(x)=='A_blocks')
    ci=next(i for i,x in enumerate(body) if assignment_name(x)=='coeff')
    def scope(expression,nodes):
        return ast.With(items=[ast.withitem(context_expr=ast.parse(expression,mode='eval').body)],body=nodes)
    class CPUSubstitution(ast.NodeTransformer):
        def visit_Call(self,node):
            if ast.unparse(node) in ('A.detach().cpu()','d.detach().cpu()'):
                return ast.Name(id=ast.unparse(node)[0]+'_cpu',ctx=ast.Load())
            return self.generic_visit(node)
    a_block=CPUSubstitution().visit(body[ai]);d_block=CPUSubstitution().visit(body[ai+1])
    observe=ast.parse('hook.observe_nnls(c_np,kkt)').body[0]
    tree.body[0].body=body[:ai]+[
        scope("hook.timing.transfer('d2h')",ast.parse('A_cpu=A.detach().cpu()').body),
        scope("hook.timing.cpu_compute('nnls_assembly')",[a_block]),
        scope("hook.timing.transfer('d2h')",ast.parse('d_cpu=d.detach().cpu()').body),
        scope("hook.timing.cpu_compute('nnls')",[d_block]+body[ai+2:ci]),
        observe,scope("hook.timing.transfer('h2d')",[body[ci]])]+body[ci+1:]
    namespace={**ft.__dict__,'hook':hook}
    exec(compile(ast.fix_missing_locations(tree),'<fisher_nnls_instrumented>','exec'),namespace)
    import types
    benchmark.solve_vp_coefficients=types.MethodType(namespace['solve_vp_coefficients'],benchmark)


def training_generator(benchmark,method,shared,hook,matched_basis=False):
    """Copy original AST and insert only measurement, projection, and yield hooks."""
    tree=ast.parse(inspect.getsource(ft.train_method))
    class Transformer(ast.NodeTransformer):
        def visit_If(self,node):
            self.generic_visit(node)
            test=ast.unparse(node.test)
            if test=='should_log' or 'cfg.print_every' in test or 'cfg.checkpoint_every' in test:
                node.test=ast.BoolOp(op=ast.And(),values=[node.test,ast.parse('not hook.measurement_mode',mode='eval').body])
            return node
        def visit_Expr(self,node):
            self.generic_visit(node)
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute):
                call=node.value
                if isinstance(call.func.value,ast.Name) and call.func.value.id=='total' and call.func.attr=='backward':
                    return ast.parse('hook.backward(total)').body[0]
                if isinstance(call.func.value,ast.Name) and call.func.value.id=='optimizer' and call.func.attr=='step':
                    return ast.parse('hook.optimizer_step(optimizer,coefficient_module)').body[0]
            return node
        def visit_For(self,node):
            self.generic_visit(node)
            if isinstance(node.target,ast.Name) and node.target.id=='epoch':
                node.body.insert(0,ast.parse('hook.begin_step(epoch)').body[0])
                node.body.extend(ast.parse('hook.after_step(epoch,phase,model,latest_coeff,coefficient_module,optimizer,scheduler)\nyield epoch\nif hook.should_stop():\n    break').body)
            return node
    tree=Transformer().visit(tree)
    fbody=tree.body[0].body
    loop_index=next(i for i,node in enumerate(fbody) if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=="epoch")
    fbody[loop_index:loop_index]=ast.parse("hook.setup(model,coefficient_module,optimizer,scheduler)\nyield 0").body
    from fisher_runner import QuietProgress
    ns={**ft.__dict__,'hook':hook,'trange':lambda start,stop,**kw:QuietProgress(range(max(start,hook.start_epoch),(hook.iteration_limit+1) if hook.iteration_limit is not None else max(stop,(hook.max_steps or 0)+1)))}
    if matched_basis:ns['PositiveCoefficientParameter']=ProjectedCoefficients
    exec(compile(ast.fix_missing_locations(tree),'<fisher_training_instrumented>','exec'),ns)
    generator=ns['train_method'](benchmark,method,shared)
    assert next(generator)==0  # initialization and checkpoint IO outside any measured update
    return generator


def common_objective(model,reaction,benchmark):
    """Same physical objective for all methods; no representation-specific penalty."""
    from fisher_core.models import state_derivatives
    p=benchmark.training_points['pde'].detach().clone().requires_grad_(True)
    u,ut,_,_,uxx,uyy=state_derivatives(model,p)
    residual=ut-benchmark.diffusion*(uxx+uyy)-reaction(p[:,1:])*u*(1-u)
    losses={k:float(v.detach().cpu()) for k,v in benchmark.data_losses(model).items()}
    losses['pde']=float(residual.square().mean().detach().cpu())
    total=losses['pde']+100.*(losses['obs']+losses['ic']+losses['bc'])
    return {'common_loss':total,'common_loss_components':losses,
        'common_loss_weights':{'pde':1.,'obs':100.,'ic':100.,'bc':100.},
        'common_loss_note':'Shared original collocation sampler at this seed and dataset; coefficient-specific regularization excluded across different representations.'}


def approximation_floor(basis,candidate):
    z=np.linspace(0,1,129);xx,yy=np.meshgrid(z,z,indexing='xy');xy=np.c_[xx.ravel(),yy.ravel()]
    phi=basis.numpy(xy);truth=target_reaction(xy,candidate)
    c,_,rank,s=np.linalg.lstsq(phi,truth-.5,rcond=None)
    cn,_=nnls(phi,truth-.5,maxiter=20*phi.shape[1])
    z=(np.arange(128)+.5)/128;xx,yy=np.meshgrid(z,z,indexing='xy');xy=np.c_[xx.ravel(),yy.ravel()]
    p=basis.numpy(xy);truth=target_reaction(xy,candidate)
    return {'ls_heldout_relative_l2':float(np.linalg.norm(.5+p@c-truth)/np.linalg.norm(truth)),
        'nnls_heldout_relative_l2':float(np.linalg.norm(.5+p@cn-truth)/np.linalg.norm(truth)),
        'fit_grid':129,'heldout_grid':128,'dictionary_effective_rank':int(rank),
        'dictionary_condition':float(s[0]/s[-1]),'oracle_active_count':int((cn<=1e-10).sum())}
