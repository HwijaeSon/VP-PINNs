"""Native-notebook Vanilla, AL hPINN, MultiAdam, and BPN source steppers.

Original notebooks are parsed for definitions without executing training cells.
Numerical update formulas and architectures are preserved. Observation noise and
subsampling use the same explicit protocol as the existing source comparisons.
"""
from __future__ import annotations
import ast
import copy
from dataclasses import asdict
import hashlib
import json
import linecache
from pathlib import Path
import sys
import types

import torch

from rebuttal_sources import ROOT, SourceStepper, load_core, make_source_training_data
from cosine_basis import CosineTensorBasis, cosine_metadata


def notebook_definitions(problem,method):
    name=(('multiadam_parabolic.ipynb' if problem=='parabolic' else 'multiadam_elliptic_final.ipynb')
          if method=='multiadam' else 'bpn_'+problem+'_final.ipynb')
    path=ROOT/'source/aaai'/problem/name
    source='\n\n'.join(''.join(cell['source']) for cell in json.loads(path.read_text())['cells'] if cell['cell_type']=='code')
    source='\n'.join(line for line in source.splitlines() if not line.lstrip().startswith(('!','%')))
    tree=ast.parse(source);kept=[]
    for node in tree.body:
        if isinstance(node,ast.Try) and not any(isinstance(child,(ast.Import,ast.ImportFrom)) for child in node.body):
            continue
        if isinstance(node,ast.ImportFrom) and (node.module or '').startswith('src.'):
            # Optional author-code cross-check at the end of the notebook;
            # its optimizer is not used by the notebook training function.
            continue
        if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef,ast.Try)):
            kept.append(node)
        elif isinstance(node,ast.Assign):
            names={target.id for target in node.targets if isinstance(target,ast.Name)}
            if names & {'Tensor','CONFIG','BPN','MAX_MODE','FEATURES','GROUP_SPECS'}:kept.append(node)
    # The supplementary parabolic core filename contains a suffix; provide the
    # notebook's import name in this process without changing its source file.
    if problem=='parabolic' and method=='multiadam':
        sys.modules['vp_pinn_core']=load_core(problem)[0]
    name='rebuttal_native_'+problem+'_'+method
    module=types.ModuleType(name);module.__file__=str(path)+'_definitions'
    sys.modules[name]=module
    linecache.cache[module.__file__]=(len(source),None,source.splitlines(keepends=True),module.__file__)
    exec(compile(ast.Module(body=kept,type_ignores=[]),module.__file__,'exec'),module.__dict__)
    return module,path


def state_hash(model):
    return hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()


class MultiAdamCheckpoint:
    """Expose the source checkpoint interface for either native MultiAdam."""
    def __init__(self,optimizer,problem):self.native=optimizer;self.problem=problem
    def __getattr__(self,name):return getattr(self.native,name)
    def state_dict(self):
        return self.native.dump_state() if self.problem=='parabolic' else self.native.state()
    def load_state_dict(self,state):
        if self.problem=='parabolic':self.native.load_dumped_state(state)
        else:self.native.load(state)


class NeuralSourceStepper(SourceStepper):
    def __init__(self,args):
        shared=copy.copy(args);shared.method='vanilla_weighted'
        super().__init__(shared)
        self.args=args;self.native=None;self.native_path=self.nn_source
        self.mu=0.1 if args.problem=='parabolic' else 1.
        self.mu_growth=1.2 if args.problem=='parabolic' else 2.
        self.round_steps=10000 if args.problem=='parabolic' else 20000
        self.lambda_obs=torch.zeros_like(self.train['u_obs']);self.al_round_updates=0
        if args.method=='multiadam':
            self.native,self.native_path=notebook_definitions(args.problem,'multiadam')
            self.core.set_seed(args.seed)
            cls=self.core.MLP if args.problem=='parabolic' else self.native.MLP
            self.model=cls(self.cfg.hidden_dims_u).to(self.device)
            self.nn=cls((2,20,20,20,20,1)).to(self.device)
            self.optimizer=MultiAdamCheckpoint(self.native.MultiAdam(list(self.model.parameters()),
                n_groups=3,lr=1e-4,betas=(.99,.99)),args.problem)
            self.coeff_optimizer=torch.optim.Adam(self.nn.parameters(),lr=1e-4)
            self.initial_state_hash=state_hash(self.model)
        self.representation_version=(
            'elliptic_multiadam_full_divergence_v2'
            if args.problem=='elliptic' and args.method=='multiadam'
            else 'source_native_baselines_v1')

    def operator(self,points):
        if self.args.problem=='elliptic' and self.args.method=='multiadam':
            # Compute c on the same gradient-enabled coordinates as u so the
            # flux derivative includes both c*Delta(u) and grad(c).grad(u).
            coefficient=self.native.exact_c(points[:,0],points[:,1]).reshape(-1,1)
            return self.native.state_operator(self.model,points,coefficient)[1]
        return super().operator(points)

    def loss_terms(self,train,solve=False):
        _,terms=super().loss_terms(train,solve=False)
        scale=2. if self.args.problem=='elliptic' else 1.
        if self.args.method=='vanilla':
            total=scale*(terms['pde']+terms['boundary']+terms['initial']+terms['observation'])
        elif self.args.method=='hpinn':
            # Multiplier values belong to the fixed training observation set.
            residual=self.model(train['obs'])-train['u_obs']
            lagrangian=(self.lambda_obs*residual).mean() if train is self.train else residual.new_zeros(())
            total=scale*(self.mu*(terms['pde']+terms['observation'])+terms['boundary']+terms['initial'])+lagrangian
        else:
            # MultiAdam notebooks use half-MSE in both PDEs.
            total=self.cfg.weight_pde*terms['pde']+self.cfg.weight_bc*terms['boundary']+self.cfg.weight_obs*terms['observation']
            if self.args.problem=='parabolic':total+=self.cfg.weight_ic*terms['initial']
        return total,terms

    def _step(self,timing):
        if self.args.method=='hpinn' and 0<self.epoch<400000 and self.epoch%self.round_steps==0:
            with timing.phase('al_multiplier_update'),torch.no_grad():
                previous_mu=self.mu;self.mu*=self.mu_growth
                residual=self.model(self.train['obs'])-self.train['u_obs']
                self.lambda_obs=(self.lambda_obs+2.*previous_mu*residual).detach()
                self.al_round_updates+=1
        if self.args.method!='multiadam':
            return super()._step(timing)
        with timing.phase('multiadam_forward'):
            total,terms=self.loss_terms(self.train)
            groups=[self.cfg.weight_pde*terms['pde'],self.cfg.weight_bc*terms['boundary'],self.cfg.weight_obs*terms['observation']]
            if self.args.problem=='parabolic':groups[1]=groups[1]+self.cfg.weight_ic*terms['initial']
        with timing.phase('multiadam_gradient_optimizer'):
            parameters=list(self.nn.parameters())
            gradients=torch.autograd.grad(groups[0],parameters,retain_graph=True,
                allow_unused=self.args.problem=='elliptic')
            if self.args.problem=='parabolic':
                self.optimizer.step(groups)
                self.coeff_optimizer.zero_grad(set_to_none=True)
                for parameter,gradient in zip(parameters,gradients):parameter.grad=gradient.detach()
                self.coeff_optimizer.step()
            else:
                gradients_u=self.optimizer.compute_grads(groups)
                self.coeff_optimizer.zero_grad(set_to_none=False)
                for parameter,gradient in zip(parameters,gradients):
                    parameter.grad=gradient.clone() if gradient is not None else torch.zeros_like(parameter)
                self.coeff_optimizer.step();self.optimizer.apply_grads(gradients_u)
        self.epoch+=1
        self.last_losses={'total':total.detach(),**{k:v.detach() for k,v in terms.items()}}

    def checkpoint(self,path):
        super().checkpoint(path)
        ck=torch.load(path,map_location='cpu',weights_only=False)
        ck['extended_state']={'representation_version':self.representation_version,
            'lambda_obs':self.lambda_obs.detach().cpu(),'mu':self.mu,'al_round_updates':self.al_round_updates}
        torch.save(ck,path)

    def load_checkpoint(self,path):
        super().load_checkpoint(path)
        ck=torch.load(path,map_location=self.device,weights_only=False)
        state=ck.get('extended_state')
        if not state or state.get('representation_version')!=self.representation_version:
            raise ValueError('Native source baseline checkpoint provenance missing or incompatible')
        self.lambda_obs=state['lambda_obs'].to(self.device);self.mu=state['mu']
        self.al_round_updates=state['al_round_updates']

    def protocol_metadata(self):
        layers=[(m.in_features,m.out_features) for m in self.nn.modules() if isinstance(m,torch.nn.Linear)]
        return {'representation_version':self.representation_version,'target_representation':'mlp',
            'algorithm_version':('elliptic_multiadam_full_divergence_v2' if self.args.method=='multiadam' and self.args.problem=='elliptic' else 'source_native_baselines_v1'),
            'native_basis_size':None,'native_basis_family':'neural_network',
            'target_mlp_layers':layers,'native_notebook':str(self.native_path.relative_to(ROOT)),
            'native_notebook_sha256':hashlib.sha256(self.native_path.read_bytes()).hexdigest(),
            'target_regularization':'none','algorithm':{'vanilla':'joint Adam, all unit loss weights',
                'hpinn':'augmented Lagrangian on observations with native PDE penalty schedule',
                'multiadam':'native three-group MultiAdam on state; separate Adam on target PDE gradient'}[self.args.method],
            'al_round_updates':self.al_round_updates if self.args.method=='hpinn' else None,
            'al_current_mu':self.mu if self.args.method=='hpinn' else None,
            'budget_extension_protocol':'Continue original learning rates; hPINN holds last scheduled mu/lambda after400000 updates',
            'training_update_unit':'one state optimizer update plus the associated target optimizer/multiplier work',
            'native_operator_behavior':('Corrected divergence: c is evaluated on the gradient-enabled PDE coordinates, including grad(c).grad(u) in -div(c grad(u))+c*u.'
                if self.args.method=='multiadam' and self.args.problem=='elliptic' else None),
            'sampling_noise_protocol':'Shared source benchmark sampler; observation noise generator seed+100000'}


class BPNSourceStepper(SourceStepper):
    def __init__(self,args):
        self.args=args;self.device=torch.device(args.device)
        self.core,self.source_path=load_core(args.problem)
        self.native,self.native_path=notebook_definitions(args.problem,'bpn')
        self.cfg=copy.deepcopy(self.native.CONFIG);self.cfg.seed=args.seed
        self.cfg.use_full_observation=args.n_observations is None
        self.cfg.n_obs=args.n_observations or 1024;self.cfg.ridge=args.alpha
        if hasattr(self.cfg,'noise_level'):self.cfg.noise_level=0.
        self.bpn=copy.deepcopy(self.native.BPN);self.bpn.alpha_c=args.alpha
        if self.bpn.polish_iters!=0:raise ValueError('Native BPN adapter requires supplied polish_iters=0')
        self.core.set_seed(args.seed);torch.set_default_dtype(torch.float32)
        self.data=self.core.make_problem_data(self.cfg,self.device)
        self.train,self.noise_sigma=make_source_training_data(self.core,self.cfg,self.data,self.device,args.seed,args.noise)
        if args.basis_family=='cosine' and args.problem!='elliptic':
            raise ValueError('The cosine target dictionary is supported only for Elliptic')
        basis_class=CosineTensorBasis if args.basis_family=='cosine' else self.native.SineTensorBasis
        self.basis=basis_class(getattr(args,'bpn_basis_size',5)).to(self.device)
        self.basis.eval()
        for parameter in self.basis.parameters():parameter.requires_grad_(False)
        self.model=self.native.MLP(self.cfg.hidden_dims_u).to(self.device)
        self.design=self.native.source_design(self.basis,self.train['pde']).detach()
        self.projector=self.core.RidgeProjector(self.design,self.cfg.ridge)
        generator=torch.Generator(device='cpu').manual_seed(args.seed+7)
        self.coeff=torch.nn.Parameter((self.bpn.c_init_scale*torch.randn(self.basis.output_dim,1,generator=generator)).to(self.device))
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=self.cfg.lr_u)
        self.coeff_optimizer=(torch.optim.Adam([self.coeff],lr=self.bpn.lr_c) if self.bpn.outer_optimizer=='adam'
                              else torch.optim.SGD([self.coeff],lr=self.bpn.lr_c))
        self.nn=None;self.nn_source=None;self.epoch=0;self.outer_updates=0;self.last_losses={}
        self.last_hypergradient_diagnostics={};self.initial_state_hash=state_hash(self.model)
        cls=self.core.EllipticVPConfig if args.problem=='elliptic' else self.core.VPConfig
        validation_cfg=cls(seed=1701,epochs=400000,use_full_observation=True)
        self.validation=self.core.build_training_sets(validation_cfg,self.data,self.device)
        self.representation_version='source_native_baselines_v1'

    def _step(self,timing):
        if self.epoch>=self.bpn.warmup_epochs and (self.epoch-self.bpn.warmup_epochs)%self.bpn.finetune_epochs==0:
            with timing.phase('bpn_hypergradient_coefficient_update'):
                hyper,diagnostics=self.native.hypergradient(self.model,self.train,self.design,self.coeff,self.cfg,self.bpn)
                self.coeff_optimizer.zero_grad(set_to_none=True);self.coeff.grad=hyper.clone()
                if self.cfg.grad_clip_source is not None:
                    torch.nn.utils.clip_grad_norm_([self.coeff],self.cfg.grad_clip_source)
                self.coeff_optimizer.step();self.outer_updates+=1
                self.last_hypergradient_diagnostics=diagnostics
        with timing.phase('bpn_inner_state_update'):
            self.optimizer.zero_grad(set_to_none=True)
            energy,parts=self.native.inner_objective(self.model,self.train,self.design,self.coeff.detach(),self.cfg,self.bpn.inner_tikhonov)
            energy.backward()
            if self.cfg.grad_clip_u is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),self.cfg.grad_clip_u)
            self.optimizer.step()
        self.epoch+=1
        self.last_losses={'total':energy.detach(),'pde':parts['pde'].detach(),'boundary':parts['bc'].detach()}

    def checkpoint(self,path):
        super().checkpoint(path)
        ck=torch.load(path,map_location='cpu',weights_only=False)
        ck['extended_state']={'representation_version':self.representation_version,'outer_updates':self.outer_updates,
            'bpn_config':asdict(self.bpn),'native_basis_size':self.basis.max_mode,
            'last_hypergradient_diagnostics':self.last_hypergradient_diagnostics}
        torch.save(ck,path)

    def load_checkpoint(self,path):
        ck=torch.load(path,map_location=self.device,weights_only=False)
        ext=ck.get('extended_state',{})
        if (ext.get('representation_version')!=self.representation_version or ext.get('native_basis_size')!=self.basis.max_mode
                or ext.get('bpn_config')!=asdict(self.bpn)):
            raise ValueError('BPN checkpoint algorithm/basis configuration differs')
        super().load_checkpoint(path)
        self.outer_updates=ext['outer_updates'];self.last_hypergradient_diagnostics=ext['last_hypergradient_diagnostics']

    def protocol_metadata(self):
        metadata={'representation_version':self.representation_version,'target_representation':'fixed_sine_basis',
            'algorithm_version':'source_native_baselines_v1',
            'native_basis_size':self.basis.max_mode,'native_basis_family':'sine','native_basis_dimension':self.basis.output_dim,
            'native_notebook':str(self.native_path.relative_to(ROOT)),
            'native_notebook_sha256':hashlib.sha256(self.native_path.read_bytes()).hexdigest(),
            'bpn_config':asdict(self.bpn),'bpn_outer_updates':self.outer_updates,
            'bpn_warmup_state_updates':min(self.epoch,self.bpn.warmup_epochs),
            'bpn_inner_state_updates':max(0,self.epoch-self.bpn.warmup_epochs),
            'bpn_original_outer_updates':7900,'target_regularization':'0.5*alpha_c*sum(c**2) in outer objective',
            'algorithm':'Original notebook bilevel hypergradient with Broyden Hessian-vector solves; Adam inner and outer updates',
            'last_hypergradient_diagnostics':self.last_hypergradient_diagnostics,
            'training_update_unit':'one inner state Adam update; associated outer hypergradient and coefficient update charged before each native50-update block',
            'budget_extension_protocol':'Continue native50-inner-update outer cycles and original learning rates beyond400000 state updates',
            'sampling_noise_protocol':'Shared source benchmark sampler; observation noise generator seed+100000',
            'native_basis_caveat':'Both supplied BPN notebooks use5 modes/axis; elliptic VP default48 is a different dictionary'}
        if self.args.basis_family=='cosine':
            metadata.update(cosine_metadata(self.basis.max_mode))
            metadata['native_basis_caveat']='BPN retains 5 modes per axis; VP/Basis/VarPro-F1 retain 48. Only sine to cosine changes.'
        return metadata


def make_extended_stepper(args):
    return BPNSourceStepper(args) if args.method=='bpn' else NeuralSourceStepper(args)
