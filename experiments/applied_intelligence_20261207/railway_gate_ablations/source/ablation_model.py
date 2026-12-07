"""Fresh VCF ablations with matched common initialization and preserved RNGs.

Torch is supplied by the guarded runner; importing this module loads no model.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

MODES = ("ungated", "scalar")
SCALAR_INITIALIZATION_SEED_OFFSET = 1000000


def need(value, message):
    if not value:
        raise ValueError(message)


def state_sha256(model, torch, shared_only=False):
    """Same state framing as the accepted profiler; requires fresh CPU tensors."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if shared_only and (name.startswith("fusion.vector_gate.") or name.startswith("fusion.scalar_gate.")):
            continue
        need(tensor.device.type == "cpu", "Initialization hash requires CPU tensors")
        need(not tensor.is_floating_point() or tensor.dtype == torch.float32, "Expected FP32 initial state")
        array = tensor.detach().contiguous().numpy()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(str(tensor.dtype).encode("ascii") + b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode("ascii") + b"\0")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def capture_global_rng(torch, np):
    numpy_state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": (numpy_state[0], numpy_state[1].copy(), numpy_state[2], numpy_state[3], numpy_state[4]),
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": [value.clone() for value in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []}


def restore_global_rng(value, torch, np):
    if value["torch_cuda"]:
        torch.cuda.set_rng_state_all(value["torch_cuda"])
    torch.set_rng_state(value["torch_cpu"])
    np.random.set_state(value["numpy"])
    random.setstate(value["python"])


def rng_sha256(value):
    numpy_state = value["numpy"]
    digest = hashlib.sha256()
    digest.update(json.dumps({"python": value["python"],
        "numpy": [numpy_state[0], numpy_state[1].tolist(), int(numpy_state[2]), int(numpy_state[3]), float(numpy_state[4])]},
        sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for tensor in [value["torch_cpu"]] + value["torch_cuda"]:
        digest.update(tensor.cpu().numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def isolated_global_rng(torch, np):
    before = capture_global_rng(torch, np)
    try:
        yield before
    finally:
        restore_global_rng(before, torch, np)
        need(rng_sha256(capture_global_rng(torch, np)) == rng_sha256(before), "Global RNG restoration failed")


def freeze_for_mode(model, mode):
    need(mode in MODES, "Unknown ablation mode")
    # Common modules keep the exact constructor's backbone policy. Only the
    # legacy vector gate is disabled in both new ablations.
    for parameter in model.fusion.vector_gate.parameters():
        parameter.requires_grad = False
    for name, parameter in model.plm.named_parameters():
        should_train = any("encoder.layer.{}.".format(i) in name for i in (10, 11))
        need(parameter.requires_grad == should_train, "Unexpected backbone freezing: " + name)
    if mode == "scalar":
        need(hasattr(model.fusion, "scalar_gate"), "Missing scalar gate")
        for parameter in model.fusion.scalar_gate.parameters():
            need(parameter.requires_grad, "Scalar gate unexpectedly frozen")


def build_model(ctx, seed, mode):
    """Return (fresh model on ctx.device, deterministic initialization receipt)."""
    need(mode in MODES and type(seed) is int, "Invalid model seed or condition")
    torch, np = ctx.torch, ctx.np
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=.1, TRANSFORMER_LAYERS=2,
                          PLM_PATH=str(ctx.plm), GATE_BIAS=-3.0)
    profiler = ctx.m.profiler
    model = ctx.model_module.RailwayDualExpertModel(len(profiler.NUM),
        {key: len(ctx.processor["maps"][key]) for key in profiler.CAT}, cfg)
    need("model_zoo" in sys.modules
         and Path(sys.modules["model_zoo"].__file__).resolve() == (ctx.original / "model_zoo.py").resolve(),
         "Unexpected model_zoo import")
    legacy_hash = profiler.initial_state_sha256(model, torch)
    need(legacy_hash == state_sha256(model, torch), "Legacy fingerprint framing differs")
    common_hash = state_sha256(model, torch, shared_only=True)
    rng_before = rng_sha256(capture_global_rng(torch, np))
    if mode == "scalar":
        with isolated_global_rng(torch, np):
            # Allocate only after the entire accepted legacy model exists. The
            # common classifier/backbone initialization therefore cannot shift.
            torch.manual_seed(SCALAR_INITIALIZATION_SEED_OFFSET + seed)
            model.fusion.scalar_gate = torch.nn.Sequential(
                torch.nn.Linear(256, 128), torch.nn.GELU(),
                torch.nn.Linear(128, 1), torch.nn.Sigmoid())
            with torch.no_grad():
                model.fusion.scalar_gate[0].weight.copy_(model.fusion.vector_gate[0].weight)
                model.fusion.scalar_gate[0].bias.copy_(model.fusion.vector_gate[0].bias)
                model.fusion.scalar_gate[2].bias.fill_(-3.0)
    rng_after = rng_sha256(capture_global_rng(torch, np))
    need(rng_before == rng_after, "Gate construction changed the training RNG streams")
    need(state_sha256(model, torch, shared_only=True) == common_hash, "Common initialization changed")
    need(bool(torch.count_nonzero(model.fusion.proj_delta.weight) == 0)
         and bool(torch.count_nonzero(model.fusion.proj_delta.bias) == 0), "Correction is not zero-initialized")
    freeze_for_mode(model, mode)
    receipt = {"seed": seed, "mode": mode,
        "full_fresh_legacy_model_state_sha256": legacy_hash,
        "shared_parameters_sha256": common_hash,
        "full_ablation_initial_state_sha256": state_sha256(model, torch),
        "rng_before_gate_customization_sha256": rng_before,
        "rng_after_gate_customization_sha256": rng_after,
        "gate_customization_preserves_all_global_rngs": True,
        "legacy_vector_gate_retained_but_frozen_and_unused": True,
        "correction_zero_initialized": True,
        "scalar_initialization": None if mode == "ungated" else {
            "first_layer": "copy accepted fresh vector-gate first layer",
            "output_layer": "PyTorch Linear(128,1) default weight initialization, bias fixed to -3",
            "isolated_torch_seed": SCALAR_INITIALIZATION_SEED_OFFSET + seed,
            "all_global_rngs_restored_after_creation": True},
        "active_parameter_names": [name for name, parameter in model.named_parameters() if parameter.requires_grad],
        "optimizer_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "total_stored_parameters_including_inactive_gate": sum(parameter.numel() for parameter in model.parameters())}
    return model.to(ctx.device), receipt


def forward_for_mode(model, mode, nums, cats, input_ids, mask, torch):
    need(mode in MODES, "Unknown forward condition")
    # Order is deliberately PLM -> text adapter -> structured expert, matching
    # the archived trainer/profiler rather than RailwayDualExpertModel.forward.
    hidden = model.text_adapter(model.plm(input_ids=input_ids, attention_mask=mask).last_hidden_state)
    vt = hidden[:, 0]
    vs = model.struct_expert(nums, cats)
    anchor = torch.cat([vs, vt], -1)
    interaction, unused_attention = model.fusion.s2t_attn(vs.unsqueeze(1), hidden, hidden,
        key_padding_mask=None if mask is None else ~mask.bool())
    delta = model.fusion.proj_delta(interaction.squeeze(1))
    if mode == "ungated":
        corrected = anchor + delta
    else:
        gate = model.fusion.scalar_gate(anchor)
        need(gate.ndim == 2 and gate.shape == (anchor.shape[0], 1), "Scalar gate must have shape [batch,1]")
        corrected = anchor + gate * delta
    return model.classifier(model.fusion.norm(corrected))


def runtime_self_test(ctx, out):
    """Mandatory tiny-architecture algebra/gradient/RNG checks; no real data."""
    torch, np = ctx.torch, ctx.np
    nn = torch.nn
    saved_zoo = sys.modules.get("model_zoo")
    class TinyPLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(32, 16)
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList([nn.Linear(16,16) for _ in range(12)])
            self.projection = nn.Linear(16,768)
            self.dropout = nn.Dropout(.1)
            for name, parameter in self.named_parameters():
                parameter.requires_grad = any("encoder.layer.{}.".format(i) in name for i in (10,11))
        def forward(self, input_ids, attention_mask):
            hidden = self.embedding(input_ids)
            for layer in self.encoder.layer:
                hidden = torch.tanh(layer(hidden))
            return SimpleNamespace(last_hidden_state=self.projection(self.dropout(hidden)))
    class TinyStructured(nn.Module):
        def __init__(self):
            super().__init__(); self.linear=nn.Linear(4,128)
        def forward(self, nums, cats):
            return self.linear(nums)
    class TinyLegacy(nn.Module):
        def __init__(self, num_count, cat_sizes, cfg):
            super().__init__()
            sys.modules["model_zoo"] = SimpleNamespace(__file__=str(ctx.original/"model_zoo.py"))
            self.struct_expert=TinyStructured(); self.plm=TinyPLM(); self.text_adapter=nn.Linear(768,128)
            self.fusion=nn.Module()
            self.fusion.s2t_attn=nn.MultiheadAttention(128,8,batch_first=True)
            self.fusion.proj_delta=nn.Linear(128,256)
            self.fusion.vector_gate=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,256),nn.Sigmoid())
            nn.init.constant_(self.fusion.vector_gate[2].bias,-3)
            nn.init.zeros_(self.fusion.proj_delta.weight); nn.init.zeros_(self.fusion.proj_delta.bias)
            self.fusion.norm=nn.LayerNorm(256)
            self.classifier=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,3))
    tiny=SimpleNamespace(torch=torch,np=np,device=ctx.device,m=ctx.m,original=ctx.original,plm=ctx.plm,
        processor={"maps":{key:{"unknown":0} for key in ctx.m.profiler.CAT}},
        model_module=SimpleNamespace(RailwayDualExpertModel=TinyLegacy))
    checks={}
    try:
        with isolated_global_rng(torch,np):
            ungated,u_receipt=build_model(tiny,65,"ungated")
            u_rng=rng_sha256(capture_global_rng(torch,np))
            scalar,s_receipt=build_model(tiny,65,"scalar")
            checks["same_legacy_initialization"]=(u_receipt["full_fresh_legacy_model_state_sha256"] == s_receipt["full_fresh_legacy_model_state_sha256"])
            checks["same_shared_initialization"]=(u_receipt["shared_parameters_sha256"] == s_receipt["shared_parameters_sha256"])
            checks["same_training_rng_after_factory"]=(u_rng == rng_sha256(capture_global_rng(torch,np)))
            checks["scalar_customization_preserves_rng"]=(s_receipt["rng_before_gate_customization_sha256"] == s_receipt["rng_after_gate_customization_sha256"])
            checks["legacy_gate_frozen"] = all(not p.requires_grad for model in (ungated,scalar) for p in model.fusion.vector_gate.parameters())
            nums=torch.randn(3,4,device=ctx.device); cats=torch.zeros(3,1,dtype=torch.long,device=ctx.device)
            ids=torch.randint(0,32,(3,7),device=ctx.device); mask=torch.ones_like(ids)
            mask[:,-1]=0
            ungated.eval(); scalar.eval()
            with torch.no_grad():
                u=forward_for_mode(ungated,"ungated",nums,cats,ids,mask,torch)
                s=forward_for_mode(scalar,"scalar",nums,cats,ids,mask,torch)
                checks["zero_delta_same_initial_function"] = bool(torch.allclose(u,s,atol=1e-6,rtol=1e-5))
                hidden=ungated.text_adapter(ungated.plm(input_ids=ids,attention_mask=mask).last_hidden_state)
                vs=ungated.struct_expert(nums,cats); anchor=torch.cat([vs,hidden[:,0]],-1)
                increment=ungated.fusion.proj_delta(ungated.fusion.s2t_attn(vs.unsqueeze(1),hidden,hidden,key_padding_mask=~mask.bool())[0].squeeze(1))
                legacy=ungated.classifier(ungated.fusion.norm(anchor+ungated.fusion.vector_gate(anchor)*increment))
                checks["zero_delta_matches_legacy_gated_formula"] = bool(torch.allclose(u,legacy,atol=1e-6,rtol=1e-5))
                for model in (ungated,scalar):
                    weight=model.fusion.proj_delta.weight
                    weight.copy_(torch.arange(weight.numel(),device=ctx.device,dtype=weight.dtype).reshape_as(weight)/weight.numel()*.01-.005)
                    model.fusion.proj_delta.bias.copy_(torch.linspace(-.03,.03,256,device=ctx.device))
                scalar.fusion.scalar_gate[2].weight.zero_(); scalar.fusion.scalar_gate[2].bias.zero_()
                for model,mode in ((ungated,"ungated"),(scalar,"scalar")):
                    hidden=model.text_adapter(model.plm(input_ids=ids,attention_mask=mask).last_hidden_state)
                    vs=model.struct_expert(nums,cats); anchor=torch.cat([vs,hidden[:,0]],-1)
                    increment=model.fusion.proj_delta(model.fusion.s2t_attn(vs.unsqueeze(1),hidden,hidden,key_padding_mask=~mask.bool())[0].squeeze(1))
                    zero=model.classifier(model.fusion.norm(anchor))
                    half=model.classifier(model.fusion.norm(anchor+.5*increment))
                    full=model.classifier(model.fusion.norm(anchor+increment))
                    checks[mode+"_nonzero_correction_test_is_identifiable"] = bool((increment.std(dim=-1)>1e-5).all()) and not torch.allclose(zero,half,atol=1e-6,rtol=1e-5) and not torch.allclose(half,full,atol=1e-6,rtol=1e-5)
                    correction=increment if mode=="ungated" else .5*increment
                    expected=model.classifier(model.fusion.norm(anchor+correction))
                    observed=forward_for_mode(model,mode,nums,cats,ids,mask,torch)
                    checks[mode+"_equation"] = bool(torch.allclose(observed,expected,atol=1e-6,rtol=1e-5))
                gate=scalar.fusion.scalar_gate(anchor)
                checks["scalar_gate_is_one_value_per_case"] = gate.shape==(3,1) and bool(torch.equal(gate,torch.full_like(gate,.5)))
            del ungated,scalar
            for mode in MODES:
                model,receipt=build_model(tiny,66,mode)
                optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.01)
                optimizer_ids={id(p) for group in optimizer.param_groups for p in group["params"]}
                checks[mode+"_inactive_gate_absent_from_optimizer"] = all(id(p) not in optimizer_ids for p in model.fusion.vector_gate.parameters())
                labels=torch.tensor([0,1,2],device=ctx.device)
                for step in range(2):
                    model.train(); optimizer.zero_grad(set_to_none=True)
                    logits=forward_for_mode(model,mode,nums,cats,ids,mask,torch)
                    loss=torch.nn.functional.cross_entropy(logits,labels); loss.backward()
                    need(bool(torch.isfinite(loss)),"Nonfinite model runtime-test loss")
                    if step==0 and mode=="scalar":
                        checks["zero_delta_scalar_gradients_present_but_zero"] = all(p.grad is not None and bool(torch.count_nonzero(p.grad)==0) for p in model.fusion.scalar_gate.parameters())
                    optimizer.step()
                checks[mode+"_active_gradient_presence"] = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad)
                checks[mode+"_inactive_gate_has_no_gradient"] = all(p.grad is None for p in model.fusion.vector_gate.parameters())
                checks[mode+"_correction_learns_from_zero"] = bool(torch.count_nonzero(model.fusion.proj_delta.weight)>0)
                if mode=="scalar":
                    checks["scalar_gate_receives_nonzero_gradient_after_delta_update"] = bool(model.fusion.scalar_gate[2].weight.grad.abs().sum()>0)
                del model,optimizer,logits,loss
            need(all(checks.values()),"Model runtime self-test failed: "+str(checks))
    finally:
        if saved_zoo is None:
            sys.modules.pop("model_zoo",None)
        else:
            sys.modules["model_zoo"]=saved_zoo
    result={"status":"ABLATION_MODEL_RUNTIME_SELF_TEST_PASSED","checks":checks,"passed":all(checks.values()),
            "device":str(ctx.device),"scope":"Tiny synthetic architecture only; no backbone weights, real narratives, validation scoring or full training."}
    ctx.m.support.atomic_json(Path(out)/"model_runtime_self_test.json",result)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("ABLATION MODEL RUNTIME SELF-TEST PASSED: initialization, RNG, equations, scalar broadcasting, active gradients.",flush=True)
    return result
