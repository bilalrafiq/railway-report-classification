"""Two-stream adaptation of Gu and Budhkar's published modality attention.

Fusion equations follow Table 1 of DOI 10.18653/v1/2021.maiworkshop-1.10.
Reference code: georgian-io/Multimodal-Toolkit, commit
a9df7291491b9fbcfd2c578eab73390a15868f75 (Apache-2.0).

This is an adaptation, not the full toolkit: it uses the existing 128-D text
and structured encoders, projects both to 256 dimensions, and retains the
existing 256-D LayerNorm and classifier. Raw categorical/numerical streams are
combined by the existing structured encoder. No toolkit package is installed.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
MODES = ("published_attention",)
HEAD_SEED_OFFSET = 2000000


def need(value, message):
    if not value:
        raise ValueError(message)


def helpers():
    path = HERE / "ablation_model.py"
    spec = importlib.util.spec_from_file_location("_published_attention_rng_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def shared_sha256(model, torch):
    """Hash common modules, excluding every fusion child except LayerNorm."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith("fusion.") and not name.startswith("fusion.norm."):
            continue
        need(tensor.device.type == "cpu", "Common-state hash requires CPU tensors")
        array = tensor.detach().contiguous().numpy()
        digest.update(name.encode() + b"\0")
        digest.update(str(tensor.dtype).encode() + b"\0")
        digest.update(json.dumps(list(tensor.shape)).encode() + b"\0")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def make_attention(torch):
    class ModalityAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Matrix orientation and Glorot framing match the reference code.
            self.weight_text = torch.nn.Parameter(torch.empty(128, 256))
            self.weight_structured = torch.nn.Parameter(torch.empty(128, 256))
            self.weight_attention = torch.nn.Parameter(torch.empty(1, 512))
            for value in (self.weight_text, self.weight_structured, self.weight_attention):
                bound = math.sqrt(6.0 / (value.size(-2) + value.size(-1)))
                torch.nn.init.uniform_(value, -bound, bound)

        def forward(self, text, structured, return_attention=False):
            need(text.ndim == structured.ndim == 2 and text.shape == structured.shape
                 and text.shape[1] == 128, "Attention inputs must be paired [batch,128] vectors")
            t = torch.mm(text, self.weight_text)
            s = torch.mm(structured, self.weight_structured)
            et = (torch.cat([t, t], -1) * self.weight_attention).sum(-1)
            es = (torch.cat([t, s], -1) * self.weight_attention).sum(-1)
            logits = torch.nn.functional.leaky_relu(torch.stack([et, es], -1), negative_slope=.02)
            alpha = torch.softmax(logits, dim=-1)
            output = (alpha.unsqueeze(-1) * torch.stack([t, s], dim=1)).sum(dim=1)
            return (output, alpha) if return_attention else output
    return ModalityAttention()


def freeze_for_mode(model, mode):
    need(mode in MODES, "Unknown published comparator condition")
    for name, parameter in model.fusion.named_parameters():
        parameter.requires_grad = name.startswith("norm.") or name.startswith("published_attention.")
    for name, parameter in model.plm.named_parameters():
        expected = any("encoder.layer.{}.".format(i) in name for i in (10, 11))
        need(parameter.requires_grad == expected, "Unexpected backbone freezing: " + name)


def build_model(ctx, seed, mode):
    need(mode in MODES and type(seed) is int, "Invalid comparator seed/mode")
    torch, np, h = ctx.torch, ctx.np, helpers()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=.1, TRANSFORMER_LAYERS=2,
                          PLM_PATH=str(ctx.plm), GATE_BIAS=-3.0)
    p = ctx.m.profiler
    model = ctx.model_module.RailwayDualExpertModel(len(p.NUM),
        {key: len(ctx.processor["maps"][key]) for key in p.CAT}, cfg)
    need("model_zoo" in sys.modules and Path(sys.modules["model_zoo"].__file__).resolve()
         == (ctx.original / "model_zoo.py").resolve(), "Unexpected model_zoo import")
    legacy = p.initial_state_sha256(model, torch)
    need(legacy == h.state_sha256(model, torch), "Legacy initializer hash framing differs")
    common = shared_sha256(model, torch)
    before = h.rng_sha256(h.capture_global_rng(torch, np))
    with h.isolated_global_rng(torch, np):
        torch.manual_seed(HEAD_SEED_OFFSET + seed)
        model.fusion.published_attention = make_attention(torch)
    after = h.rng_sha256(h.capture_global_rng(torch, np))
    need(before == after and common == shared_sha256(model, torch), "Comparator changed common initialization or RNG")
    freeze_for_mode(model, mode)
    receipt = {"seed":seed,"mode":mode,"full_fresh_legacy_model_state_sha256":legacy,
        "shared_parameters_sha256":common,"shared_parameter_hash_definition":"All common modules including fusion.norm; exclude every other fusion child",
        "full_ablation_initial_state_sha256":h.state_sha256(model, torch),
        "rng_before_gate_customization_sha256":before,"rng_after_gate_customization_sha256":after,
        "gate_customization_preserves_all_global_rngs":True,
        "legacy_vector_gate_retained_but_frozen_and_unused":True,
        "legacy_cross_attention_and_projected_delta_retained_but_frozen_and_unused":True,
        "head_initialization":{"isolated_torch_seed":HEAD_SEED_OFFSET+seed,"distribution":"Glorot uniform, matching reference matrix framing",
            "text_projection_shape":[128,256],"structured_projection_shape":[128,256],"attention_vector_shape":[1,512],"negative_slope":.02},
        "active_parameter_names":[n for n,v in model.named_parameters() if v.requires_grad],
        "optimizer_parameters":sum(v.numel() for v in model.parameters() if v.requires_grad),
        "total_stored_parameters_including_inactive_gate":sum(v.numel() for v in model.parameters()),
        "adaptation":"Published modality attention with existing learned text/structured encoders and existing LayerNorm/classifier; not full toolkit reproduction"}
    return model.to(ctx.device), receipt


def forward_for_mode(model, mode, nums, cats, input_ids, mask, torch):
    need(mode in MODES, "Unknown comparator forward condition")
    hidden = model.text_adapter(model.plm(input_ids=input_ids, attention_mask=mask).last_hidden_state)
    vt = hidden[:, 0]
    vs = model.struct_expert(nums, cats)
    fused = model.fusion.published_attention(vt, vs)
    return model.classifier(model.fusion.norm(fused))


def runtime_self_test(ctx, out):
    """Mandatory tiny operator, gradient and initialization checks; no real data."""
    torch, np, h, nn = ctx.torch, ctx.np, helpers(), ctx.torch.nn
    saved_zoo = sys.modules.get("model_zoo")
    class TinyPLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(32,16);self.encoder=nn.Module()
            self.encoder.layer=nn.ModuleList([nn.Linear(16,16) for _ in range(12)])
            self.projection=nn.Linear(16,768);self.dropout=nn.Dropout(.1)
            for name,value in self.named_parameters():
                value.requires_grad=any("encoder.layer.{}.".format(i) in name for i in (10,11))
        def forward(self,input_ids,attention_mask):
            x=self.embedding(input_ids)
            for layer in self.encoder.layer:x=torch.tanh(layer(x))
            return SimpleNamespace(last_hidden_state=self.projection(self.dropout(x)))
    class TinyStructured(nn.Module):
        def __init__(self):
            super().__init__();self.linear=nn.Linear(4,128)
        def forward(self,nums,cats):return self.linear(nums)
    class TinyLegacy(nn.Module):
        def __init__(self,num_count,cat_sizes,cfg):
            super().__init__()
            sys.modules["model_zoo"]=SimpleNamespace(__file__=str(ctx.original/"model_zoo.py"))
            self.struct_expert=TinyStructured();self.plm=TinyPLM();self.text_adapter=nn.Linear(768,128)
            self.fusion=nn.Module();self.fusion.s2t_attn=nn.MultiheadAttention(128,8,batch_first=True)
            self.fusion.proj_delta=nn.Linear(128,256)
            self.fusion.vector_gate=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,256),nn.Sigmoid())
            nn.init.zeros_(self.fusion.proj_delta.weight);nn.init.zeros_(self.fusion.proj_delta.bias)
            nn.init.constant_(self.fusion.vector_gate[2].bias,-3)
            self.fusion.norm=nn.LayerNorm(256)
            self.classifier=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,3))
    tiny=SimpleNamespace(torch=torch,np=np,device=ctx.device,m=ctx.m,original=ctx.original,plm=ctx.plm,
        processor={"maps":{key:{"unknown":0} for key in ctx.m.profiler.CAT}},model_module=SimpleNamespace(RailwayDualExpertModel=TinyLegacy))
    checks={}
    try:
        with h.isolated_global_rng(torch,np):
            first,r1=build_model(tiny,65,"published_attention")
            second,r2=build_model(tiny,65,"published_attention")
            checks["repeat_factory_initialization_identical"]=(r1==r2)
            checks["head_customization_preserves_rng"]=(r1["rng_before_gate_customization_sha256"]==r1["rng_after_gate_customization_sha256"])
            inactive=[v for n,v in first.fusion.named_parameters() if not n.startswith(("norm.","published_attention."))]
            checks["all_legacy_fusion_branches_frozen"]=all(not v.requires_grad for v in inactive)
            head=first.fusion.published_attention
            t=torch.randn(4,128,device=ctx.device);s=torch.randn_like(t)
            with torch.no_grad():
                output,alpha=head(t,s,True)
                ut=t@head.weight_text;us=s@head.weight_structured
                scores=torch.stack([(torch.cat([ut,ut],-1)*head.weight_attention).sum(-1),
                                    (torch.cat([ut,us],-1)*head.weight_attention).sum(-1)],-1)
                scores=torch.where(scores>=0,scores,.02*scores)
                exp=(scores-scores.max(dim=1,keepdim=True).values).exp()
                expected_alpha=exp/exp.sum(dim=1,keepdim=True)
                expected=expected_alpha[:,:1]*ut+expected_alpha[:,1:]*us
                checks["independent_attention_equation"]=bool(torch.allclose(output,expected,atol=1e-6,rtol=1e-5))
                checks["attention_normalization"]=bool(torch.isfinite(alpha).all() and (alpha>=0).all() and torch.allclose(alpha.sum(1),torch.ones(4,device=ctx.device)))
                head.weight_attention.zero_()
                uniform,weights=head(t,s,True)
                checks["zero_attention_vector_uniform_weights"]=bool(torch.equal(weights,torch.full_like(weights,.5)))
                checks["uniform_attention_is_mean_of_projected_streams"]=bool(torch.allclose(uniform,.5*(ut+us),atol=1e-6,rtol=1e-5))
                head.weight_text.zero_();head.weight_structured.zero_()
                checks["zero_projections_zero_fused_output"]=bool(torch.count_nonzero(head(t,s))==0)
            del first,second,head
            model,receipt=build_model(tiny,66,"published_attention")
            nums=torch.randn(3,4,device=ctx.device);cats=torch.zeros(3,1,dtype=torch.long,device=ctx.device)
            ids=torch.randint(0,32,(3,7),device=ctx.device);mask=torch.ones_like(ids);mask[:,-1]=0
            optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-4,weight_decay=.01)
            model.train();optimizer.zero_grad(set_to_none=True)
            logits=forward_for_mode(model,"published_attention",nums,cats,ids,mask,torch)
            loss=torch.nn.functional.cross_entropy(logits,torch.tensor([0,1,2],device=ctx.device));loss.backward()
            checks["active_gradient_presence"]=all(v.grad is not None and bool(torch.isfinite(v.grad).all()) for v in model.parameters() if v.requires_grad)
            checks["new_head_receives_gradient"]=all(bool(v.grad.abs().sum()>0) for v in model.fusion.published_attention.parameters())
            checks["inactive_legacy_fusion_has_no_gradient"]=all(v.grad is None for n,v in model.fusion.named_parameters() if not n.startswith(("norm.","published_attention.")))
            optimizer.step()
            checks["finite_loss_and_logits"]=bool(torch.isfinite(loss) and torch.isfinite(logits).all())
            need(all(checks.values()),"Published attention runtime test failed: "+str(checks))
    finally:
        if saved_zoo is None:sys.modules.pop("model_zoo",None)
        else:sys.modules["model_zoo"]=saved_zoo
    result={"status":"PUBLISHED_ATTENTION_RUNTIME_SELF_TEST_PASSED","passed":all(checks.values()),"checks":checks,
        "device":str(ctx.device),"scope":"Tiny synthetic architecture and fusion operator only; no real narratives, backbone weights, validation scoring or full training"}
    ctx.m.support.atomic_json(Path(out)/"model_runtime_self_test.json",result)
    if torch.cuda.is_available():torch.cuda.empty_cache()
    print("PUBLISHED ATTENTION RUNTIME SELF-TEST PASSED: equations, initialization, RNG, gradient activity.",flush=True)
    return result
