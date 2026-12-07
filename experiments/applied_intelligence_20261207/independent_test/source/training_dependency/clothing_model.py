"""Fresh binary text/tabular models for the frozen independent clothing task.

The original three-output constructor is retained as a pinned dependency.  A
new two-output final layer is added after construction using an isolated seed,
so the six modes share exactly the same common initialization.  No trained
railway checkpoint is loaded.  Torch and NumPy are supplied by the runner.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
MODES = ("text", "concat", "gated", "ungated", "scalar", "published_attention")
CATEGORICAL = ("Division Name", "Department Name", "Class Name")
BINARY_HEAD_SEED_OFFSET = 3000000
SCALAR_SEED_OFFSET = 1000000
ATTENTION_SEED_OFFSET = 2000000


def need(value, message):
    if not value:
        raise ValueError(message)


def _load(name, relative):
    path = HERE / relative
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def helpers():
    return _load("_clothing_rng_helpers", "dependencies/ablation_model.py")


def state_sha256(model, torch):
    return helpers().state_sha256(model, torch)


def shared_sha256(model, torch):
    """Hash common modules; retain fusion.norm, exclude other fusion children."""
    value = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name.startswith("fusion.") and not name.startswith("fusion.norm."):
            continue
        need(tensor.device.type == "cpu", "Fresh common-state hashing requires CPU tensors")
        array = tensor.detach().contiguous().numpy()
        value.update(name.encode("utf-8") + b"\0")
        value.update(str(tensor.dtype).encode("ascii") + b"\0")
        value.update(json.dumps(list(tensor.shape)).encode("ascii") + b"\0")
        value.update(memoryview(array).cast("B"))
    return value.hexdigest()


def category_sizes(processor):
    entries = processor["categorical"]
    need(isinstance(entries, list) and [x["field"] for x in entries] == list(CATEGORICAL),
         "The independent task requires its frozen ordered three-category processor")
    need(processor["numeric"]["field"] == "Age" and processor["output_classes"] == 2,
         "The independent task requires Age and a binary output")
    sizes = {}
    for entry in entries:
        count = entry["embedding_size"]
        need(type(count) is int and count >= 2
             and entry["unknown_id"] == 0 and entry["missing_id"] == 1,
             "Categorical unknown/missing allocation differs")
        # The pinned FeatureTokenizer constructor adds one itself.  Passing
        # count-1 creates exactly IDs 0..count-1, without an unintended spare ID.
        sizes[entry["field"]] = count - 1
    return sizes


def freeze_for_mode(model, mode):
    need(mode in MODES, "Unknown independent-task mode")
    for name, parameter in model.fusion.named_parameters():
        if mode == "gated":
            active = not name.startswith(("scalar_gate.", "published_attention."))
        elif mode == "ungated":
            active = name.startswith(("norm.", "s2t_attn.", "proj_delta."))
        elif mode == "scalar":
            active = name.startswith(("norm.", "s2t_attn.", "proj_delta.", "scalar_gate."))
        elif mode == "published_attention":
            active = name.startswith(("norm.", "published_attention."))
        else:
            active = name.startswith("norm.")
        parameter.requires_grad = active
    for parameter in model.struct_expert.parameters():
        parameter.requires_grad = mode != "text"
    for name, parameter in model.plm.named_parameters():
        expected = any("encoder.layer.{}.".format(i) in name for i in (10, 11))
        need(parameter.requires_grad == expected, "Unexpected backbone freezing: " + name)
    need(model.classifier[-1].in_features == 128 and model.classifier[-1].out_features == 2,
         "Classifier is not the fresh two-output head")


def build_model(ctx, seed, mode):
    """Return a fresh device model and a JSON-safe deterministic receipt."""
    need(type(seed) is int and seed in (65, 66, 67, 68, 69) and mode in MODES,
         "Unknown prespecified fit")
    torch, np, h = ctx.torch, ctx.np, helpers()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = SimpleNamespace(D_MODEL=128, STRUCT_DROPOUT=.1, TRANSFORMER_LAYERS=2,
                          PLM_PATH=str(ctx.backbone), GATE_BIAS=-3.0)
    model = ctx.model_module.RailwayDualExpertModel(1, category_sizes(ctx.processor), cfg)
    need("model_zoo" in sys.modules and Path(sys.modules["model_zoo"].__file__).resolve()
         == (ctx.original / "model_zoo.py").resolve(), "Unexpected model_zoo import")
    legacy_hash = h.state_sha256(model, torch)
    before_binary = h.rng_sha256(h.capture_global_rng(torch, np))
    with h.isolated_global_rng(torch, np):
        torch.manual_seed(BINARY_HEAD_SEED_OFFSET + seed)
        model.classifier[-1] = torch.nn.Linear(128, 2)
    after_binary = h.rng_sha256(h.capture_global_rng(torch, np))
    need(before_binary == after_binary, "Binary-head replacement changed training RNG streams")
    binary_base_hash = h.state_sha256(model, torch)
    common_hash = shared_sha256(model, torch)
    before_fusion = h.rng_sha256(h.capture_global_rng(torch, np))
    scalar_description = None
    attention_description = None
    if mode == "scalar":
        with h.isolated_global_rng(torch, np):
            torch.manual_seed(SCALAR_SEED_OFFSET + seed)
            model.fusion.scalar_gate = torch.nn.Sequential(
                torch.nn.Linear(256, 128), torch.nn.GELU(),
                torch.nn.Linear(128, 1), torch.nn.Sigmoid())
            with torch.no_grad():
                model.fusion.scalar_gate[0].weight.copy_(model.fusion.vector_gate[0].weight)
                model.fusion.scalar_gate[0].bias.copy_(model.fusion.vector_gate[0].bias)
                model.fusion.scalar_gate[2].bias.fill_(-3.0)
        scalar_description = {"isolated_torch_seed": SCALAR_SEED_OFFSET + seed,
            "first_layer": "copy fresh legacy vector-gate first layer",
            "output_layer": "PyTorch Linear(128,1) default weight; bias=-3",
            "shape": "one gate per case, broadcast over 256 correction dimensions"}
    elif mode == "published_attention":
        published = _load("_clothing_published_attention", "dependencies/published_attention.py")
        with h.isolated_global_rng(torch, np):
            torch.manual_seed(ATTENTION_SEED_OFFSET + seed)
            model.fusion.published_attention = published.make_attention(torch)
        attention_description = {"isolated_torch_seed": ATTENTION_SEED_OFFSET + seed,
            "distribution": "Glorot uniform, pinned reference matrix framing",
            "negative_slope": .02, "text_projection_shape": [128, 256],
            "structured_projection_shape": [128, 256], "attention_vector_shape": [1, 512],
            "adaptation": "two learned encoder streams, output256, existing LayerNorm and classifier"}
    after_fusion = h.rng_sha256(h.capture_global_rng(torch, np))
    need(before_fusion == after_fusion and common_hash == shared_sha256(model, torch),
         "Fusion customization changed common initialization or training RNG")
    need(bool(torch.count_nonzero(model.fusion.proj_delta.weight) == 0)
         and bool(torch.count_nonzero(model.fusion.proj_delta.bias) == 0),
         "Fresh correction projection is not zero initialized")
    freeze_for_mode(model, mode)
    expected_cat_sizes = [entry["embedding_size"] for entry in ctx.processor["categorical"]]
    actual_cat_sizes = [embedding.num_embeddings for embedding in model.struct_expert.tokenizer.cat_embs.values()]
    need(actual_cat_sizes == expected_cat_sizes, "Embedding allocation differs from processor IDs")
    receipt = {"seed": seed, "mode": mode,
        "full_fresh_legacy_model_state_sha256": legacy_hash,
        "full_fresh_binary_base_state_sha256": binary_base_hash,
        "shared_parameters_sha256": common_hash,
        "shared_parameter_hash_definition": "Common modules including fusion.norm; all other fusion children excluded",
        "full_initial_state_sha256": h.state_sha256(model, torch),
        "full_ablation_initial_state_sha256": h.state_sha256(model, torch),
        "binary_head_initialization": {"isolated_torch_seed": BINARY_HEAD_SEED_OFFSET + seed,
            "type": "new Linear(128,2) with PyTorch default initialization after full legacy constructor",
            "same_head_for_all_six_modes": True, "old_trained_railway_weights_loaded": False},
        "rng_before_binary_head_replacement_sha256": before_binary,
        "rng_after_binary_head_replacement_sha256": after_binary,
        "binary_head_replacement_preserves_all_global_rngs": True,
        "rng_before_gate_customization_sha256": before_fusion,
        "rng_after_gate_customization_sha256": after_fusion,
        "gate_customization_preserves_all_global_rngs": True,
        "scalar_initialization": scalar_description, "published_attention_initialization": attention_description,
        "correction_zero_initialized": True,
        "legacy_vector_gate_retained_but_frozen_and_unused": mode != "gated",
        "legacy_cross_attention_and_projected_delta_retained_but_frozen_and_unused": mode in ("text", "concat", "published_attention"),
        "categorical_embedding_sizes": actual_cat_sizes, "structured_feature_tokens": 4,
        "output_classes": 2, "old_trained_railway_weights_loaded": False,
        "active_parameter_names": [n for n, value in model.named_parameters() if value.requires_grad],
        "optimizer_parameters": sum(value.numel() for value in model.parameters() if value.requires_grad),
        "total_stored_parameters_including_inactive_branches": sum(value.numel() for value in model.parameters())}
    return model.to(ctx.device), receipt


def forward_for_mode(model, mode, nums, cats, input_ids, mask, torch):
    need(mode in MODES, "Unknown independent-task forward mode")
    hidden = model.text_adapter(model.plm(input_ids=input_ids, attention_mask=mask).last_hidden_state)
    text = hidden[:, 0]
    structured = torch.zeros_like(text) if mode == "text" else model.struct_expert(nums, cats)
    anchor = torch.cat([structured, text], dim=-1)
    if mode in ("text", "concat"):
        fused = anchor
    elif mode == "published_attention":
        fused = model.fusion.published_attention(text, structured)
    else:
        interacted = model.fusion.s2t_attn(structured.unsqueeze(1), hidden, hidden,
            key_padding_mask=None if mask is None else ~mask.bool())[0].squeeze(1)
        delta = model.fusion.proj_delta(interacted)
        if mode == "gated":
            correction = model.fusion.vector_gate(anchor) * delta
        elif mode == "scalar":
            gate = model.fusion.scalar_gate(anchor)
            need(gate.shape == (anchor.shape[0], 1), "Scalar gate is not one value per case")
            correction = gate * delta
        else:
            correction = delta
        fused = anchor + correction
    logits = model.classifier(model.fusion.norm(fused))
    need(logits.ndim == 2 and logits.shape == (input_ids.shape[0], 2),
         "Independent-task logits must have two columns")
    return logits
