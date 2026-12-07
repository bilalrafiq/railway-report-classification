"""Mandatory small binary-model/operator checks on the execution device.

These checks use the pinned real structured encoder and fusion modules, with
a tiny randomly initialized text backbone.  They never tokenize or score real
reviews and do not establish full-training reproducibility.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def _ops():
    path = HERE / "clothing_model.py"
    spec = importlib.util.spec_from_file_location("_clothing_runtime_model_ops", str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_self_test(ctx, out):
    ops = _ops()
    torch, np, nn, h = ctx.torch, ctx.np, ctx.torch.nn, ops.helpers()
    original = ctx.model_module
    ops.need(hasattr(original, "StructuredExpert") and hasattr(original, "VectorCalibrationFusion"),
             "Runtime check requires the pinned original structured and fusion classes")

    class TinyPLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(32, 16)
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList([nn.Linear(16, 16) for _ in range(12)])
            self.projection = nn.Linear(16, 768)
            self.dropout = nn.Dropout(.1)
            for name, value in self.named_parameters():
                value.requires_grad = any("encoder.layer.{}.".format(i) in name for i in (10, 11))

        def forward(self, input_ids, attention_mask):
            hidden = self.embedding(input_ids)
            for layer in self.encoder.layer:
                hidden = torch.tanh(layer(hidden))
            return SimpleNamespace(last_hidden_state=self.projection(self.dropout(hidden)))

    class TinyLegacy(nn.Module):
        def __init__(self, num_count, cat_sizes, cfg):
            super().__init__()
            self.struct_expert = original.StructuredExpert(num_count, cat_sizes, cfg)
            self.plm = TinyPLM()
            self.text_adapter = nn.Linear(768, cfg.D_MODEL)
            self.fusion = original.VectorCalibrationFusion(cfg.D_MODEL, cfg.GATE_BIAS)
            self.classifier = nn.Sequential(nn.Linear(256, 128), nn.GELU(),
                                            nn.Dropout(.3), nn.Linear(128, 3))

    processor = {"numeric": {"field": "Age"}, "output_classes": 2,
        "categorical": [{"field": field, "embedding_size": 5, "unknown_id": 0, "missing_id": 1}
                        for field in ops.CATEGORICAL]}
    tiny = SimpleNamespace(torch=torch, np=np, device=ctx.device, backbone=ctx.backbone,
        original=ctx.original, model_module=SimpleNamespace(RailwayDualExpertModel=TinyLegacy),
        processor=processor)
    checks, receipts, models = {}, {}, {}
    before_test = h.rng_sha256(h.capture_global_rng(torch, np))
    try:
        with h.isolated_global_rng(torch, np):
            for mode in ops.MODES:
                model, receipt = ops.build_model(tiny, 65, mode)
                models[mode], receipts[mode] = model, receipt
            for field in ("full_fresh_legacy_model_state_sha256", "full_fresh_binary_base_state_sha256",
                          "shared_parameters_sha256", "rng_after_gate_customization_sha256"):
                checks["six_modes_same_" + field] = len({x[field] for x in receipts.values()}) == 1
            checks["binary_and_fusion_customization_restore_rng"] = all(
                x["rng_before_binary_head_replacement_sha256"] == x["rng_after_binary_head_replacement_sha256"]
                and x["rng_before_gate_customization_sha256"] == x["rng_after_gate_customization_sha256"]
                for x in receipts.values())
            checks["binary_head_is_two_outputs_for_six_modes"] = all(
                model.classifier[-1].out_features == 2 and receipt["output_classes"] == 2
                for model, receipt in zip(models.values(), receipts.values()))
            repeated, repeated_receipt = ops.build_model(tiny, 65, "gated")
            checks["repeat_factory_receipt_identical"] = repeated_receipt == receipts["gated"]
            del repeated
            nums = torch.tensor([[-1.0], [.5], [2.0]], device=ctx.device)
            cats = torch.tensor([[0, 1, 4], [1, 4, 0], [4, 0, 1]], dtype=torch.long, device=ctx.device)
            ids = torch.tensor([[2, 7, 10, 14, 19, 1, 1], [2, 3, 8, 11, 15, 18, 1],
                                [2, 5, 6, 9, 12, 17, 20]], dtype=torch.long, device=ctx.device)
            mask = (ids != 1).long()
            truth = torch.tensor([0, 1, 0], device=ctx.device)
            for model in models.values():
                model.eval()
            with torch.no_grad():
                tokens = models["gated"].struct_expert.tokenizer(nums, cats)
                structured = models["gated"].struct_expert(nums, cats)
                checks["real_structured_encoder_accepts_four_feature_tokens"] = (
                    tuple(tokens.shape) == (3, 4, 128) and tuple(structured.shape) == (3, 128)
                    and bool(torch.isfinite(structured).all()))
                initial = {mode: ops.forward_for_mode(model, mode, nums, cats, ids, mask, torch)
                           for mode, model in models.items()}
                checks["all_modes_finite_binary_logits"] = all(
                    tuple(value.shape) == (3, 2) and bool(torch.isfinite(value).all())
                    for value in initial.values())
                checks["zero_correction_initially_equals_concatenation"] = all(
                    bool(torch.allclose(initial[mode], initial["concat"], atol=1e-6, rtol=1e-5))
                    for mode in ("gated", "ungated", "scalar"))
                text_model = models["text"]
                hidden = text_model.text_adapter(text_model.plm(input_ids=ids, attention_mask=mask).last_hidden_state)
                anchor = torch.cat([torch.zeros_like(hidden[:, 0]), hidden[:, 0]], -1)
                manual = text_model.classifier(text_model.fusion.norm(anchor))
                checks["text_only_zero_structured_half_equation"] = bool(torch.allclose(
                    initial["text"], manual, atol=1e-6, rtol=1e-5))
                for mode in ("gated", "ungated", "scalar"):
                    model = models[mode]
                    projection = model.fusion.proj_delta
                    values = torch.arange(projection.weight.numel(), device=ctx.device,
                                          dtype=projection.weight.dtype).reshape_as(projection.weight)
                    projection.weight.copy_(values / projection.weight.numel() * .01 - .005)
                    projection.bias.copy_(torch.linspace(-.07, .09, 256, device=ctx.device))
                    if mode == "gated":
                        model.fusion.vector_gate[2].weight.zero_()
                        model.fusion.vector_gate[2].bias.zero_()
                    elif mode == "scalar":
                        model.fusion.scalar_gate[2].weight.zero_()
                        model.fusion.scalar_gate[2].bias.zero_()
                    hidden = model.text_adapter(model.plm(input_ids=ids, attention_mask=mask).last_hidden_state)
                    text = hidden[:, 0]
                    structured = model.struct_expert(nums, cats)
                    anchor = torch.cat([structured, text], -1)
                    interaction = model.fusion.s2t_attn(structured.unsqueeze(1), hidden, hidden,
                                                      key_padding_mask=~mask.bool())[0].squeeze(1)
                    delta = model.fusion.proj_delta(interaction)
                    multiplier = 1.0 if mode == "ungated" else .5
                    expected = model.classifier(model.fusion.norm(anchor + multiplier * delta))
                    observed = ops.forward_for_mode(model, mode, nums, cats, ids, mask, torch)
                    zero = model.classifier(model.fusion.norm(anchor))
                    checks[mode + "_nonzero_correction_equation"] = bool(
                        torch.allclose(expected, observed, atol=1e-6, rtol=1e-5))
                    checks[mode + "_correction_test_is_identifiable"] = bool(
                        (delta.std(dim=-1) > 1e-4).all()) and not bool(
                        torch.allclose(zero, observed, atol=1e-6, rtol=1e-5))
                    if mode == "scalar":
                        gate = model.fusion.scalar_gate(anchor)
                        checks["scalar_is_one_gate_per_case"] = (
                            tuple(gate.shape) == (3, 1) and bool(torch.equal(gate, torch.full_like(gate, .5))))
                    if mode == "gated":
                        gate = model.fusion.vector_gate(anchor)
                        checks["vector_gate_is_256_values_per_case"] = tuple(gate.shape) == (3, 256)
                attention_model = models["published_attention"]
                head = attention_model.fusion.published_attention
                hidden = attention_model.text_adapter(attention_model.plm(input_ids=ids, attention_mask=mask).last_hidden_state)
                text, structured = hidden[:, 0], attention_model.struct_expert(nums, cats)
                t, s = text @ head.weight_text, structured @ head.weight_structured
                et = (torch.cat([t, t], -1) * head.weight_attention).sum(-1)
                es = (torch.cat([t, s], -1) * head.weight_attention).sum(-1)
                scores = torch.stack([et, es], -1)
                scores = torch.where(scores >= 0, scores, .02 * scores)
                weights = (scores - scores.max(-1, keepdim=True).values).exp()
                weights = weights / weights.sum(-1, keepdim=True)
                expected_fused = weights[:, :1] * t + weights[:, 1:] * s
                actual_fused, actual_weights = head(text, structured, True)
                expected = attention_model.classifier(attention_model.fusion.norm(expected_fused))
                observed = ops.forward_for_mode(attention_model, "published_attention", nums, cats, ids, mask, torch)
                checks["published_attention_independent_equation"] = bool(
                    torch.allclose(actual_weights, weights, atol=1e-6, rtol=1e-5)
                    and torch.allclose(actual_fused, expected_fused, atol=1e-6, rtol=1e-5)
                    and torch.allclose(expected, observed, atol=1e-6, rtol=1e-5))
                checks["published_attention_weights_normalized"] = bool(
                    (actual_weights >= 0).all() and torch.allclose(actual_weights.sum(-1),
                    torch.ones(3, device=ctx.device), atol=1e-6, rtol=1e-5))
                head.weight_attention.zero_()
                uniform, alpha = head(text, structured, True)
                checks["published_zero_attention_is_projected_mean"] = bool(
                    torch.equal(alpha, torch.full_like(alpha, .5)) and torch.allclose(
                    uniform, .5 * (t + s), atol=1e-6, rtol=1e-5))

            # Rebuild untouched fresh modes for the wiring check.  Two updates
            # allow a zero-initialized correction to transmit a later gradient
            # into its gate; a zero first-update gradient is valid.
            models.clear()
            for mode in ops.MODES:
                model, receipt = ops.build_model(tiny, 66, mode)
                model.train()
                active = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
                optimizer = torch.optim.AdamW([value for name, value in active],
                    lr=1e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8, amsgrad=False)
                finite, present, unused = True, True, True
                head_nonzero = False
                for step in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    logits = ops.forward_for_mode(model, mode, nums, cats, ids, mask, torch)
                    loss = nn.functional.cross_entropy(logits, truth)
                    loss.backward()
                    finite = finite and bool(torch.isfinite(loss)) and bool(torch.isfinite(logits).all())
                    present = present and all(value.grad is not None and bool(torch.isfinite(value.grad).all())
                                              for name, value in active)
                    unused = unused and all(value.grad is None for value in model.parameters()
                                            if not value.requires_grad)
                    if mode == "scalar":
                        head_nonzero = head_nonzero or any(value.grad is not None and bool(value.grad.abs().sum() > 0)
                            for value in model.fusion.scalar_gate.parameters())
                    elif mode == "published_attention":
                        head_nonzero = head_nonzero or all(value.grad is not None and bool(value.grad.abs().sum() > 0)
                            for value in model.fusion.published_attention.parameters())
                    nn.utils.clip_grad_norm_([value for name, value in active], 1.0)
                    optimizer.step()
                checks[mode + "_finite_loss_logits_and_gradients"] = finite and present
                checks[mode + "_frozen_parameters_have_no_gradients"] = unused
                if mode in ("scalar", "published_attention"):
                    checks[mode + "_new_head_receives_nonzero_gradient"] = head_nonzero
                if mode == "text":
                    checks["text_structured_encoder_frozen"] = all(
                        not value.requires_grad for value in model.struct_expert.parameters())
                if mode in ("text", "concat", "published_attention"):
                    checks[mode + "_legacy_correction_branches_frozen"] = all(
                        not value.requires_grad for name, value in model.fusion.named_parameters()
                        if not name.startswith(("norm.", "published_attention.")))
                del optimizer, model
            ops.need(all(checks.values()), "Binary model runtime checks failed: " + str(checks))
    finally:
        models.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    after_test = h.rng_sha256(h.capture_global_rng(torch, np))
    checks["self_test_preserves_all_global_rngs"] = before_test == after_test
    ops.need(all(checks.values()), "Runtime self-test changed caller RNG state")
    result = {"status": "CLOTHING_BINARY_MODEL_RUNTIME_SELF_TEST_PASSED", "passed": True,
        "run_protocol_sha256": ctx.protocol_sha,
        "checks": checks, "device": str(ctx.device), "output_classes": 2,
        "scope": "Tiny synthetic text backbone with the pinned real four-token structured encoder and fusion modules; no real reviews or model performance scores",
        "full_training_reproducibility_established": False}
    ctx.io.atomic_json(Path(out) / "model_runtime_self_test.json", result)
    print("BINARY MODEL RUNTIME SELF-TEST PASSED: {} checks, six modes, real four-token structured encoder.".format(
        len(checks)), flush=True)
    return result
