# Wesley wrote this
# Run through the overlay, so nanochat is his typed copy with this experiment's gpt.py on top:
#     python -m research.run qwen pytest -q <absolute path to this folder>
import importlib.util
from pathlib import Path

import pytest
import torch
from nanochat.gpt import GPT, GPTConfig, RMSNorm, layer_kinds, mtp_targets, recurrent_gated_delta_rule

from nanochat import flash_attention

ROOT = Path(__file__).resolve().parents[3]
SMALL = dict(sequence_len=32, vocab_size=64, n_layer=4, n_head=2, n_kv_head=2, n_embd=64)


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    # these tensors live on the CPU, but on a CUDA machine nanochat picks Flash Attention 3, which has no CPU kernel
    monkeypatch.setattr(flash_attention, "USE_FA3", False)


def build(gpt_class=GPT, config_class=GPTConfig, randomize=True, **switches):
    torch.manual_seed(0)
    model = gpt_class(config_class(**{**SMALL, **switches}))
    model.init_weights()
    if randomize:
        with torch.no_grad():  # a fresh model zeroes its output projections, so no token sees another yet
            for p in model.parameters():
                if p.ndim == 2 and p.abs().sum() == 0:
                    p.normal_(0, 0.1)
    return model


def load(name, path):
    # by path: pytest puts the repo root on sys.path, where "nanochat" and "scripts" would be upstream's
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def his_gpt():
    return load("his_gpt", ROOT / "mine" / "nanochat" / "gpt.py")


def wrapper():
    return load("qwen_base_train", ROOT / "research" / "qwen" / "scripts" / "base_train.py")


def test_with_every_switch_off_the_model_is_bit_identical_to_his():
    his = his_gpt()
    ours, theirs = build(randomize=False), build(his.GPT, his.GPTConfig, randomize=False)
    a, b = ours.state_dict(), theirs.state_dict()
    assert list(a) == list(b)
    assert all(torch.equal(a[k], b[k]) for k in a)
    ours, theirs = build(), build(his.GPT, his.GPTConfig)  # with every output projection live, so attention matters
    idx = torch.randint(0, 64, (2, 16))
    assert torch.equal(ours(idx), theirs(idx))
    assert torch.equal(ours(idx, idx), theirs(idx, idx))
    assert ours.num_scaling_params() == theirs.num_scaling_params()
    assert ours.estimate_flops() == theirs.estimate_flops()


def test_with_every_switch_off_the_optimizer_groups_are_his():
    his = his_gpt()
    ours, theirs = build(randomize=False), build(his.GPT, his.GPTConfig, randomize=False)
    names = {id(p): n for n, p in ours.named_parameters()} | {id(p): n for n, p in theirs.named_parameters()}

    def groups(model):
        return [(g["kind"], g["lr"], g["weight_decay"], [names[id(p)] for p in g["params"]]) for g in model.setup_optimizer().param_groups]

    assert groups(ours) == groups(theirs)


def test_every_parameter_is_in_exactly_one_group_and_muon_gets_only_matrices():
    model = build(attn_gate=True, layer_pattern="DDDA", mtp_weight=0.3, swiglu=True, zero_centred_norm=True, rope_fraction=0.25)
    groups = model.setup_optimizer().param_groups
    seen = [id(p) for g in groups for p in g["params"]]
    assert sorted(seen) == sorted(id(p) for p in model.parameters())
    assert all(p.ndim == 2 for g in groups if g["kind"] == "muon" for p in g["params"])
    muon = {id(p) for g in groups if g["kind"] == "muon" for p in g["params"]}
    assert id(model.transformer.h[0].attn.c_z.weight) in muon  # a new DeltaNet matrix
    assert id(model.mtp.proj.weight) in muon


@pytest.mark.parametrize("switches", [
    dict(attn_gate=True),
    dict(layer_pattern="DDDA"),
    dict(mtp_weight=0.3),
    dict(swiglu=True, zero_centred_norm=True, rope_fraction=0.25, n_kv_head=1),
])
def test_no_position_sees_a_later_token(switches):
    model = build(**switches)
    a = torch.randint(0, 64, (1, 16))
    b = a.clone()
    b[0, 9:] = (b[0, 9:] + 1) % 64
    assert torch.equal(model(a)[0, :9], model(b)[0, :9])
    assert not torch.allclose(model(a)[0, 9:], model(b)[0, 9:])


def test_the_attention_gate_starts_at_one_half_for_every_input():
    model = build(attn_gate=True, randomize=False)
    gate = model.transformer.h[0].attn.c_gate
    assert torch.equal(gate.weight, torch.zeros_like(gate.weight))
    assert model.num_scaling_params()["transformer_matrices"] == build(randomize=False).num_scaling_params()["transformer_matrices"] + 4 * 64 * 64


def test_the_gate_scales_the_attention_output_by_its_sigmoid():
    plain, gated = build(), build(attn_gate=True)
    gated.load_state_dict(plain.state_dict(), strict=False)
    idx = torch.randint(0, 64, (1, 8))
    assert not torch.allclose(plain(idx), gated(idx))  # a zero gate is 0.5, not 1
    for block in gated.transformer.h:
        block.attn.c_gate.weight.data.fill_(0.0)
        block.attn.c_proj.weight.data.mul_(2.0)  # sigmoid(0) = 1/2, so doubling the projection undoes it
    assert torch.allclose(plain(idx), gated(idx), atol=1e-5)


def test_the_layer_pattern_tiles_and_always_ends_in_attention():
    assert layer_kinds(GPTConfig(n_layer=12, layer_pattern="DDDA")) == list("DDDA" * 3)
    assert layer_kinds(GPTConfig(n_layer=6, layer_pattern="D")) == list("DDDDDA")
    assert layer_kinds(GPTConfig(n_layer=12)) == ["A"] * 12


def delta_rule_by_hand(q, k, v, g, beta):
    # the definition, written out for one sequence and one head: S <- e^g S + beta k (v - S^T k)^T, out = S^T q / sqrt(K)
    S = torch.zeros(q.size(-1), v.size(-1))
    out = []
    for t in range(q.size(0)):
        S = torch.exp(g[t]) * S
        S = S + beta[t] * torch.outer(k[t], v[t] - S.T @ k[t])
        out.append(S.T @ q[t] / q.size(-1) ** 0.5)
    return torch.stack(out)


def test_the_cpu_delta_rule_matches_the_definition():
    torch.manual_seed(0)
    B, T, H, K = 2, 7, 3, 4
    q, k, v = (torch.nn.functional.normalize(torch.randn(B, T, H, K), dim=-1) for _ in range(3))
    g, beta = -torch.rand(B, T, H), torch.rand(B, T, H)
    out = recurrent_gated_delta_rule(q, k, v, g, beta)
    for b in range(B):
        for h in range(H):
            expected = delta_rule_by_hand(q[b, :, h], k[b, :, h], v[b, :, h], g[b, :, h], beta[b, :, h])
            assert torch.allclose(out[b, :, h], expected, atol=1e-6)


def test_the_cpu_delta_rule_matches_fla():
    naive = pytest.importorskip("fla.ops.gated_delta_rule.naive")
    torch.manual_seed(0)
    q, k, v = (torch.nn.functional.normalize(torch.randn(2, 9, 3, 8), dim=-1) for _ in range(3))
    g, beta = -torch.rand(2, 9, 3), torch.rand(2, 9, 3)
    theirs, _ = naive.naive_recurrent_gated_delta_rule(q, k, v, beta, g)
    assert torch.allclose(recurrent_gated_delta_rule(q, k, v, g, beta), theirs, atol=1e-5)


def test_deltanet_layers_refuse_a_kv_cache_out_loud():
    model = build(layer_pattern="DA")
    with pytest.raises(NotImplementedError, match="DeltaNet"):
        model.transformer.h[0].attn(torch.zeros(1, 1, 64), None, None, None, kv_cache=object())


def test_the_second_head_aims_two_tokens_ahead_and_skips_what_does_not_exist():
    targets = torch.tensor([[5, 6, -1, 8, 9]])
    assert mtp_targets(targets).tolist() == [[6, -1, -1, 9, -1]]


def test_the_extra_head_adds_to_the_training_loss_only():
    model = build(mtp_weight=0.3)
    idx, targets = torch.randint(0, 64, (2, 16)), torch.randint(0, 64, (2, 16))
    model.eval()
    main = model(idx, targets)
    saved, model.mtp = model.mtp, None
    assert torch.equal(main, model(idx, targets))  # validation bpb is the main head's alone
    model.mtp = saved
    model.train()
    assert model(idx, targets) > main


def test_swiglu_keeps_the_mlp_the_size_of_his_at_width_768():
    config = dict(n_layer=1, n_head=6, n_kv_head=6, n_embd=768, vocab_size=64, sequence_len=32)
    with torch.device("meta"):
        his = sum(p.numel() for p in GPT(GPTConfig(**config)).transformer.h[0].mlp.parameters())
        ours = sum(p.numel() for p in GPT(GPTConfig(**config, swiglu=True)).transformer.h[0].mlp.parameters())
    assert ours == his


def test_zero_centred_norms_start_as_the_plain_norm():
    x = torch.randn(3, 64)
    norm = RMSNorm(64, zero_centred=True)
    norm.weight.data.zero_()
    assert torch.equal(norm(x), RMSNorm(64, zero_centred=False)(x))
    norm.weight.data.fill_(1.0)
    assert torch.allclose(norm(x), 2 * RMSNorm(64, zero_centred=False)(x))


def test_partial_rope_leaves_three_quarters_of_each_head_unrotated():
    model = build(rope_fraction=0.25)
    head_dim = 64 // 2
    assert model.cos.size(-1) == head_dim // 8  # a quarter of the dims, rotated in pairs
    from nanochat.gpt import apply_rotary_emb
    x = torch.randn(1, 5, 2, head_dim)
    y = apply_rotary_emb(x, model.cos[:, :5], model.sin[:, :5])
    assert torch.equal(y[..., head_dim // 4:], x[..., head_dim // 4:])
    assert not torch.allclose(y[:, 1:, :, :head_dim // 4], x[:, 1:, :, :head_dim // 4])


def test_the_training_switches_reach_a_config_built_with_his_arguments():
    switches, rest = wrapper().parse_switches(["--depth", "12", "--attn-gate", "--n-kv-head", "2", "--rope-fraction", "0.25", "--model-tag", "x"])
    assert rest == ["--depth", "12", "--model-tag", "x"]
    config = wrapper().with_switches(GPTConfig, switches)(n_layer=12, n_head=6, n_kv_head=6, n_embd=768)
    assert (config.attn_gate, config.n_kv_head, config.rope_fraction, config.swiglu, config.mtp_weight) == (True, 2, 0.25, False, 0.0)


def test_no_switches_leave_his_config_alone():
    switches, rest = wrapper().parse_switches(["--depth", "4"])
    assert rest == ["--depth", "4"]
    assert wrapper().with_switches(GPTConfig, switches)(n_layer=4) == GPTConfig(n_layer=4)


def test_core_eval_scores_rows_in_pieces_with_the_same_losses():
    # CORE's language-identification questions stack many long choices at once; their logits outgrew the 3060
    # and spilled into system memory, so one task took 15,000 s. Scoring a few rows at a time must change nothing.
    from nanochat import core_eval
    model = build().eval()
    calls = []
    def counted(ids):
        calls.append(ids.numel())
        return model(ids)
    ids = torch.randint(0, 64, (9, 32))
    want = model(ids)
    want = torch.nn.functional.cross_entropy(want.view(-1, 64), torch.roll(ids, -1, 1).view(-1), reduction="none").view(9, 32)
    losses, predictions = core_eval.forward_model(counted, ids, max_tokens=64)
    assert max(calls) <= 64
    assert torch.allclose(losses[:, :-1], want[:, :-1], atol=1e-5)
    assert torch.isnan(losses[:, -1]).all() and predictions.shape == (9, 32)
