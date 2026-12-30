"""``fused_lm_head_support_log_probs`` must equal ``log_softmax`` of the logits masked to each row's sampling support,
alone, over NCCL vocab shards and through the policy loss."""

import sys

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120, suite="stage-b-2-gpu-h200", labels=["precision"], hardware=["hopper", "blackwell"], num_gpus=2
)

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tests.fast.backends.training_utils.loss.loss_test_utils import (
    make_args,
    make_batch,
    make_inputs,
    make_parallel_state,
)
from tests.fast.dist_utils import find_free_port

from miles.backends.training_utils.loss.hub.fused_log_probs import (
    SamplingSupport,
    fused_lm_head_support_log_probs,
    support_log_probs,
)
from miles.backends.training_utils.loss.objective import loss_function

_WORLD_SIZE = 2


def _support(targets, vocab, max_size, seed=0):
    """Random supports that hold their target once; every seventh one holds only the target."""
    g = torch.Generator().manual_seed(seed)
    ids = []
    for i, target in enumerate(targets.tolist()):
        others = torch.randint(0, vocab, (max_size,), generator=g).unique()
        others = others[others != target][: 0 if i % 7 == 0 else int(torch.randint(1, max_size, (), generator=g))]
        ids.append(torch.cat([others, torch.tensor([target])])[torch.randperm(others.numel() + 1, generator=g)])
    return ids


def _csr(ids):
    return SamplingSupport(ids=torch.cat(ids).cuda(), lengths=torch.tensor([i.numel() for i in ids]))


def _inputs(n_rows, hidden_size, vocab, seed=0, n_targets=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(n_rows, hidden_size, device="cuda", generator=g)
    weight = torch.randn(vocab, hidden_size, device="cuda", generator=g) * hidden_size**-0.5 * 3
    rows = torch.cat([torch.arange(3, n_rows // 2), torch.arange(n_rows // 2 + 5, n_rows)]).cuda()
    targets = torch.randint(0, n_targets or vocab, (rows.numel(),), device="cuda", generator=g)
    upstream = torch.randn(2, rows.numel(), device="cuda", generator=g)
    return hidden, weight, rows, targets, upstream


def _reference(hidden, weight, rows, targets, ids, vocab_size, temperature):
    """Dense fp32 scores of ``hidden @ weight.T``: over the support, and the full-vocabulary entropy."""
    logits = (hidden[rows] @ weight.t())[:, :vocab_size].float() / temperature
    mask = torch.zeros_like(logits, dtype=torch.bool)
    for i, row_ids in enumerate(ids):
        mask[i, row_ids.cuda()] = True
    full = logits.log_softmax(-1)
    support = logits.masked_fill(~mask, float("-inf")).log_softmax(-1)
    return support.gather(1, targets.unsqueeze(-1)).squeeze(1), -(full.exp() * full).sum(-1)


def _backward(scores, upstream, hidden, weight):
    sum((score * g).sum() for score, g in zip(scores, upstream, strict=True)).backward()
    return hidden.grad, weight.grad


@pytest.mark.parametrize("temperature", [1.0, 0.7])
@pytest.mark.parametrize("tile_rows", [64, 4096], ids=["uneven_tiles", "one_tile"])
def test_matches_the_masked_log_softmax(temperature, tile_rows):
    vocab = 20_001
    hidden, weight, rows, targets, upstream = _inputs(300, 256, vocab)
    ids = _support(targets, vocab, 40)
    h, w = hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
    ref = _reference(h, w, rows, targets, ids, vocab, temperature)
    ref_grads = _backward(ref, upstream, h, w)

    h, w = hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
    out = fused_lm_head_support_log_probs(
        h,
        lambda tile: tile @ w.t(),
        rows,
        targets,
        _csr(ids),
        tp_group=None,
        temperature=temperature,
        with_entropy=True,
        tile_rows=tile_rows,
    )
    for got, want in zip(out, ref, strict=True):
        torch.testing.assert_close(got.detach(), want.detach(), rtol=1e-5, atol=5e-5)
    singletons = torch.tensor([i.numel() == 1 for i in ids]).cuda()
    assert (out[0][singletons] == 0).all()
    for got, want in zip(_backward(out, upstream, h, w), ref_grads, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=2e-4)


def test_a_target_outside_its_support_scores_minus_infinity():
    logits = torch.randn(2, 10, device="cuda")
    support = SamplingSupport(ids=torch.tensor([1, 2, 3, 4], device="cuda"), lengths=torch.tensor([2, 2]))
    log_probs = support_log_probs(logits, torch.tensor([2, 9], device="cuda"), support, tp_group=None)
    assert torch.isfinite(log_probs[0]) and log_probs[1] == float("-inf")


def test_no_grad_log_probs_match_the_training_forward():
    hidden, weight, rows, targets, _ = _inputs(300, 256, 20_001)
    support = _csr(_support(targets, 20_001, 40))

    def run(h):
        return fused_lm_head_support_log_probs(
            h, lambda tile: tile @ weight.t(), rows, targets, support, tp_group=None, tile_rows=64
        )[0]

    with torch.no_grad():
        no_grad = run(hidden)
    # not bitwise: index_add_ sums a row's support in no fixed order on CUDA
    trained = run(hidden.clone().requires_grad_(True)).detach()
    torch.testing.assert_close(no_grad, trained, rtol=0, atol=5e-6)


@pytest.fixture
def nccl_world():
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(find_free_port())
    dist.init_process_group(backend="nccl", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def _to_cuda(value):
    if isinstance(value, torch.Tensor):
        return value.cuda()
    if isinstance(value, list):
        return [_to_cuda(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_cuda(item) for key, item in value.items()}
    return value


def test_policy_loss_scores_the_ratio_over_the_support(nccl_world):
    make_parallel_state()
    vocab, hidden_size = 4096, 128
    prompt_lens, response_lens = [5, 9, 3], [7, 4, 6]
    args = make_args(
        true_on_policy_mode=False,
        log_probs_backend="fused_lm_head",
        log_probs_chunk_size=8,
        entropy_coef=0.0,
        observe_training_entropy=True,
        use_sampling_support_replay=True,
    )
    inputs = _to_cuda(make_inputs(7, 3, prompt_lens, response_lens, vocab, args))
    batch = make_batch(inputs, "policy_loss")
    targets = [t[p:] for t, p in zip(batch["unconcat_tokens"], prompt_lens, strict=True)]
    ids = [_support(t, vocab, 30, seed=i) for i, t in enumerate(targets)]
    batch["rollout_sampling_mask_ids"] = [torch.cat(sample) for sample in ids]
    batch["rollout_sampling_mask_offsets"] = [
        torch.tensor([0] + [i.numel() for i in sample]).cumsum(0) for sample in ids
    ]
    g = torch.Generator(device="cuda").manual_seed(3)
    hidden = torch.randn(1, sum(prompt_lens + response_lens), hidden_size, device="cuda", generator=g)
    weight = torch.randn(vocab, hidden_size, device="cuda", generator=g) * hidden_size**-0.5 * 4

    h = hidden.clone().requires_grad_(True)
    batch["lm_head"] = SimpleNamespace(project=lambda rows: rows @ weight.t())
    loss, _, log = loss_function(args, batch, 1, h * 1)
    loss.backward()

    h_ref = hidden.clone().requires_grad_(True)
    starts, end = [], 0
    for prompt, response in zip(prompt_lens, response_lens, strict=True):
        starts.append(end + prompt - 1)
        end += prompt + response
    rows = torch.cat([torch.arange(s, s + r) for s, r in zip(starts, response_lens, strict=True)]).cuda()
    flat_ids = [i for sample in ids for i in sample]
    support, _ = _reference(h_ref[0], weight, rows, torch.cat(targets), flat_ids, vocab, 1.0)
    ratio = (support - torch.cat(batch["log_probs"])).exp()
    advantages = torch.cat(batch["advantages"])
    per_token = torch.maximum(
        -ratio * advantages, -ratio.clamp(1 - args.eps_clip, 1 + args.eps_clip_high) * advantages
    )
    sum(sample.mean() for sample in per_token.split(response_lens)).backward()
    scale = (h.grad * h_ref.grad).sum() / (h_ref.grad**2).sum()  # the dispatcher's batch-size scaling
    assert scale > 0
    torch.testing.assert_close(h.grad, h_ref.grad * scale, rtol=1e-3, atol=1e-5)


def _tp_worker(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        vocab, vocab_size = 32_768, 32_700
        hidden, weight, rows, targets, upstream = _inputs(300, 256, vocab, seed=5, n_targets=vocab_size)
        ids = _support(targets, vocab_size, 40)
        h, w = hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
        ref = _reference(h, w, rows, targets, ids, vocab_size, 0.9)
        ref_h, ref_w = _backward(ref, upstream, h, w)

        shard = slice(rank * vocab // world_size, (rank + 1) * vocab // world_size)
        h, w = hidden.clone().requires_grad_(True), weight[shard].clone().requires_grad_(True)
        out = fused_lm_head_support_log_probs(
            h,
            lambda tile: tile @ w.t(),
            rows,
            targets,
            _csr(ids),
            tp_group=dist.group.WORLD,
            vocab_size=vocab_size,
            temperature=0.9,
            with_entropy=True,
            tile_rows=64,
        )
        for got, want in zip(out, ref, strict=True):
            torch.testing.assert_close(got.detach(), want.detach(), rtol=1e-5, atol=5e-5)
        grad_h, grad_w = _backward(out, upstream, h, w)
        dist.all_reduce(grad_h)  # each rank's hidden gradient covers its shard; the model's TP region sums them
        torch.testing.assert_close(grad_h, ref_h, rtol=1e-4, atol=2e-4)
        torch.testing.assert_close(grad_w, ref_w[shard], rtol=1e-4, atol=2e-4)
    finally:
        dist.destroy_process_group()


def test_vocab_shards_match_the_whole_vocabulary():
    if torch.cuda.device_count() < _WORLD_SIZE:
        raise RuntimeError(f"requires {_WORLD_SIZE} GPUs, found {torch.cuda.device_count()}")
    mp.spawn(_tp_worker, args=(_WORLD_SIZE, find_free_port()), nprocs=_WORLD_SIZE, join=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
