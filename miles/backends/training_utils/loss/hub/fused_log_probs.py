"""Per-token log-prob and entropy over vocab-parallel logits, without a vocab-sized buffer.

Each selected row keeps a few fp32 numbers measured from its max ``m``, with ``d = (x - m) / T``:
``log S`` for ``S = sum exp(d)``, the target's ``d_y`` and, for entropy, the softmax mean ``mu`` of
``d``. Then ``log p = d_y - log S`` and ``H = log S - mu``, which keeps a confident token as accurate
as ``torch.log_softmax``, where ``target_logit - lse`` would cancel. The backward writes
``(g * (onehot(y) - p) - c * p * (d - mu)) / T`` with ``1 - p`` at the target from ``expm1``.
No-grad passes call the same function, so their log-probs equal the training forward's bit for bit
up to the order NCCL adds more than two shards.

``fused_lm_head_log_probs_and_entropy`` computes the same from the output layer's input, projecting a tile
of rows at a time under activation checkpointing, so the logits never exist beyond one tile.

``fused_lm_head_support_log_probs`` scores each target over its rollout sampling support (the tokens top-p /
top-k kept). That score reads only the support's logits, so it needs no vocab-sized mask.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from miles.kernels.softmax import token_log_softmax as kernels


def fused_log_probs_and_entropy(
    logits: Tensor,
    rows: Tensor,
    targets: Tensor,
    *,
    tp_group: dist.ProcessGroup | None,
    vocab_size: int | None = None,
    temperature: float = 1.0,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    inplace_backward: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Fp32 ``[R]`` log-probs of ``targets`` (and entropies) at ``rows`` of CUDA ``logits / temperature``.

    ``logits`` is ``[N, V / TP]``, split over ``tp_group``; ``rows`` are unique and ``targets`` are
    below ``vocab_size``, past which columns are vocab padding outside the softmax. ``inplace_backward``
    writes the gradient into ``logits``, so nothing may read them after this op's backward.
    """
    if not logits.is_cuda:
        raise ValueError(f"the fused log-prob op needs CUDA logits, got {logits.device}")
    assert logits.dim() == 2 and logits.stride(-1) == 1, f"need [N, V] logits, got {tuple(logits.shape)}"
    assert rows.shape == targets.shape, f"{tuple(rows.shape)} rows vs {tuple(targets.shape)} targets"
    options = _FusedOptions(
        tp_group=tp_group,
        vocab=_vocab_range(logits, tp_group, vocab_size),
        temperature=float(temperature) if temperature > 0 else 1.0,
        with_entropy=with_entropy,
        entropy_requires_grad=with_entropy and entropy_requires_grad,
        inplace_backward=inplace_backward,
    )
    log_probs, entropy = _FusedLogProbsAndEntropy.apply(logits, rows.long(), targets.long(), options)
    return log_probs, (entropy if with_entropy else None)


@dataclass(frozen=True)
class _FusedOptions:
    """The op's non-tensor inputs."""

    tp_group: dist.ProcessGroup | None
    vocab: kernels.VocabRange
    temperature: float
    with_entropy: bool
    entropy_requires_grad: bool
    inplace_backward: bool


class _FusedLogProbsAndEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, rows, targets, options: _FusedOptions):
        stats = _softmax_stats(logits, rows, targets, options)
        log_probs = stats.target_logit - stats.log_sum_exp
        entropy = stats.log_sum_exp - stats.expected_mean_logit if options.with_entropy else log_probs.new_empty(0)
        if not options.entropy_requires_grad:
            ctx.mark_non_differentiable(entropy)
            stats = stats._replace(expected_mean_logit=None)  # the backward needs it only for the entropy
        ctx.save_for_backward(logits, rows, targets, *stats)
        ctx.options = options
        return log_probs, entropy

    @staticmethod
    def backward(ctx, grad_log_probs, grad_entropy):
        logits, rows, targets, *stats = ctx.saved_tensors
        options = ctx.options
        grad = logits if options.inplace_backward else torch.empty_like(logits)
        kernels.write_logits_grad(
            grad,
            logits,
            rows=rows,
            targets=targets,
            stats=kernels.SoftmaxStats(*stats),
            grad_log_probs=_contiguous_or_none(grad_log_probs),
            grad_entropy=_contiguous_or_none(grad_entropy) if options.entropy_requires_grad else None,
            vocab=options.vocab,
            temperature=options.temperature,
        )
        if rows.numel() < grad.size(0):  # rows are unique, so otherwise every row was scored
            kernels.zero_unscored_rows(grad, rows)
        if options.inplace_backward:
            # the kernels write through raw pointers; the bump makes a second reader fail, not read the grad
            torch.autograd.graph.increment_version(logits)
        return grad, None, None, None


def fused_lm_head_log_probs_and_entropy(
    hidden: Tensor,
    project: Callable[[Tensor], Tensor],
    rows: Tensor,
    targets: Tensor,
    *,
    tp_group: dist.ProcessGroup | None,
    vocab_size: int | None = None,
    temperature: float = 1.0,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    tile_rows: int,
) -> tuple[Tensor, Tensor | None]:
    """``fused_log_probs_and_entropy`` of ``project(hidden)`` at ``rows``, without building all the logits.

    ``hidden`` is ``[N, H]``, the same on every rank of ``tp_group``; ``project`` maps rows of it to this rank's
    ``[n, V / TP]`` logits (the output layer). Each tile of ``tile_rows`` selected rows runs ``project`` and
    ``fused_log_probs_and_entropy`` under activation checkpointing: only the tile's row indices are kept, and
    the backward replays the tile's forward, collectives included, then backpropagates through ``project``'s
    own backward, so the output layer computes its gradients. The largest buffer is one tile of logits.
    """

    def tile_log_probs(hidden: Tensor, row_tile: Tensor, target_tile: Tensor) -> tuple[Tensor, Tensor | None]:
        tile_hidden = hidden.index_select(0, row_tile)
        return fused_log_probs_and_entropy(
            project(tile_hidden),
            torch.arange(tile_hidden.size(0), device=tile_hidden.device),
            target_tile,
            tp_group=tp_group,
            vocab_size=vocab_size,
            temperature=temperature,
            with_entropy=with_entropy,
            entropy_requires_grad=entropy_requires_grad,
            inplace_backward=True,  # the tile's logits exist only inside this checkpoint
        )

    # an empty selection still splits into one empty tile, so a rank that scores nothing stays in the graph
    tiles = [
        checkpoint(tile_log_probs, hidden, row_tile, target_tile, use_reentrant=False)
        for row_tile, target_tile in zip(rows.split(tile_rows), targets.split(tile_rows), strict=True)
    ]
    log_probs = torch.cat([log_probs for log_probs, _ in tiles])
    return log_probs, (torch.cat([entropy for _, entropy in tiles]) if with_entropy else None)


@dataclass(frozen=True)
class SamplingSupport:
    """The token ids the rollout sampler could emit at each scored row, in CSR form."""

    ids: Tensor  # [nnz] global token ids on the logits' device, all rows' supports concatenated
    lengths: Tensor  # [R] support sizes, on the CPU

    def split(self, tile_rows: int) -> list["SamplingSupport"]:
        """Per tile of ``tile_rows`` rows, like ``rows.split(tile_rows)``."""
        lengths = self.lengths.split(tile_rows)
        ids = self.ids.split([int(tile.sum()) for tile in lengths])
        return [SamplingSupport(ids=i, lengths=n) for i, n in zip(ids, lengths, strict=True)]


def fused_lm_head_support_log_probs(
    hidden: Tensor,
    project: Callable[[Tensor], Tensor],
    rows: Tensor,
    targets: Tensor,
    support: SamplingSupport,
    *,
    tp_group: dist.ProcessGroup | None,
    vocab_size: int | None = None,
    temperature: float = 1.0,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    tile_rows: int,
) -> tuple[Tensor, Tensor | None]:
    """``fused_lm_head_log_probs_and_entropy`` with the targets scored over ``support``.

    The entropy stays over the full vocabulary, as in the torch backend.
    """
    assert support.lengths.numel() == rows.numel(), f"{support.lengths.numel()} supports vs {rows.numel()} rows"

    def tile_log_probs(hidden: Tensor, row_tile: Tensor, target_tile: Tensor, tile: SamplingSupport):
        logits = project(hidden.index_select(0, row_tile))
        log_probs = support_log_probs(logits, target_tile, tile, tp_group=tp_group, temperature=temperature)
        entropy = None
        if with_entropy:
            _, entropy = fused_log_probs_and_entropy(
                logits,
                torch.arange(logits.size(0), device=logits.device),
                target_tile,
                tp_group=tp_group,
                vocab_size=vocab_size,
                temperature=temperature,
                with_entropy=True,
                entropy_requires_grad=entropy_requires_grad,
                inplace_backward=False,  # the support score's backward shares these logits
            )
        return log_probs, entropy

    tiles = [
        checkpoint(tile_log_probs, hidden, row_tile, target_tile, tile, use_reentrant=False)
        for row_tile, target_tile, tile in zip(
            rows.split(tile_rows), targets.split(tile_rows), support.split(tile_rows), strict=True
        )
    ]
    log_probs = torch.cat([log_probs for log_probs, _ in tiles])
    return log_probs, (torch.cat([entropy for _, entropy in tiles]) if with_entropy else None)


def support_log_probs(
    logits: Tensor,
    targets: Tensor,
    support: SamplingSupport,
    *,
    tp_group: dist.ProcessGroup | None,
    temperature: float = 1.0,
) -> Tensor:
    """Fp32 ``[R]`` log-probs of ``targets`` under a softmax over each row's ``support`` only.

    ``logits`` is ``[R, V / TP]``, split over ``tp_group``. A target outside its support scores -inf.
    """
    n_rows, shard_size = logits.shape
    start = dist.get_rank(tp_group) * shard_size if tp_group is not None else 0
    lengths = support.lengths.to(logits.device, dtype=torch.long)
    row = torch.repeat_interleave(torch.arange(n_rows, device=logits.device), lengths, output_size=support.ids.numel())
    ids = support.ids.long()
    in_shard = (ids >= start) & (ids < start + shard_size)
    row, ids = row[in_shard], ids[in_shard]
    is_target = ids == targets.long()[row]
    values = logits[row, ids - start].float()
    if temperature > 0 and temperature != 1.0:
        values = values / temperature
    return _SupportLogProbs.apply(values, row, is_target, n_rows, tp_group)


class _SupportLogProbs(torch.autograd.Function):
    """``log_softmax`` over ragged rows whose entries are split over ``tp_group``, at one target per row."""

    @staticmethod
    def forward(ctx, values, row, is_target, n_rows, tp_group):
        reduce_over_tp = tp_group is not None and dist.get_world_size(tp_group) > 1
        row_max = values.new_full((n_rows,), float("-inf")).scatter_reduce_(0, row, values, "amax")
        if reduce_over_tp:
            dist.all_reduce(row_max, op=dist.ReduceOp.MAX, group=tp_group)
        d = values - row_max[row]
        sums = values.new_zeros(n_rows, 3)
        sums.index_add_(0, row, torch.stack([d.exp(), d * is_target, is_target.to(d.dtype)], dim=1))
        if reduce_over_tp:
            dist.all_reduce(sums, group=tp_group)
        log_sum_exp = sums[:, 0].log()
        log_probs = torch.where(sums[:, 2] > 0, sums[:, 1] - log_sum_exp, float("-inf"))
        ctx.save_for_backward(d - log_sum_exp[row], row, is_target)
        return log_probs

    @staticmethod
    def backward(ctx, grad):
        entry_log_probs, row, is_target = ctx.saved_tensors
        # d log p_y / d x_j = 1[j = y] - p_j, with 1 - p_y from expm1 for a confident target
        slope = torch.where(is_target, -torch.expm1(entry_log_probs), -entry_log_probs.exp())
        return grad[row] * slope, None, None, None, None


def _softmax_stats(logits, rows, targets, options: _FusedOptions) -> kernels.SoftmaxStats:
    """Stats of the selected rows over the whole true vocabulary, combined over the vocab-parallel group."""
    shard = kernels.row_statistics(
        logits,
        rows,
        targets,
        vocab=options.vocab,
        temperature=options.temperature,
        with_entropy=options.with_entropy,
    )
    in_shard = (targets >= options.vocab.start) & (targets < options.vocab.start + options.vocab.n_unpadded)
    return _combine_over_tp(shard, in_shard, options.tp_group, options.temperature).as_softmax_stats()


def _combine_over_tp(shard: kernels.ShardStats, in_shard, tp_group, temperature) -> kernels.ShardStats:
    """Re-measure each shard's sums from the global max and add them; only the target's shard adds ``d_y``."""
    if tp_group is None or dist.get_world_size(tp_group) == 1:
        return shard
    global_logit_max = shard.logit_max.clone()
    dist.all_reduce(global_logit_max, op=dist.ReduceOp.MAX, group=tp_group)
    # an all-padding shard has max -inf and zero sums; a -inf shift would make -inf * 0 = nan
    shift = torch.where(shard.sum_exp > 0, (shard.logit_max - global_logit_max) / temperature, 0.0)
    rescale = torch.exp(shift)
    columns = [
        shard.sum_exp * rescale,
        torch.where(in_shard, shard.target_logit + shift, torch.zeros_like(shard.target_logit)),
    ]
    if shard.sum_exp_logit is not None:
        columns.append((shard.sum_exp_logit + shift * shard.sum_exp) * rescale)
    sums = torch.stack(columns, dim=1)
    dist.all_reduce(sums, group=tp_group)
    sum_exp_logit = sums[:, 2] if shard.sum_exp_logit is not None else None
    return kernels.ShardStats(global_logit_max, sums[:, 0], sum_exp_logit, sums[:, 1])


def _vocab_range(logits: Tensor, tp_group: dist.ProcessGroup | None, vocab_size: int | None) -> kernels.VocabRange:
    """This rank's shard of the vocabulary: Megatron splits the padded vocab into equal shards."""
    start = dist.get_rank(tp_group) * logits.size(1) if tp_group is not None else 0
    n_unpadded = logits.size(1) if vocab_size is None else min(max(vocab_size - start, 0), logits.size(1))
    return kernels.VocabRange(start, n_unpadded)


def _contiguous_or_none(tensor: Tensor | None) -> Tensor | None:
    return tensor.contiguous() if tensor is not None else None
