"""The QSA indexer selects in chunks of query rows, and the attention builds its block bitmap in chunks of rows.

Chunking bounds memory on long sequences; the outputs must be the same as doing all rows at once.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (  # noqa: E402
    PackedBlockLayout,
    Qwen38NextQSAIndexer,
)

RATIO = 4
N_HEADS = 2
HEAD_DIM = 16
TOKEN_TOPK = 64  # 16 blocks
MIN_CHUNK_ROWS = 256  # floor on the indexer's rows per chunk

# Longer than several chunks; no length is a multiple of RATIO; one sequence of length 1.
PACKED_LENS = [413, 1, 301, 287]
SINGLE_LEN = 1001
SHORT_LEN = 37  # fewer tokens than the budget: the selection is narrower than TOKEN_TOPK


def _packed_positions(cu, total):
    idx = torch.arange(total)
    starts = cu[:-1].long()
    seg = torch.zeros(total, dtype=torch.long)
    seg[starts[1:]] = 1
    seg = seg.cumsum(0)
    return idx - starts[seg]


class _StubIndexer:
    """The indexer's selection code with a fixed projection, so it runs without TELinear or a GPU."""

    forward = Qwen38NextQSAIndexer.forward
    score_blocks = Qwen38NextQSAIndexer.score_blocks
    _select_rows = Qwen38NextQSAIndexer._select_rows

    def __init__(self, q, block_k):
        self.n_heads = N_HEADS
        self.head_dim = HEAD_DIM
        self.token_topk = TOKEN_TOPK
        self.compress_ratio = RATIO
        self.block_topk = TOKEN_TOPK // RATIO
        self._q, self._block_k = q, block_k

    def project_qk(self, hidden_states, positions, rotary_pos_emb, layout=None):
        return self._q, self._block_k


def _case(lens):
    """Indexer inputs for ``lens``; ``cu_seqlens`` is None for one sequence, as the attention passes it."""
    cu = torch.tensor([0, *lens]).cumsum(0).to(torch.int32)
    total = int(cu[-1])
    positions = _packed_positions(cu, total)
    if len(lens) > 1:
        layout = PackedBlockLayout(cu, positions, RATIO)
        num_blocks, cu_seqlens = layout.num_blocks, cu
    else:
        layout, num_blocks, cu_seqlens = None, -(-total // RATIO), None
    g = torch.Generator().manual_seed(0)
    # Positive scores: no ties in the top-k, so the order of the selected blocks is defined.
    q = torch.rand(total, N_HEADS, HEAD_DIM, generator=g)
    block_k = torch.rand(num_blocks, HEAD_DIM, generator=g)
    return _StubIndexer(q, block_k), positions, cu_seqlens, layout, num_blocks


def _chunk_elems(rows, num_blocks):
    """QSA_INDEXER_CHUNK_ELEMS that gives ``rows`` query rows per chunk."""
    return rows * num_blocks * N_HEADS


@pytest.mark.parametrize("lens", [PACKED_LENS, [SINGLE_LEN], [SHORT_LEN]], ids=["packed", "single", "short"])
@pytest.mark.parametrize("rows", [MIN_CHUNK_ROWS, 300, 999])
def test_chunked_selection_equals_all_rows_at_once(monkeypatch, lens, rows):
    indexer, positions, cu_seqlens, layout, num_blocks = _case(lens)
    total = positions.numel()

    # Unchunked: one call over every row, as the indexer ran before chunking.
    expected = indexer._select_rows(indexer._q, indexer._block_k, positions, layout)

    monkeypatch.setenv("QSA_INDEXER_CHUNK_ELEMS", str(_chunk_elems(rows, num_blocks)))
    chunked = indexer.forward(None, positions, None, cu_seqlens=cu_seqlens)

    if total > MIN_CHUNK_ROWS:
        assert total > rows, "the case must span more than one chunk"
    assert chunked.dtype == torch.int32
    assert chunked.shape == expected.shape
    assert expected.shape[1] == min(TOKEN_TOPK, num_blocks * RATIO)
    assert torch.equal(chunked, expected)
    assert bool((chunked >= 0).any())


def test_default_chunk_size_is_one_chunk_here(monkeypatch):
    """At these sizes the default budget is a single chunk; a tiny budget gives the minimum-size chunks."""
    indexer, positions, cu_seqlens, _, _ = _case(PACKED_LENS)
    monkeypatch.delenv("QSA_INDEXER_CHUNK_ELEMS", raising=False)
    one_chunk = indexer.forward(None, positions, None, cu_seqlens=cu_seqlens)
    monkeypatch.setenv("QSA_INDEXER_CHUNK_ELEMS", "1")
    many_chunks = indexer.forward(None, positions, None, cu_seqlens=cu_seqlens)
    assert torch.equal(many_chunks, one_chunk)


def test_chunked_selection_with_the_real_projection(monkeypatch):
    """Full indexer on a GPU: many chunks select the same tokens per row as one chunk."""
    if not torch.cuda.is_available():
        pytest.skip("indexer projection needs a CUDA device (TELinear)")

    from megatron.core.transformer.transformer_config import TransformerConfig

    hidden = 64
    config = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=4,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    config.qwen3_8_next_indexer_n_heads = N_HEADS
    config.qwen3_8_next_indexer_kv_heads = 1
    config.qwen3_8_next_indexer_head_dim = 32
    config.qwen3_8_next_indexer_budget = TOKEN_TOPK
    config.qwen3_8_next_indexer_compress_ratio = RATIO
    indexer = Qwen38NextQSAIndexer(config, layer_number=1).cuda()

    cu = torch.tensor([0, *PACKED_LENS]).cumsum(0).to(torch.int32).cuda()
    total = int(cu[-1])
    positions = _packed_positions(cu.cpu(), total).cuda()
    torch.manual_seed(0)
    hidden_states = torch.randn(total, hidden, device="cuda", dtype=torch.bfloat16)
    rotary_dim = 8
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cuda") / rotary_dim))
    freqs = torch.outer(torch.arange(total, dtype=torch.float32, device="cuda"), inv_freq)
    rotary_pos_emb = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]

    with torch.no_grad():
        monkeypatch.setenv("QSA_INDEXER_CHUNK_ELEMS", str(1 << 40))
        one_chunk = indexer(hidden_states, positions, rotary_pos_emb, cu_seqlens=cu)
        monkeypatch.setenv("QSA_INDEXER_CHUNK_ELEMS", "1")
        many_chunks = indexer(hidden_states, positions, rotary_pos_emb, cu_seqlens=cu)

    assert many_chunks.shape == one_chunk.shape
    # Blocks with equal scores may come out of top-k in another order; the attention only uses the set.
    assert torch.equal(many_chunks.sort(dim=-1).values, one_chunk.sort(dim=-1).values)


def _bitmap_all_rows_at_once(selection, layout, ratio, seq):
    """The attention's block bitmap, scattered in one go as before chunking."""
    blk_base = layout.token_block_start.to(torch.int32)
    tok_base = layout.token_start.to(torch.int32)
    num_blocks = layout.num_blocks
    sel_bitmap = torch.zeros(seq, num_blocks, dtype=torch.uint8, device=selection.device)
    valid = selection >= 0
    rows = torch.arange(seq, device=selection.device).unsqueeze(1).expand_as(selection)
    blk = blk_base.unsqueeze(1).long() + (selection - tok_base.unsqueeze(1)).div(ratio, rounding_mode="floor")
    sel_bitmap[rows[valid], blk[valid].long().clamp_(0, num_blocks - 1)] = 1
    return sel_bitmap


def test_chunked_block_bitmap_equals_all_rows_at_once():
    attention = pytest.importorskip("miles_plugins.models.qwen3_8_next.ops.attention")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # The attention scatters max(1024, 2^24 // width) rows at a time: this width makes it 1024 rows,
    # so 2100 rows are three chunks, the last one partial.
    width = (1 << 24) // 1024 + 1
    lens = [1100, 3, 997]
    cu = torch.tensor([0, *lens]).cumsum(0).to(torch.int32)
    seq = int(cu[-1])
    positions = _packed_positions(cu, seq).to(device)
    cu = cu.to(device)
    seq_start = torch.arange(seq, device=device) - positions

    # Indices in each row's own sequence, at or before the row, as the attention passes them; some unused.
    g = torch.Generator(device=device).manual_seed(0)
    offsets = (torch.rand(seq, width, device=device, generator=g) * (positions + 1).unsqueeze(1)).long()
    selection = (seq_start.unsqueeze(1) + offsets).to(torch.int32)
    unused = torch.rand(seq, width, device=device, generator=g) < 0.3
    selection = selection.masked_fill(unused, -1)
    del offsets, unused

    fake_self = SimpleNamespace(compress_ratio=RATIO, _qsa_cu_seqlens=cu)
    sel_bitmap, *_ = attention.Qwen38NextAttention._publish_block_form(fake_self, selection, positions, seq_start, seq)

    layout = PackedBlockLayout(cu, positions, RATIO)
    expected = _bitmap_all_rows_at_once(selection, layout, RATIO, seq)
    assert sel_bitmap.shape == (seq, layout.num_blocks)
    assert torch.equal(sel_bitmap, expected)
    assert int(sel_bitmap.sum()) > 0
