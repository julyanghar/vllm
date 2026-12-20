# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder
from vllm.v1.attention.backends.triton_attn_diffkv import (
    TritonAttentionDiffKVMetadataBuilder,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode


def _build(
    monkeypatch,
    builder_cls,
    capability,
    num_kv_heads,
    query_lens,
    max_num_seqs=16,
    num_speculative_tokens=None,
    parallel_drafting=False,
    kv_quant_mode=KVQuantMode.NONE,
    length_aware=False,
    seq_lens=None,
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap == capability
    )
    monkeypatch.setattr(current_platform, "num_compute_units", lambda: 188)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 8,
            get_num_kv_heads=lambda _: num_kv_heads,
            get_head_size=lambda: 128,
            rswa_window=None,
        ),
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        attention_config=SimpleNamespace(
            triton_attn_length_aware_split_kv=length_aware
        ),
        speculative_config=(
            None
            if num_speculative_tokens is None
            else SimpleNamespace(
                num_speculative_tokens=num_speculative_tokens,
                speculator_config=SimpleNamespace(parallel_drafting=parallel_drafting),
            )
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
        ),
    )
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=num_kv_heads,
        head_size=128,
        dtype=torch.bfloat16,
        kv_quant_mode=kv_quant_mode,
    )
    builder = builder_cls(spec, ["layer.0"], config, "cpu")
    if seq_lens is None:
        seq_lens = [128] * len(query_lens)
    batch = BatchSpec(seq_lens=seq_lens, query_lens=query_lens)
    metadata = builder.build(0, create_common_attn_metadata(batch, 16, "cpu"))
    assert metadata.softmax_segm_output.shape[2] == metadata.num_par_softmax_segments
    assert metadata.softmax_segm_max.shape[0] >= sum(query_lens)
    # DiffKV re-allocates the output; it must stay sized like the base buffers.
    assert builder.softmax_segm_output.shape[0] == builder.softmax_segm_max.shape[0]
    assert (
        metadata.softmax_segm_output.data_ptr()
        == builder.softmax_segm_output.data_ptr()
    )
    return builder, metadata


BUILDERS = [TritonAttentionMetadataBuilder, TritonAttentionDiffKVMetadataBuilder]


# Verify batches: the 64-segment scratch holds min(11, max_num_seqs) * (1 + K)
# rows, and its 16-segment view covers every 3D-eligible sequence. 64 segments
# follow the request count, not Q blocks: on SM12.0 they stay faster for verify
# batches up to 11 requests (22 Q blocks at K=3).
@pytest.mark.parametrize("builder_cls", BUILDERS)
@pytest.mark.parametrize(
    "max_num_seqs,num_speculative_tokens,num_seqs,rows,segments",
    [
        (16, 3, 10, 44, 64),
        (16, 3, 11, 44, 64),
        (16, 3, 12, 44, 16),
        (16, 3, 16, 44, 16),
        (1, 5, 1, 6, 64),
    ],
)
def test_split_k_segment_rows_cover_verify_queries(
    monkeypatch,
    builder_cls,
    max_num_seqs,
    num_speculative_tokens,
    num_seqs,
    rows,
    segments,
):
    builder, metadata = _build(
        monkeypatch,
        builder_cls,
        (12, 0),
        1,
        [1 + num_speculative_tokens] * num_seqs,
        max_num_seqs,
        num_speculative_tokens,
    )
    assert builder.softmax_segm_max.shape[:2] == (rows, 8)
    assert metadata.num_par_softmax_segments == segments


# Without SM12.0 64-segment reuse, the scratch holds exactly
# min(seq_threshold_3D, max_num_seqs) * query_len rows for split-K query_lens.
@pytest.mark.parametrize(
    "num_speculative_tokens,parallel_drafting,max_num_seqs,rows",
    [
        (None, False, 8, 8),
        (4, False, 8, 40),
        (7, False, 8, 64),
        (8, False, 8, 64),
        (3, True, 8, 56),
        (4, True, 8, 64),
        (5, False, 1, 6),
    ],
)
@pytest.mark.parametrize(
    "kv_quant_mode", [KVQuantMode.NONE, KVQuantMode.INT4_PER_TOKEN_HEAD]
)
def test_split_k_scratch_rows_follow_speculative_config(
    monkeypatch,
    num_speculative_tokens,
    parallel_drafting,
    max_num_seqs,
    rows,
    kv_quant_mode,
):
    # The INT4 launcher never runs multi-query split-K.
    if kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        rows = max_num_seqs
    builder, _ = _build(
        monkeypatch,
        TritonAttentionMetadataBuilder,
        (9, 0),
        1,
        [1],
        max_num_seqs,
        num_speculative_tokens,
        parallel_drafting,
        kv_quant_mode,
    )
    assert builder.softmax_segm_output.shape == (rows, 8, 16, 128)
    assert builder.softmax_segm_max.shape == (rows, 8, 16)
    assert builder.softmax_segm_expsum.shape == (rows, 8, 16)


# Length-aware split-KV: only single-query decode above seq_threshold_3D gets
# the longer scratch view (16 segments, a row per request) and
# unsplit_len = cdiv(total * H_kv, 128), or 2**31 - 1 when no sequence is
# longer; the builder's own buffers keep their rows.
@pytest.mark.parametrize(
    "seq_lens,unsplit_len",
    [
        ([128] * 16 + [16384], (128 * 16 + 16384) * 8 // 128),
        ([4096] * 64, 2**31 - 1),
    ],
)
def test_length_aware_split_decode_above_threshold(monkeypatch, seq_lens, unsplit_len):
    builder, metadata = _build(
        monkeypatch,
        TritonAttentionMetadataBuilder,
        (8, 9),
        8,
        [1] * len(seq_lens),
        max_num_seqs=64,
        length_aware=True,
        seq_lens=seq_lens,
    )
    assert builder.seq_threshold_3D == 128 // 8
    assert builder.softmax_segm_max.shape[0] == 128 // 8
    assert metadata.softmax_segm_max.shape[0] == 64
    assert metadata.unsplit_len is builder.unsplit_len
    assert metadata.unsplit_len.item() == unsplit_len


# Multi-query steps (16 requests x 8 tokens do not fit the 16 rows, so they
# stay 2D) and decode at or below the threshold see the usual scratch.
def test_length_aware_split_keeps_scratch_elsewhere(monkeypatch):
    builder, _ = _build(
        monkeypatch,
        TritonAttentionMetadataBuilder,
        (8, 9),
        8,
        [1] * 4,
        max_num_seqs=64,
        length_aware=True,
    )
    for query_lens in ([8] * 16, [1] * 16):
        batch = BatchSpec(seq_lens=[128] * len(query_lens), query_lens=query_lens)
        metadata = builder.build(0, create_common_attn_metadata(batch, 16, "cpu"))
        assert metadata.softmax_segm_max.shape[0] == 128 // 8
        assert metadata.unsplit_len is None


# The INT4 launcher and the DiffKV kernel keep their own 2D/3D choice, and
# batch-invariant mode never runs 3D: no length-aware state or extra scratch.
@pytest.mark.parametrize(
    "builder_cls,kv_quant_mode,batch_invariant",
    [
        (TritonAttentionMetadataBuilder, KVQuantMode.INT4_PER_TOKEN_HEAD, False),
        (TritonAttentionDiffKVMetadataBuilder, KVQuantMode.NONE, False),
        (TritonAttentionMetadataBuilder, KVQuantMode.NONE, True),
    ],
)
def test_length_aware_split_skips_unsupported(
    monkeypatch, builder_cls, kv_quant_mode, batch_invariant
):
    if batch_invariant:
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    builder, metadata = _build(
        monkeypatch,
        builder_cls,
        (8, 9),
        8,
        [1] * 4,
        max_num_seqs=64,
        kv_quant_mode=kv_quant_mode,
        length_aware=True,
    )
    assert builder.unsplit_len is None
    assert builder.softmax_segm_max.untyped_storage().nbytes() == 16 * 8 * 16 * 4
