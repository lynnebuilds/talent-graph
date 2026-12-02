# -*- coding: utf-8 -*-
"""Unit tests for CPU Embedding Engine"""

import time

import numpy as np

from src.core.embedding import get_embedding_engine


def test_embedding_shape_and_norm():
    engine = get_embedding_engine()
    vec = engine.embed_text("无领导小组讨论人才评估")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (512,)
    assert vec.dtype == np.float32

    # 模长应近似为 1.0 (归一化)
    norm = np.linalg.norm(vec)
    assert abs(norm - 1.0) < 1e-4


def test_batch_embedding_and_similarity():
    engine = get_embedding_engine()
    texts = [
        "我们需要制定一个详细的线上营销策略",
        "线上营销方案和推广计划至关重要",
        "今天中午吃什么外卖好呢",
    ]
    vecs = engine.embed_texts(texts)
    assert vecs.shape == (3, 512)

    # 前两条高度语义相关，相似度应显著高于第三条无关内容
    sim_1_2 = engine.cosine_similarity(vecs[0], vecs[1])
    sim_1_3 = engine.cosine_similarity(vecs[0], vecs[2])
    assert sim_1_2 > sim_1_3
    assert sim_1_2 > 0.2


def test_find_most_similar():
    engine = get_embedding_engine()
    query = "降低产品生产与运营成本"
    candidates = [
        "提升员工福利待遇",
        "削减开支以降低产品成本和经营开销",
        "开展海外品牌营销推广",
        "招募研发算法工程师",
    ]
    results = engine.find_most_similar(query, candidates, top_k=2)
    assert len(results) == 2
    # 最匹配的应是 candidate 1 (削减开支以降低产品成本...)
    top_idx, top_score = results[0]
    assert top_idx == 1
    assert top_score > 0.2


def test_embedding_performance_benchmark():
    """测试纯 CPU 向量计算耗时（兼容真实 ONNX BGE 神经网络与离线 native 兜底）"""
    engine = get_embedding_engine()
    text = "在本次讨论中，2号候选人提出了清晰的目标拆解路径，并协调了团队分歧达成共识。"

    # 预热
    engine.embed_text(text)

    n_samples = 64
    # 1. 批量推理吞吐（生产高频路径）
    batch_texts = [f"批量测试文本 {i} " + text for i in range(n_samples)]
    t0 = time.perf_counter()
    engine.embed_texts(batch_texts)
    batch_avg_ms = (time.perf_counter() - t0) * 1000 / n_samples

    # 2. 单句非命中缓存延迟
    t1 = time.perf_counter()
    for i in range(n_samples):
        engine.embed_text(f"单句测试文本 {i} " + text)
    single_avg_ms = (time.perf_counter() - t1) * 1000 / n_samples

    batch_limit = 4.0 if engine.backend_mode == "onnx" else 2.0
    single_limit = 8.0 if engine.backend_mode == "onnx" else 2.0
    print(
        f"\nEmbedding ({engine.backend_mode}) latency: "
        f"batch={batch_avg_ms:.3f}ms/text, single={single_avg_ms:.3f}ms/text"
    )
    assert batch_avg_ms < batch_limit, f"Batch latency {batch_avg_ms:.3f}ms exceeded {batch_limit}ms ({engine.backend_mode})"
    assert single_avg_ms < single_limit, f"Single latency {single_avg_ms:.3f}ms exceeded {single_limit}ms ({engine.backend_mode})"


def test_compute_similarity():
    """测试 compute_similarity 兼容单/多向量点乘"""
    engine = get_embedding_engine()
    q = engine.embed_text("制定预算方案")
    docs = [
        engine.embed_text("制定资金预算与开支方案"),
        engine.embed_text("中午去吃汉堡"),
    ]
    sims = engine.compute_similarity(q, docs)
    assert isinstance(sims, np.ndarray)
    assert len(sims) == 2
    assert sims[0] > sims[1]


def test_synonym_alignment_and_jump_distance():
    """验证跨表述同义词根对齐与 V5 节点序列语义跳跃距离"""
    engine = get_embedding_engine()
    v1 = engine.embed_text("裁员降本")
    v2 = engine.embed_text("优化人力与削减成本")
    v3 = engine.embed_text("今天天气晴朗适合郊游")
    assert engine.cosine_similarity(v1, v2) > 0.35
    assert engine.cosine_similarity(v1, v2) > engine.cosine_similarity(v1, v3)

    jump = engine.compute_sequence_jump_distance(["削减运营成本", "拓展海外高端品牌形象", "升级数字化风控系统"])
    assert jump > 0.5


def test_embedding_generic_openai_compatible_api_without_dashscope(monkeypatch):
    """验证 Embedding api 模式使用通用 OpenAI 兼容端点，完全去除 DashScope 依赖"""
    from unittest.mock import MagicMock, patch

    from configs.settings import Settings
    from src.core.embedding import EmbeddingEngine

    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    settings = Settings(
        _env_file=None,
        embedding_provider="api",
        embedding_api_base_url="https://custom-relay.test/v1/",
        embedding_api_key="sk-custom-emb-key",
        embedding_api_model="bge-m3-relay",
    )
    engine = EmbeddingEngine(settings=settings)
    assert engine.backend_mode == "api"

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "data": [{"index": 0, "embedding": [1.0] * 512}],
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.post.return_value = mock_resp

    with patch("src.core.embedding.httpx.Client", return_value=mock_client):
        vec = engine.embed_text("测试通用向量中转站")

    assert vec.shape == (512,)
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert call_args.args[0] == "https://custom-relay.test/v1/embeddings"
    assert call_args.kwargs["headers"]["Authorization"] == "Bearer sk-custom-emb-key"
    assert call_args.kwargs["json"]["model"] == "bge-m3-relay"



