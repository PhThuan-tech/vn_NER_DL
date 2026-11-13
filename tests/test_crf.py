"""Test giai đoạn 2: CRF tự cài đặt phải cho kết quả giống thư viện torchcrf.  Chạy: python -m pytest -q

Cách kiểm tra: tạo hai CRF với CÙNG tham số (start, end, transitions), cho cùng emissions/tags/mask ngẫu nhiên,
rồi so loss (NLL) và đường đi Viterbi. Ngoài ra kiểm tra thêm bằng cách liệt kê MỌI chuỗi nhãn (vét cạn)
trên bài toán nhỏ: log Z và chuỗi tốt nhất của ta phải khớp kết quả vét cạn, nên test không chỉ dựa vào torchcrf.
"""
import itertools

import pytest
import torch

from src.bilstm_crf.crf import CRF

K = 5  # số nhãn dùng trong test


def _random_batch(B=4, T=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    emissions = torch.randn(B, T, K, generator=g)
    tags = torch.randint(0, K, (B, T), generator=g)
    lengths = torch.tensor([T, 3, 1, 5])[:B]                         # độ dài thật khác nhau, gồm câu chỉ 1 từ
    mask = torch.arange(T).unsqueeze(0) < lengths.unsqueeze(1)
    return emissions, tags, mask


def _crf_with_random_params(seed=1):
    torch.manual_seed(seed)
    crf = CRF(K)
    for p in crf.parameters():
        torch.nn.init.normal_(p, std=1.0)                            # tham số lớn để test chặt hơn
    return crf


def test_nll_is_nonnegative_and_finite():
    crf = _crf_with_random_params()
    em, tags, mask = _random_batch()
    nll = crf.neg_log_likelihood(em, tags, mask, reduction="none")
    assert nll.shape == (4,) and torch.isfinite(nll).all() and (nll >= -1e-5).all()


def test_matches_brute_force_on_tiny_problem():
    """Vét cạn mọi K^n chuỗi nhãn: log Z và chuỗi tốt nhất phải khớp thuật toán forward/Viterbi."""
    crf = _crf_with_random_params(seed=3)
    n = 4
    em = torch.randn(1, n, K)
    mask = torch.ones(1, n, dtype=torch.bool)

    def score(seq):
        s = crf.start_transitions[seq[0]] + em[0, 0, seq[0]]
        for t in range(1, n):
            s = s + crf.transitions[seq[t - 1], seq[t]] + em[0, t, seq[t]]
        return s + crf.end_transitions[seq[-1]]

    all_seqs = list(itertools.product(range(K), repeat=n))
    scores = torch.stack([score(s) for s in all_seqs])
    brute_log_z = torch.logsumexp(scores, dim=0)
    brute_best = list(all_seqs[int(scores.argmax())])

    assert torch.allclose(crf._log_partition(em, mask)[0], brute_log_z, atol=1e-4)
    assert crf.decode(em, mask)[0] == brute_best


def test_matches_torchcrf():
    torchcrf = pytest.importorskip("torchcrf")
    ours = _crf_with_random_params()
    ref = torchcrf.CRF(K, batch_first=True)
    with torch.no_grad():                                           # copy tham số để hai bên giống hệt nhau
        ref.start_transitions.copy_(ours.start_transitions)
        ref.end_transitions.copy_(ours.end_transitions)
        ref.transitions.copy_(ours.transitions)

    em, tags, mask = _random_batch()
    our_nll = ours.neg_log_likelihood(em, tags, mask, reduction="none")
    ref_nll = -ref(em, tags, mask=mask, reduction="none")           # torchcrf trả log-likelihood (dương)
    assert torch.allclose(our_nll, ref_nll, atol=1e-4)
    assert ours.decode(em, mask) == ref.decode(em, mask=mask)


def test_gradients_flow_and_loss_decreases_with_training():
    """CRF phải học được: sau vài bước tối ưu, NLL trên một batch cố định giảm rõ rệt."""
    crf = CRF(K)
    em, tags, mask = _random_batch(seed=5)
    em = em.clone().requires_grad_(False)
    opt = torch.optim.Adam(crf.parameters(), lr=0.1)
    first = crf.neg_log_likelihood(em, tags, mask).item()
    for _ in range(50):
        opt.zero_grad()
        loss = crf.neg_log_likelihood(em, tags, mask)
        loss.backward()
        opt.step()
    assert loss.item() < first
    assert crf.transitions.grad is not None


def test_padding_does_not_change_the_result():
    """Thêm ô đệm vào cuối câu không được làm đổi loss hay đường đi của câu đó."""
    crf = _crf_with_random_params(seed=7)
    em, tags, mask = _random_batch(B=1, T=5, seed=9)
    mask = torch.ones(1, 5, dtype=torch.bool)
    base_nll = crf.neg_log_likelihood(em, tags, mask, reduction="none")
    base_path = crf.decode(em, mask)

    em_pad = torch.cat([em, torch.randn(1, 3, K)], dim=1)           # 3 ô đệm, emission rác
    tags_pad = torch.cat([tags, torch.zeros(1, 3, dtype=torch.long)], dim=1)
    mask_pad = torch.cat([mask, torch.zeros(1, 3, dtype=torch.bool)], dim=1)
    assert torch.allclose(crf.neg_log_likelihood(em_pad, tags_pad, mask_pad, reduction="none"), base_nll, atol=1e-5)
    assert crf.decode(em_pad, mask_pad) == base_path
