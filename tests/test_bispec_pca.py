"""
Tests for the batched sampled bispectrum and randomized PCA in
`aspire.classification.bispec_pca`, checked against the legacy
reference implementations.
"""

import numpy as np
import pytest

from aspire.classification.bispec_pca import (
    BispectrumOperator,
    DenseOperator,
    bispectrum_triples,
    compressed_features,
    randomized_svd,
    sample_bispectrum_triples,
    sampled_bispectrum,
)
from aspire.classification.legacy_implementations import (
    _bispec_2drot_large,
    _bispec_operator_1,
    _pca_y,
)

SEED = 1234

# Batch sizes to check results are independent of blocking.
BATCH_SIZES = [None, 1, 37]


def _random_matrix(shape, cplx, seed=SEED):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape)
    if cplx:
        x = x + 1j * rng.standard_normal(shape)
    return x


@pytest.fixture(scope="module")
def bispec_problem():
    """
    Small synthetic problem: complex coefficients (n_comp, n_img) with
    decaying eigenvalues, grouped by angular frequency.
    """
    rng = np.random.default_rng(SEED)
    n_comp = 120
    freqs = np.sort(rng.integers(0, 15, size=n_comp))
    eigval = np.sort(rng.exponential(size=n_comp))[::-1] + 0j

    def coef(n_img):
        c = rng.standard_normal((n_comp, n_img)) + 1j * rng.standard_normal(
            (n_comp, n_img)
        )
        return c * np.sqrt(eigval.real)[:, None]

    return freqs, eigval, coef


def test_triples_match_legacy_operator():
    """
    Triples enumerate the rows of the legacy sparse operators, in order.
    """
    freqs = np.random.default_rng(SEED).integers(0, 12, size=80)
    o1, o2 = _bispec_operator_1(freqs)
    triples = bispectrum_triples(freqs)

    assert triples.shape == (o1.shape[0], 3)
    rows = np.arange(len(triples))
    O1 = np.zeros(o1.shape)
    O2 = np.zeros(o2.shape)
    for col, sign in zip(triples.T, (1, 1, -1)):
        O1[rows, col] += 1
        O2[rows, col] += sign

    np.testing.assert_array_equal(O1, o1.toarray())
    np.testing.assert_array_equal(O2, o2.toarray())
    np.testing.assert_array_equal(
        freqs[triples[:, 0]] + freqs[triples[:, 1]], freqs[triples[:, 2]]
    )


def test_triples_empty():
    """
    No frequency triples exist, return an empty (0, 3) array.
    """
    triples = bispectrum_triples(np.array([0, 1, 1, 2]))
    assert triples.shape == (0, 3)


def test_bispectrum_operator_matches_legacy_features(bispec_problem):
    """
    Generated feature blocks equal the legacy exp/log construction.
    """
    freqs, _, make_coef = bispec_problem
    coef = make_coef(50)
    nz = freqs != 0
    coef, freqs = coef[nz], freqs[nz]

    o1, o2 = _bispec_operator_1(freqs)
    phase = np.angle(coef)
    legacy = np.exp(o1 * np.log(np.abs(coef) ** (1 / 3)) + 1j * o2 * phase)

    amp = np.abs(coef) ** (1 / 3) * np.exp(1j * phase)
    op = BispectrumOperator(amp, bispectrum_triples(freqs), batch_size=7)
    dense = op.matmat(np.eye(coef.shape[1]))

    np.testing.assert_allclose(dense, legacy, rtol=1e-12)


@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("cplx", [True, False], ids=["complex", "real"])
@pytest.mark.parametrize("shape", [(200, 90), (90, 200)], ids=["tall", "wide"])
def test_randomized_svd_matches_pca_y(shape, cplx, batch_size):
    """
    `randomized_svd` reproduces legacy `_pca_y` for the same rng.
    """
    x = _random_matrix(shape, cplx)
    k = 12

    u0, s0, v0 = _pca_y(x, k, rng=SEED)
    u1, s1, v1 = randomized_svd(DenseOperator(x, batch_size=batch_size), k, rng=SEED)

    np.testing.assert_allclose(s1, s0, rtol=1e-10)
    np.testing.assert_allclose(u1, u0, atol=1e-10)
    np.testing.assert_allclose(v1, v0, atol=1e-10)


def test_randomized_svd_reconstruction():
    """
    A low rank matrix is reconstructed, accepting a plain array.
    """
    rng = np.random.default_rng(SEED)
    x = (rng.standard_normal((60, 5)) + 1j * rng.standard_normal((60, 5))) @ (
        rng.standard_normal((5, 80)) + 1j * rng.standard_normal((5, 80))
    )
    u, s, v = randomized_svd(x, 5, rng=SEED)
    np.testing.assert_allclose((u * s) @ v.conj(), x, atol=1e-10)


@pytest.mark.parametrize("shape", [(200, 90), (90, 200)], ids=["tall", "wide"])
def test_compressed_features_matches_legacy_pca(shape):
    """
    `compressed_features` equals the legacy `_pca_y` post processing.
    """
    M = _random_matrix(shape, True)
    k = 12

    u, s, v = _pca_y(M, k, rng=SEED)
    coef_b = s[:, None] * np.conj(v)
    coef_b_r = np.conj(u.T) @ np.conj(M)
    coef_b /= np.linalg.norm(coef_b, axis=0)
    coef_b_r /= np.linalg.norm(coef_b_r, axis=0)

    b, b_r = compressed_features(DenseOperator(M, batch_size=17), k, rng=SEED)

    np.testing.assert_allclose(b, coef_b, atol=1e-10)
    np.testing.assert_allclose(b_r, coef_b_r, atol=1e-10)


# (n_img, sample_n): more sampled features than images, and fewer.
@pytest.mark.parametrize("n_img, sample_n", [(300, 4000), (2000, 1000)])
@pytest.mark.parametrize("batch_size", [None, 64])
def test_sampled_bispectrum_matches_legacy(bispec_problem, n_img, sample_n, batch_size):
    """
    `sampled_bispectrum` reproduces legacy `_bispec_2drot_large`
    for the same rng.
    """
    freqs, eigval, make_coef = bispec_problem
    coef = make_coef(n_img)

    b0, r0 = _bispec_2drot_large(coef, freqs, eigval, 1 / 3, sample_n, rng=SEED)
    b1, r1 = sampled_bispectrum(
        coef, freqs, eigval, 1 / 3, sample_n, rng=SEED, batch_size=batch_size
    )

    assert b1.shape == b0.shape
    np.testing.assert_allclose(b1, b0, atol=1e-10)
    np.testing.assert_allclose(r1, r0, atol=1e-10)


def test_sampled_bispectrum_n_components(bispec_problem):
    """
    `n_components` sets the number of compressed features.
    """
    freqs, eigval, make_coef = bispec_problem
    b, r = sampled_bispectrum(
        make_coef(100), freqs, eigval, 1 / 3, 1000, n_components=42, rng=SEED
    )
    assert b.shape == r.shape == (42, 100)
    np.testing.assert_allclose(np.linalg.norm(b, axis=0), 1)
    np.testing.assert_allclose(np.linalg.norm(r, axis=0), 1)


def test_sample_triples_skips_nonpositive_eigvals(bispec_problem):
    """
    Components with zero eigenvalues are never sampled.
    """
    freqs, eigval, _ = bispec_problem
    eigval = eigval.copy()
    eigval[::3] = 0

    triples = sample_bispectrum_triples(freqs, eigval, 1 / 3, 10**6, rng=SEED)

    assert len(triples) > 0
    assert np.all(eigval[triples] != 0)


def test_sampled_bispectrum_no_features(bispec_problem):
    """
    When no features are sampled, return empty arrays.
    """
    freqs, eigval, make_coef = bispec_problem
    b, r = sampled_bispectrum(
        make_coef(10), freqs, np.zeros_like(eigval), 1 / 3, 1000, rng=SEED
    )
    assert b.shape == r.shape == (0, 10)


def test_sampled_bispectrum_zero_coef():
    """
    A zero coefficient raises, as in the legacy code.
    """
    with pytest.raises(ValueError, match="coef_norm should not be -inf"):
        sampled_bispectrum(
            coef=np.arange(10)[:, None],
            freqs=np.arange(1, 11),
            eigval=np.arange(10),
            alpha=1 / 3,
            sample_n=4000,
        )
