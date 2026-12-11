"""
Tests for `apply_filters`, which controls whether the source filter
stack (typically CTF) is used in `BatchedRotCov2D` and `FSPCABasis`.

`BatchedRotCov2D` applies filters by default.
`FSPCABasis` (and so `RIRClass2D` and the class averaging sources)
defaults to no filter correction.
"""

import numpy as np
import pytest

import aspire.classification.rir_class2d as rir_module
from aspire.basis import FFBBasis2D, FSPCABasis
from aspire.classification import RIRClass2D
from aspire.covariance import BatchedRotCov2D
from aspire.denoising import LegacyClassAvgSource
from aspire.noise import WhiteNoiseAdder
from aspire.operators import RadialCTFFilter
from aspire.source import ArrayImageSource, Simulation

SEED = 1234
L = 16
N = 128
DTYPE = np.float64
NOISE_VAR = 0.01


@pytest.fixture(scope="module")
def srcs():
    """
    Return a cached CTF source and an equivalent source with no filters.
    """
    ctf = RadialCTFFilter(defocus=np.linspace(8000, 20000, 4))
    src = Simulation(
        L=L,
        n=N,
        filter_stack=ctf,
        pixel_size=5,
        offsets=0,
        amplitudes=1,
        noise_adder=WhiteNoiseAdder(var=NOISE_VAR),
        dtype=DTYPE,
        rng=SEED,
    ).cache()

    # Same images, but no `filter_stack`.
    src_no_filters = ArrayImageSource(src.images[:], pixel_size=src.pixel_size)
    assert src_no_filters.filter_stack is None

    return src, src_no_filters


@pytest.fixture(scope="module")
def basis():
    return FFBBasis2D(L, dtype=DTYPE)


def _mean_covar(cov2d):
    mean = cov2d.get_mean()
    covar = cov2d.get_covar(mean_coef=mean, noise_var=NOISE_VAR)
    return mean.asnumpy(), covar


def test_cov2d_apply_filters_default(srcs, basis):
    """
    `BatchedRotCov2D` should apply filters by default.
    """
    src, _ = srcs
    cov2d = BatchedRotCov2D(src, basis)
    assert cov2d.apply_filters is True
    assert len(cov2d.ctf_basis) == len(src.filter_stack)


def test_cov2d_ignore_filters(srcs, basis):
    """
    `apply_filters=False` should match a source without filters,
    and differ from applying the filters.
    """
    src, src_no_filters = srcs

    cov2d_off = BatchedRotCov2D(src, basis, apply_filters=False)
    assert len(cov2d_off.ctf_basis) == 1
    np.testing.assert_array_equal(cov2d_off.ctf_idx, 0)

    mean_off, covar_off = _mean_covar(cov2d_off)
    mean_nf, covar_nf = _mean_covar(BatchedRotCov2D(src_no_filters, basis))
    mean_on, _ = _mean_covar(BatchedRotCov2D(src, basis))

    np.testing.assert_allclose(mean_off, mean_nf)
    for blk_off, blk_nf in zip(covar_off, covar_nf):
        np.testing.assert_allclose(blk_off, blk_nf)

    assert not np.allclose(mean_off, mean_on)


def test_fspca_apply_filters(srcs, basis):
    """
    `FSPCABasis` should default to ignoring filters,
    matching a source without filters,
    and differ when `apply_filters=True`.
    """
    src, src_no_filters = srcs

    # Denoising drops non-positive eigenvalue components, which can
    # change the number of components.  Disable it to compare eigvals.
    kw = dict(basis=basis, noise_var=NOISE_VAR, denoise_coefs=False)

    fspca_default = FSPCABasis(src, **kw)
    assert fspca_default.apply_filters is False

    fspca_nf = FSPCABasis(src_no_filters, **kw)
    np.testing.assert_allclose(fspca_default.eigvals, fspca_nf.eigvals)
    np.testing.assert_allclose(
        fspca_default.mean_coef_est.asnumpy(), fspca_nf.mean_coef_est.asnumpy()
    )

    fspca_on = FSPCABasis(src, apply_filters=True, **kw)
    assert fspca_on.apply_filters is True
    assert not np.allclose(fspca_default.eigvals, fspca_on.eigvals)


class _StopBuild(Exception):
    pass


@pytest.fixture
def captured_fspca_kwargs(monkeypatch):
    """
    Replace `FSPCABasis` in `rir_class2d` with a stub that records
    its kwargs and stops `classify` early.
    """
    captured = {}

    def stub(*args, **kwargs):
        captured.update(kwargs)
        raise _StopBuild()

    monkeypatch.setattr(rir_module, "FSPCABasis", stub)
    return captured


@pytest.mark.parametrize("apply_filters", [None, False, True])
def test_rir_passes_apply_filters(srcs, captured_fspca_kwargs, apply_filters):
    """
    `RIRClass2D` should pass `fspca_apply_filters` to `FSPCABasis`,
    defaulting to `False`.
    """
    src, _ = srcs
    kwargs = {}
    if apply_filters is not None:
        kwargs["fspca_apply_filters"] = apply_filters

    rir = RIRClass2D(
        src, fspca_components=50, bispectrum_components=40, rng=SEED, **kwargs
    )
    with pytest.raises(_StopBuild):
        rir.classify()

    expected = bool(apply_filters)  # None -> default False
    assert captured_fspca_kwargs["apply_filters"] is expected


def test_legacy_class_avg_src_no_filters(captured_fspca_kwargs):
    """
    `LegacyClassAvgSource` should build its FSPCA basis without filters.
    """
    # Legacy configuration requires at least 300 images (bispectrum components).
    # Images are never used because the FSPCA build is stubbed.
    n = 320
    src = ArrayImageSource(np.zeros((n, L, L), dtype=DTYPE), pixel_size=5)
    src.filter_stack = RadialCTFFilter(defocus=np.linspace(8000, 20000, 4))
    src.filter_indices = np.arange(n) % 4

    avgs = LegacyClassAvgSource(src, n_nbor=5)
    assert avgs.classifier.fspca_apply_filters is False

    with pytest.raises(_StopBuild):
        avgs.classifier.classify()
    assert captured_fspca_kwargs["apply_filters"] is False
