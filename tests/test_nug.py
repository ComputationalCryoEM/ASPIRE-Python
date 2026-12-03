import numpy as np
import pytest

from aspire.abinitio import CommonlineNUG, compare_rots_sym, g_sync
from aspire.abinitio.commonline_nug import (
    _C1EqualityConstraints,
    _FejerConstraints,
    _QuaternionConstraints,
    _RepresentationBlocks,
    _SymmetricEqualityConstraints,
)
from aspire.downloader import emdb_2660
from aspire.numeric import xp
from aspire.source import Simulation
from aspire.utils import Rotation, mean_aligned_angular_distance
from aspire.volume import (
    AsymmetricVolume,
    CnSymmetricVolume,
    DnSymmetricVolume,
    TSymmetricVolume,
)

DTYPE = [np.float64, np.float32]
RESOLUTION = [48, 49]
SEED = 1980


@pytest.fixture(params=DTYPE, ids=lambda x: f"dtype={x}", scope="module")
def dtype(request):
    return request.param


@pytest.fixture(params=RESOLUTION, ids=lambda x: f"resolution={x}", scope="module")
def resolution(request):
    return request.param


@pytest.fixture(scope="module")
def offsets(request):
    return request.param


@pytest.fixture(scope="module")
def symmetry(request):
    return request.param


############
# Fixtures #
############


@pytest.fixture(scope="module")
def volume(symmetry, resolution, dtype):
    if symmetry == "C1":
        vol = emdb_2660().astype(dtype).downsample(resolution)
    if symmetry == "C3":
        vol = CnSymmetricVolume(
            L=resolution, order=3, C=1, K=100, dtype=dtype, rng=SEED
        ).generate()
    if symmetry == "C4":
        vol = CnSymmetricVolume(
            L=resolution, order=4, C=1, K=100, dtype=dtype, rng=SEED
        ).generate()
    if symmetry == "D3":
        vol = DnSymmetricVolume(
            L=resolution, order=3, C=1, K=100, dtype=dtype, rng=SEED
        ).generate()
    if symmetry == "D4":
        vol = DnSymmetricVolume(
            L=resolution, order=4, C=1, K=100, dtype=dtype, rng=SEED
        ).generate()
    return vol


@pytest.fixture(scope="module")
def source(offsets, volume):
    src = Simulation(
        n=35,
        vols=volume,
        offsets=offsets,
        amplitudes=1,
        rng=SEED,
    ).cache()  # Precompute image stack
    return src


@pytest.fixture(scope="module")
def orient_est(request, source, offsets):
    max_iter, pr_iters = request.param

    max_shift = 0
    shift_step = 1
    if offsets is None:
        max_shift = 0.30
        shift_step = 0.5

    orient_est = CommonlineNUG(
        source,
        max_shift=max_shift,
        shift_step=shift_step,
        max_iter=max_iter,
        pr_iters=pr_iters,
        verbose=False,
        rng=SEED,
    )
    orient_est.estimate_rotations()
    return orient_est


#########
# Tests #
#########


@pytest.mark.parametrize("Volume", [CnSymmetricVolume, DnSymmetricVolume])
def test_smoke(dtype, Volume):
    """
    Perform quick smoke test since other tests are expensive.
    This runs through both symmetry cases and the proximal refine
    code path.
    """
    vol = Volume(L=32, order=3, C=1, dtype=dtype, rng=SEED).generate()

    src = Simulation(
        n=20,
        vols=vol,
        offsets=0,
        amplitudes=1,
        rng=SEED,
    ).cache()

    orient_est = CommonlineNUG(
        src,
        Lmax=4,
        T=5,
        max_iter=10,
        pr_iters=1,
        S2_grid=50,
        max_shift=0,
        verbose=True,
    )

    rots = orient_est.estimate_rotations()

    assert rots.shape == (src.n, 3, 3)
    assert rots.dtype == dtype


# Narrow the symmetry parametrization to cover each path only once.
@pytest.mark.parametrize("symmetry", ["C1", "C3", "D3"], indirect=True)
def test_dtypes(volume):
    """
    Check input/output dtype and internal precision for asymmetric, cyclic,
    and dihedral NUG paths.
    """
    src = Simulation(
        n=20,
        vols=volume,
        offsets=0,
        amplitudes=1,
        rng=SEED,
    ).cache()

    # Detuned estimator for quick test
    orient_est = CommonlineNUG(
        src,
        max_shift=0,
        Lmax=4,
        T=5,
        S2_grid=50,
        max_iter=2,
        Nstep_yI=1,
        pr_iters=None,
        verbose=False,
    )
    rots = orient_est.estimate_rotations()

    assert orient_est.dtype == src.dtype
    assert all(Ci.dtype == np.float64 for Ci in orient_est.C)
    assert all(Xi.dtype == np.float64 for Xi in orient_est.X_est)
    assert rots.dtype == src.dtype


@pytest.mark.parametrize(
    "symmetry,dtype,resolution,offsets,orient_est",
    [
        # Long PR workflow: one accuracy check per solver or recovery path.
        pytest.param("C1", np.float64, 48, 0, (200, None), marks=pytest.mark.expensive),
        pytest.param(
            "C3", np.float32, 49, None, (200, None), marks=pytest.mark.expensive
        ),
        pytest.param("D3", np.float64, 49, 0, (200, None), marks=pytest.mark.expensive),
        # Manual GPU runs: full ADMM iterations and proximal refinement steps.
        pytest.param("C4", np.float64, 48, 0, (500, 3), marks=pytest.mark.nug),
        pytest.param("D4", np.float64, 48, 0, (500, 5), marks=pytest.mark.nug),
        pytest.param("D3", np.float32, 48, None, (500, 3), marks=pytest.mark.nug),
    ],
    indirect=True,
)
def test_estimate_rotations_accuracy(orient_est):
    """
    Compare estimated rotations to ground truth using the pairwise MSE
    from the publication and the mean aligned angular distance in degrees.
    """
    rotations = orient_est.rotations
    gt_rots = orient_est.src.rotations
    sym_grp = orient_est.sym_grp

    mse = compare_rots_sym(rotations, gt_rots, sym_grp)

    if sym_grp.order > 1:
        gt_rots = g_sync(rotations, gt_rots, sym_grp)
    maad = mean_aligned_angular_distance(rotations, gt_rots)

    assert (
        mse < 0.15 and maad < 10.0
    ), f"Pairwise MSE: {mse} (limit 0.15); MAAD: {maad} (limit 10)"


@pytest.mark.parametrize(
    "symmetry, Volume",
    [
        ("C1", AsymmetricVolume),
        ("C3", CnSymmetricVolume),
        ("D3", DnSymmetricVolume),
    ],
)
def test_recover_rotations_from_ground_truth_X(symmetry, Volume):
    """
    Recover rotations from exact representation matrices without ADMM.
    """
    volume_args = {} if symmetry == "C1" else {"order": 3}
    vol = Volume(L=16, C=1, dtype=np.float64, **volume_args).generate()
    src = Simulation(n=15, vols=vol, offsets=0, amplitudes=1).cache()

    nug = CommonlineNUG(src)
    nug.X_est = nug.form_ground_truth_X(Rotation(src.rotations).angles)
    nug.recover_rotations()

    gt_rots = src.rotations
    if symmetry != "C1":
        gt_rots = g_sync(nug.rotations, gt_rots, symmetry)

    # Estimates should be very close after alignment.
    mean_aligned_angular_distance(nug.rotations, gt_rots, 1e-3)


def test_c1_admm_pair_batching():
    """
    Run C1 ADMM with enough image pairs to require two chunks.
    This is just a smoke test.
    """
    n_img = 46

    # assert we have more pairs than the 1024 batch size.
    assert n_img * (n_img - 1) // 2 > 1024

    vol = emdb_2660().astype(np.float64).downsample(16)
    src = Simulation(n=n_img, vols=vol, offsets=0, rng=SEED).cache()
    estimator = CommonlineNUG(
        src,
        Lmax=4,
        T=5,
        S2_grid=50,
        max_shift=0,
        max_iter=2,
        Nstep_yI=1,
        pr_iters=None,
        verbose=False,
    )

    estimator.compute_coeff()
    estimator.perform_admm()


@pytest.mark.parametrize("symmetry_group", ["C1", "C3"])
def test_admm_batching_matches_one_chunk(symmetry_group):
    """
    Check that processing image pairs in batches preserves the ADMM result.
    """
    if symmetry_group == "C1":
        vol = emdb_2660().astype(np.float64).downsample(16)
    else:
        vol = CnSymmetricVolume(
            L=16, order=3, C=1, K=100, dtype=np.float64, rng=SEED
        ).generate()
    src = Simulation(n=5, vols=vol, offsets=0, rng=SEED).cache()

    # Five images give 10 distinct pairs, or 15 pairs including self-pairs.
    # A batch size of 4 splits either case; 15 fits all pairs in one batch.
    results = []
    for batch_size in (4, 15):
        estimator = CommonlineNUG(
            src,
            Lmax=3,
            T=5,
            S2_grid=50,
            max_shift=0,
            max_iter=5,
            Nstep_yI=2,
            pair_batch_size=batch_size,
            pr_iters=None,
            verbose=False,
            rng=SEED,
        )
        estimator.compute_coeff()
        estimator.perform_admm()
        results.append(estimator.X_est)

    for k in range(3):
        np.testing.assert_allclose(results[0][k], results[1][k], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("block_size", [2, 3, 12, 13])
def test_mat_block_vec_block_roundtrip(block_size):
    """
    Check that mat_block(vec_block(A)) == A, for symmetric block matrix A.
    """
    # Build random symmetric image pair block matrix
    n_img = 5
    rng = np.random.default_rng(SEED)
    rand_matrix = rng.normal(size=(n_img * block_size, n_img * block_size))
    sym_mat = rand_matrix + rand_matrix.T

    # The full matrix is symmetric, but an off-diagonal image-pair
    # block is not generally symmetric. Check at least one block is
    # not symmetric as a safeguard to expose mistaken transposes.
    pair_block = sym_mat[:block_size, block_size : 2 * block_size]
    assert not np.allclose(pair_block, pair_block.T)

    # Build the image-pair layout for packing and unpacking. The block size
    # is supplied to each method, so one representation degree is sufficient.
    blocks = _RepresentationBlocks(n_img=n_img, Lmax=1)

    # Perform round trip and check mat_block(vec_block(A)) == A
    packed = blocks.vec_block(xp.asarray(sym_mat), block_size)
    restored = blocks.mat_block(packed, block_size)
    np.testing.assert_allclose(xp.asnumpy(restored), sym_mat)


def test_transform_block_round_trip():
    """
    Reconstruct degree-k matrices from their two packed components.
    """
    k = 2
    dk = 2 * k + 1
    rng = np.random.default_rng(SEED)

    # In the permuted basis, a degree-k matrix has components of sizes
    # k-by-k and (k+1)-by-(k+1). Give both components arbitrary entries
    # so a row/column packing mismatch is visible.
    components = np.zeros((2, dk, dk))
    components[:, :k, :k] = rng.normal(size=(2, k, k))
    components[:, k:, k:] = rng.normal(size=(2, k + 1, k + 1))

    # Keep the cross-component blocks zero: transform_block intentionally
    # discards them, so they cannot be recovered by a round trip.

    # Reproduce NUG's permutation, which groups the odd-indexed coordinates
    # before the even-indexed coordinates.
    row_order = np.r_[np.arange(1, dk, 2), np.arange(0, dk, 2)]
    permutation = xp.asarray(np.eye(dk)[row_order])
    matrices = permutation.T @ xp.asarray(components) @ permutation

    # Pack the components as done in ADMM, then reconstruct the full matrices.
    packed0, packed1 = _RepresentationBlocks.transform_block(matrices, k, permutation)
    restored = _RepresentationBlocks.transform_back_block(
        packed0, packed1, k, permutation
    )

    np.testing.assert_allclose(xp.asnumpy(restored), xp.asnumpy(matrices))


def test_unsupported_symmetry_raises(dtype):
    """
    Check that we raise for symmetries other than Cn/Dn.
    """
    vol = TSymmetricVolume(L=16, C=1, K=10, dtype=dtype).generate()
    src = Simulation(n=3, vols=vol)

    with pytest.raises(
        ValueError, match="supports cyclic, dihedral, and asymmetric molecules"
    ):
        _ = CommonlineNUG(src)


def test_symmetry_logging(caplog):
    """
    Check expected log messages for mismatch or unprovided symmetry.
    """
    vol = CnSymmetricVolume(L=16, order=3, C=1, dtype=np.float64, rng=SEED).generate()
    src = Simulation(n=3, vols=vol).cache()

    # Check unprovided symmetry populates with source symmetry and logs message
    caplog.clear()
    with caplog.at_level("INFO"):
        orient_est = CommonlineNUG(src)

    assert str(orient_est.sym_grp) == "C3"
    assert "Symmetry not provided. Using Source symmetry: C3" in caplog.text

    # Check we use provided symmetry on mismatch, with log
    caplog.clear()
    with caplog.at_level("INFO"):
        orient_est = CommonlineNUG(src, symmetry="D3")

    assert str(orient_est.sym_grp) == "D3"
    assert "Provided symmetry, D3, does not match source, C3" in caplog.text
    assert "Using provided symmetry: D3" in caplog.text


def test_c1_proximal_refinement_raises(dtype):
    """
    Proximal refinement is only supported for cyclic and dihedral problems.
    Check we raise when pr_iters are provided.
    """
    vol = emdb_2660().astype(dtype).downsample(16)
    src = Simulation(n=3, vols=vol)

    with pytest.raises(
        ValueError,
        match=r"Proximal refinement is not supported for asymmetric",
    ):
        CommonlineNUG(src, pr_iters=1)


def test_c1_equality_adjoint():
    """
    Check that the C1 equality operator and its adjoint agree,
    ie. <AE(X), y> = <X, AE.T(y)>.
    """
    blocks = _RepresentationBlocks(n_img=10, Lmax=12)
    equality = _C1EqualityConstraints(blocks, _QuaternionConstraints(blocks))
    rng = np.random.default_rng(SEED)

    # Use random inputs and equality multipliers.
    X0 = xp.asarray(rng.normal(size=(blocks.D0, blocks.n_packed)))
    X1 = xp.asarray(rng.normal(size=(blocks.D1, blocks.n_packed)))
    Xq = xp.asarray(rng.normal(size=(16, blocks.n_pairs)))
    y0 = xp.asarray(rng.normal(size=equality.bE0.shape))
    y1 = xp.asarray(rng.normal(size=equality.bE1.shape))
    yq = xp.asarray(rng.normal(size=equality.bEq.shape))

    z0, z1, zq = equality.fun_AE(X0, X1, Xq)  # forward
    Z0, Z1, Zq = equality.fun_AET(y0, y1, yq)  # adjoint

    left = xp.vdot(z0, y0) + xp.vdot(z1, y1) + xp.vdot(zq, yq)
    right = xp.vdot(X0, Z0) + xp.vdot(X1, Z1) + xp.vdot(Xq, Zq)
    np.testing.assert_allclose(xp.asnumpy(left), xp.asnumpy(right))


def test_symmetric_equality_adjoint():
    """
    Check that the symmetric equality operator and its adjoint agree,
    ie. <AE(X), y> = <X, AE.T(y)>.
    """
    blocks = _RepresentationBlocks(n_img=10, Lmax=12)
    equality = _SymmetricEqualityConstraints(
        blocks, _QuaternionConstraints(blocks), rank_Ak=np.ones(blocks.Lmax)
    )
    rng = np.random.default_rng(SEED)

    # Use random inputs and equality multipliers.
    X0 = xp.asarray(rng.normal(size=(blocks.D0, blocks.n_packed)))
    X1 = xp.asarray(rng.normal(size=(blocks.D1, blocks.n_packed)))
    Xd0 = xp.asarray(rng.normal(size=(blocks.D0, blocks.n_img)))
    Xd1 = xp.asarray(rng.normal(size=(blocks.D1, blocks.n_img)))
    Xq = xp.asarray(rng.normal(size=(16, blocks.n_pairs)))
    y = xp.asarray(rng.normal(size=equality.bE.shape))
    yq = xp.asarray(rng.normal(size=equality.bEq.shape))

    z, zq = equality.fun_AE(X0, X1, Xd0, Xd1, Xq)
    Z0, Z1, Zd0, Zd1, Zq = equality.fun_AET(y, yq)

    left = xp.vdot(z, y) + xp.vdot(zq, yq)
    right = (
        xp.vdot(X0, Z0)
        + xp.vdot(X1, Z1)
        + xp.vdot(Xd0, Zd0)
        + xp.vdot(Xd1, Zd1)
        + xp.vdot(Xq, Zq)
    )
    np.testing.assert_allclose(xp.asnumpy(left), xp.asnumpy(right))


@pytest.mark.parametrize("is_asymmetric", [True, False])
def test_fejer_adjoint(is_asymmetric):
    """
    Check the Fejer adjoint identity and the batched residual norm.
    """
    blocks = _RepresentationBlocks(n_img=10, Lmax=12)
    rng = np.random.default_rng(SEED)

    # Build the Fejer operator with random weights for five grid points at each degree.
    W0 = [rng.normal(size=(5, k, k)) for k in range(1, blocks.Lmax + 1)]
    W1 = [rng.normal(size=(5, k + 1, k + 1)) for k in range(1, blocks.Lmax + 1)]
    fejer = _FejerConstraints(
        W0, W1, blocks, pair_batch_size=20, is_asymmetric=is_asymmetric
    )

    # Each column of X0 and X1 represents one packed image pair, including self-pairs.
    X0 = xp.asarray(rng.normal(size=(blocks.D0, blocks.n_packed)))
    X1 = xp.asarray(rng.normal(size=(blocks.D1, blocks.n_packed)))

    # Evaluate all constraints at once. C1 uses only distinct pairs.
    # The symmetric case also includes self-pairs.
    if is_asymmetric:
        z = fejer.fun_AI(X0[:, blocks.idx_offdiag], X1[:, blocks.idx_offdiag])
    else:
        z = fejer.fun_AI(X0, X1)

    # Compare the norm computed in batches with the norm computed all at once.
    expected_norm = xp.linalg.norm(xp.maximum(fejer.bI - z, 0))
    np.testing.assert_allclose(
        xp.asnumpy(fejer.residual_norm(X0, X1)),
        xp.asnumpy(expected_norm),
    )

    # Use one random multiplier per constraint. The adjoint maps these
    # multipliers back to the two packed representation blocks.
    y = xp.asarray(rng.normal(size=z.shape))
    Z0, Z1 = fejer.fun_AIT(y)

    # Check <AI(X), y> = <X, AI.T(y)>. Since X has two blocks,
    # its inner product on the right is the sum of their inner products.
    left = xp.vdot(z, y)
    right = xp.vdot(X0, Z0) + xp.vdot(X1, Z1)
    np.testing.assert_allclose(xp.asnumpy(left), xp.asnumpy(right))
