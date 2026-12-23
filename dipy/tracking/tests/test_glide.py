"""Tests for GLIDE dispersion-tempered tracking."""

from functools import lru_cache

import numpy as np
import numpy.testing as npt
import pytest

from dipy.core.gradients import gradient_table
from dipy.data import default_sphere, get_fnames
from dipy.direction.peaks import peaks_from_model
from dipy.io.image import load_nifti
from dipy.reconst.shm import CsaOdfModel
from dipy.tracking.stopping_criterion import ThresholdStoppingCriterion
from dipy.tracking.streamline import Streamlines
from dipy.tracking.tracker import (
    deterministic_tracking,
    glide_tracking,
    probabilistic_tracking,
)


@lru_cache(maxsize=1)
def _data():
    fimg, fbval, fbvec = get_fnames(name="small_64D")
    data, affine = load_nifti(fimg)
    gtab = gradient_table(np.loadtxt(fbval), bvecs=np.loadtxt(fbvec).T)
    pam = peaks_from_model(
        CsaOdfModel(gtab, sh_order_max=6),
        data,
        default_sphere,
        relative_peak_threshold=0.5,
        min_separation_angle=25,
    )
    mask = pam.gfa > 0.1
    vox = np.argwhere(mask).astype(float)
    seeds = vox @ affine[:3, :3].T + affine[:3, 3]
    sc = ThresholdStoppingCriterion(mask.astype(float), 0.5)
    return pam, affine, seeds, sc


def _track(method, **kwargs):
    pam, affine, seeds, sc = _data()
    kw = {
        "sh": pam.shm_coeff,
        "step_size": 0.5,
        "min_len": 0,
        "max_len": 100,
        "max_angle": 30,
        "random_seed": 1,
        "nbr_threads": 1,
    }
    kw.update(kwargs)
    return Streamlines(method(seeds, sc, affine, **kw))


def _mean_turning_angle(streamlines):
    angles = []
    for s in streamlines:
        d = np.diff(s, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        angles.append(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1)))
    return np.rad2deg(np.mean(np.concatenate(angles)))


def test_glide_errors():
    seeds = np.zeros((1, 3))
    with pytest.raises(ValueError, match="continuous ODF"):
        glide_tracking(seeds, None, np.eye(4))
    sh = np.zeros((3, 3, 3, 15))
    with pytest.raises(ValueError, match="min_power"):
        glide_tracking(seeds, None, np.eye(4), sh=sh, min_power=5, max_power=2)
    with pytest.raises(ValueError, match="max_angle"):
        glide_tracking(seeds, None, np.eye(4), sh=sh, max_angle=120)


def test_glide_uses_pam_shm_coeff():
    pam, affine, seeds, sc = _data()
    a = Streamlines(glide_tracking(seeds, sc, affine, pam=pam, random_seed=1))
    b = Streamlines(glide_tracking(seeds, sc, affine, sh=pam.shm_coeff, random_seed=1))
    assert len(a) > 0
    npt.assert_array_equal(a.get_data(), b.get_data())


def test_glide_power_one_is_probabilistic():
    glide = _track(glide_tracking, min_power=1, max_power=1)
    prob = _track(probabilistic_tracking, backend="cpu")
    npt.assert_array_equal(glide.get_data(), prob.get_data())


def test_glide_huge_power_is_deterministic():
    glide = _track(glide_tracking, min_power=1e6, max_power=1e6)
    det = _track(deterministic_tracking)
    # Equal up to near-ties between neighbouring vertices.
    same = [len(a) == len(b) and np.allclose(a, b) for a, b in zip(glide, det)]
    assert len(glide) == len(det)
    assert np.mean(same) > 0.99


def test_glide_adaptive_between_fixed_powers():
    # If the dispersion were stuck at 0 or 1, the adaptive run would match
    # one of the fixed-power runs instead of falling strictly between them.
    sharp = _mean_turning_angle(_track(glide_tracking, min_power=10, max_power=10))
    adaptive = _mean_turning_angle(_track(glide_tracking, min_power=1, max_power=10))
    flat = _mean_turning_angle(_track(glide_tracking, min_power=1, max_power=1))
    assert sharp < adaptive < flat
