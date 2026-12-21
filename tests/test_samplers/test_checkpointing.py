import pickle
from pathlib import Path

import h5py
import numpy as np
import pytest
from sequince.checkpoint import SMCCheckpoint
from sequince.transforms import IdentityTransform

from aspire.aspire import Aspire
from aspire.samplers.base import load_checkpoint
from aspire.samplers.importance import ImportanceSampler
from aspire.samplers.mcmc import MiniPCN
from aspire.samplers.smc import SMCSampler
from aspire.samples import Samples
from aspire.utils import recursively_save_to_h5_file


@pytest.mark.parametrize("as_bytes", [False, True])
def test_legacy_checkpoint_payload_is_rejected(as_bytes: bool) -> None:
    payload = {"samples": None, "sampler": "smc"}
    with pytest.raises(ValueError, match="Legacy Aspire checkpoints"):
        load_checkpoint(pickle.dumps(payload) if as_bytes else payload)


def test_legacy_saved_flow_is_rejected(sampler_kwargs, tmp_path) -> None:
    aspire = Aspire(
        log_prior=sampler_kwargs["log_prior"],
        log_likelihood=sampler_kwargs["log_likelihood"],
        dims=2,
    )
    with h5py.File(tmp_path / "legacy.h5", "w") as handle:
        handle.create_group("flow")
        with pytest.raises(ValueError, match="Legacy Aspire saved flows"):
            aspire.load_flow(handle)


def test_legacy_checkpoint_file_is_rejected(tmp_path) -> None:
    path = tmp_path / "legacy.h5"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("checkpoint/state", data=[0], dtype="u1")
    with pytest.raises(ValueError, match="Legacy Aspire checkpoints"):
        Aspire._load_resume_data(path, "checkpoint", "state", "aspire_config")
    with pytest.raises(ValueError, match="Legacy Aspire checkpoints"):
        load_checkpoint(path)


def test_smc_checkpoint_uses_sequince_format(sampler_kwargs, tmp_path):
    checkpoint_path = tmp_path / "smc.h5"
    sampler_kwargs["preconditioning_transform"] = IdentityTransform()
    sampler = SMCSampler(**sampler_kwargs)
    sampler.sample(
        12,
        adaptive=False,
        n_steps=2,
        sampler_kwargs={"n_steps": 1},
        rng=9,
        checkpoint_file_path=checkpoint_path,
        checkpoint_every=1,
    )

    with h5py.File(checkpoint_path, "r") as h5_file:
        checkpoint = SMCCheckpoint.load_hdf5(h5_file)
    with h5py.File(checkpoint_path, "a") as h5_file:
        recursively_save_to_h5_file(
            h5_file,
            "sampler_config",
            {"sampler_type": "smc"},
        )
    resume_data = Aspire._load_resume_data(
        checkpoint_path,
        checkpoint_path="checkpoint",
        checkpoint_dset="state",
        config_path="aspire_config",
    )

    assert checkpoint.next_iteration == 2
    assert checkpoint.state.particles.shape == (12, 2)
    assert checkpoint.initial_state is not None
    assert checkpoint.initial_state.particles.shape == (12, 2)
    assert len(checkpoint.states) == 2
    assert resume_data[0] is not None
    assert resume_data[3] == "smc"
    assert resume_data[4] == 12


def test_smc_resumes_native_checkpoint(sampler_kwargs, tmp_path, caplog):
    checkpoint_path = tmp_path / "resume.h5"
    first_sampler = SMCSampler(**sampler_kwargs)
    partial = first_sampler.sample(
        12,
        max_beta_step=0.2,
        max_n_steps=1,
        sampler_kwargs={"n_steps": 1},
        rng=11,
        checkpoint_file_path=checkpoint_path,
    )
    assert partial.beta == pytest.approx(0.2)
    assert "before reaching the posterior" in caplog.text

    resumed_sampler = SMCSampler(**sampler_kwargs)
    resumed = resumed_sampler.sample(
        12,
        max_beta_step=0.2,
        max_n_steps=10,
        sampler_kwargs={"n_steps": 1},
        resume_from=checkpoint_path,
    )

    assert resumed.beta == 1.0
    assert len(resumed_sampler.result.states) > 1
    assert resumed_sampler.result.initial_state is not None
    assert len(resumed_sampler.history.sample_history) == (
        len(resumed_sampler.result.states) + 1
    )


@pytest.mark.parametrize("suffix", [".pkl", ".pickle", ".PKL"])
@pytest.mark.parametrize("as_string", [False, True])
def test_load_native_sequince_pickle_checkpoint(
    sampler_kwargs, tmp_path: Path, suffix: str, as_string: bool
) -> None:
    checkpoints = []
    sampler = SMCSampler(**sampler_kwargs)
    sampler.sample(
        12,
        max_beta_step=0.2,
        max_n_steps=1,
        sampler_kwargs={"n_steps": 1},
        rng=11,
        checkpoint_callback=checkpoints.append,
    )
    path = tmp_path / f"native{suffix}"
    checkpoints[-1].save_pickle(path)
    checkpoint = load_checkpoint(str(path) if as_string else path)
    assert checkpoint.next_iteration == checkpoints[-1].next_iteration
    np.testing.assert_array_equal(
        checkpoint.state.particles, checkpoints[-1].state.particles
    )
    resume_data = Aspire._load_resume_data(
        path, "checkpoint", "state", "aspire_config"
    )
    assert isinstance(resume_data[0], SMCCheckpoint)
    assert resume_data[2:5] == (None, None, 12)
    with pytest.raises(ValueError, match="sampler state only"):
        Aspire.resume_from_file(
            str(path),
            log_prior=sampler_kwargs["log_prior"],
            log_likelihood=sampler_kwargs["log_likelihood"],
        )


@pytest.mark.parametrize("suffix", [".pkl", ".pickle"])
@pytest.mark.parametrize("automatic", [False, True])
def test_aspire_pickle_checkpoint_resume(
    sampler_kwargs, tmp_path: Path, suffix: str, automatic: bool
) -> None:
    def make_aspire() -> Aspire:
        return Aspire(
            log_prior=sampler_kwargs["log_prior"],
            log_likelihood=sampler_kwargs["log_likelihood"],
            dims=2,
            parameters=sampler_kwargs["parameters"],
            flow=type(sampler_kwargs["proposal"])(),
            xp=sampler_kwargs["xp"],
        )

    path = tmp_path / f"aspire{suffix}"
    options = dict(
        sampler="smc", max_beta_step=0.2, sampler_kwargs={"n_steps": 1}
    )
    full = make_aspire()
    expected = full.sample_posterior(12, rng=11, **options)
    first = make_aspire()
    if automatic:
        with first.auto_checkpoint(path):
            first.sample_posterior(12, rng=11, max_n_steps=1, **options)
    else:
        first.sample_posterior(
            12, rng=11, max_n_steps=1, checkpoint_path=path, **options
        )

    assert SMCCheckpoint.load_pickle(path).next_iteration == 1
    resumed = make_aspire()
    if automatic:
        with resumed.auto_checkpoint(path, resume=True):
            assert isinstance(resumed._resume_from_default, SMCCheckpoint)
            samples = resumed.sample_posterior(**options)
    else:
        samples = resumed.sample_posterior(
            12, resume_from=str(path), checkpoint_path=path, **options
        )
    assert samples.beta == 1.0
    np.testing.assert_array_equal(samples.x, expected.x)
    assert samples.log_evidence == expected.log_evidence
    assert SMCCheckpoint.load_pickle(path).next_iteration > 1


@pytest.mark.parametrize(
    ("every", "expected_iterations"), [(2, [2, 3]), (5, [3])]
)
def test_smc_checkpoints_final_iteration(
    sampler_kwargs: dict,
    tmp_path: Path,
    every: int,
    expected_iterations: list[int],
) -> None:
    path = tmp_path / "final.h5"
    checkpoints = []
    sampler = SMCSampler(**sampler_kwargs)
    sampler.sample(
        12,
        adaptive=False,
        n_steps=3,
        sampler_kwargs={"n_steps": 1},
        rng=9,
        checkpoint_every=every,
        checkpoint_file_path=path,
        checkpoint_callback=checkpoints.append,
    )

    assert [item.next_iteration for item in checkpoints] == expected_iterations
    checkpoint = load_checkpoint(path)
    assert checkpoint.next_iteration == 3
    np.testing.assert_array_equal(
        checkpoint.state.particles, sampler.result.final_state.particles
    )


def test_standalone_mcmc_checkpoints_final_block(
    sampler_kwargs: dict, tmp_path: Path
) -> None:
    pytest.importorskip("minipcn")
    path = tmp_path / "chain.pkl"
    checkpoints = []
    sampler = MiniPCN(**sampler_kwargs)
    sampler.sample(
        12,
        n_steps=2,
        rng=9,
        checkpoint_every=5,
        checkpoint_file_path=path,
        checkpoint_callback=checkpoints.append,
    )
    assert [item.next_iteration for item in checkpoints] == [1]
    checkpoint = load_checkpoint(path)
    assert checkpoint.next_iteration == 1
    np.testing.assert_array_equal(
        checkpoint.state.particles, sampler.result.final_state.particles
    )


@pytest.mark.parametrize("backend", ["importance", "smc"])
def test_callbacks_receive_float64_particles(backend: str) -> None:
    torch = pytest.importorskip("torch")
    torch_xp = pytest.importorskip("array_api_compat.torch")
    pytest.importorskip("zuko")
    callback_dtypes = {"prior": set(), "likelihood": set()}

    def log_prior(samples: Samples) -> torch.Tensor:
        callback_dtypes["prior"].add(samples.x.dtype)
        return -0.5 * samples.x.square().sum(dim=-1)

    def log_likelihood(samples: Samples) -> torch.Tensor:
        callback_dtypes["likelihood"].add(samples.x.dtype)
        return -0.5 * (samples.x - 0.1).square().sum(dim=-1)

    aspire = Aspire(
        log_prior=log_prior,
        log_likelihood=log_likelihood,
        dims=2,
        dtype="float64",
        xp=torch_xp,
    )
    rng = np.random.default_rng(16)
    aspire.fit(Samples(rng.normal(size=(64, 2))), n_epochs=1)
    options = (
        {"adaptive": False, "n_steps": 2, "sampler_kwargs": {"n_steps": 1}}
        if backend == "smc"
        else {}
    )
    samples = aspire.sample_posterior(16, sampler=backend, rng=3, **options)

    assert callback_dtypes == {
        "prior": {torch.float64},
        "likelihood": {torch.float64},
    }
    assert samples.x.dtype == torch.float64
    torch.testing.assert_close(samples.log_prior, log_prior(samples))
    torch.testing.assert_close(samples.log_likelihood, log_likelihood(samples))


@pytest.mark.parametrize("existing", [False, True])
def test_fit_leaves_pickle_checkpoint_to_sampler(
    sampler_kwargs: dict, tmp_path: Path, existing: bool
) -> None:
    pytest.importorskip("zuko")
    path = tmp_path / "run.PKL"
    aspire = Aspire(
        log_prior=sampler_kwargs["log_prior"],
        log_likelihood=sampler_kwargs["log_likelihood"],
        dims=2,
    )
    options = dict(
        sampler="smc", adaptive=False, n_steps=2, sampler_kwargs={"n_steps": 1}
    )
    training = Samples(np.random.default_rng(16).normal(size=(64, 2)))
    if existing:
        aspire.fit(training, n_epochs=1)
        aspire.sample_posterior(16, checkpoint_path=path, rng=3, **options)
        before_fit = path.read_bytes()

    with aspire.auto_checkpoint(path):
        aspire.fit(training, n_epochs=1)
        if existing:
            assert path.read_bytes() == before_fit
        else:
            assert not path.exists()
        aspire.sample_posterior(16, rng=3, **options)

    assert SMCCheckpoint.load_pickle(path).next_iteration == 2


def test_hdf5_resume_restores_sampler_options(
    sampler_kwargs: dict, tmp_path: Path
) -> None:
    pytest.importorskip("minipcn")
    pytest.importorskip("zuko")
    path = tmp_path / "run.h5"
    target = {
        "log_prior": sampler_kwargs["log_prior"],
        "log_likelihood": sampler_kwargs["log_likelihood"],
    }
    aspire = Aspire(**target, dims=2)
    training = Samples(np.random.default_rng(16).normal(size=(64, 2)))
    options = {
        "sampler": "smc",
        "mutation": "minipcn",
        "sampler_kwargs": {"n_steps": 2, "step_fn": "pcn"},
        "target_efficiency": (0.5, 0.7),
        "max_beta_step": 0.2,
        "preconditioning": "none",
    }
    with aspire.auto_checkpoint(path):
        aspire.fit(training, n_epochs=1)
        partial = aspire.sample_posterior(16, max_n_steps=1, rng=3, **options)
    assert partial.beta == pytest.approx(0.2)
    expected = aspire.sample_posterior(16, rng=3, **options)

    resumed = Aspire.resume_from_file(path, **target)
    actual = resumed.sample_posterior()
    assert actual.beta == 1.0
    np.testing.assert_array_equal(actual.x, expected.x)
    assert actual.log_evidence == expected.log_evidence

    override_path = tmp_path / "override.h5"
    with aspire.auto_checkpoint(override_path):
        aspire.sample_posterior(16, max_n_steps=1, rng=3, **options)
    resumed = Aspire.resume_from_file(
        override_path, resume_kwargs={"max_n_steps": 2}, **target
    )
    actual = resumed.sample_posterior(max_n_steps=1)
    assert actual.beta == pytest.approx(0.4)


def test_prior_flow_assignment_replaces_active_proposal(
    sampler_kwargs: dict,
) -> None:
    class ShiftedFlow(type(sampler_kwargs["proposal"])):
        def sample_and_log_prob(self, n_samples, context=None, *, rng=None):
            particles, _ = super().sample_and_log_prob(
                n_samples, context, rng=rng
            )
            particles += 4.0
            return particles, self.log_prob(particles)

        def log_prob(self, particles, context=None):
            return super().log_prob(particles - 4.0, context)

    sampler = ImportanceSampler(**sampler_kwargs)
    proposal = ShiftedFlow()
    with pytest.warns(DeprecationWarning, match="prior_flow is deprecated"):
        sampler.prior_flow = proposal
    samples = sampler.sample(16, rng=7)
    assert sampler.proposal is proposal
    assert samples.x.mean() > 3.0
    np.testing.assert_array_equal(samples.log_q, proposal.log_prob(samples.x))
