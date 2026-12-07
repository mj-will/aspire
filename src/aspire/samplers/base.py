"""Shared sampler state and Sequince protocol adapters."""

from __future__ import annotations

import logging
import pickle
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, TypeAlias, overload

import h5py
from array_api_compat import array_namespace
from sequince import draw_initial_state, draw_mcmc_initial_state
from sequince.checkpoint import (
    CheckpointWriter,
    HDF5CheckpointWriter,
    PickleCheckpointWriter,
    SMCCheckpoint,
)
from sequince.proposals import FlowProposal
from sequince.steps.context import StepContext
from sequince.transforms import IdentityTransform
from sequince.typing import Array
from sequince.utils.random import RNGLike

from ..compat import LegacyFlow, _adapt_flow
from ..samples import BaseSamples, Samples
from ..utils import determine_backend_name

if TYPE_CHECKING:
    from sequince.flows import NormalizingFlow
    from sequince.mcmc import MCMCResult
    from sequince.posterior import TemperedPosterior
    from sequince.result import SMCResult
    from sequince.state import ParticleState
    from sequince.transforms import ParticleTransform

    from ..history import SMCHistory

CheckpointInput: TypeAlias = (
    SMCCheckpoint | Mapping[str, Any] | str | Path | bytes | bytearray
)
CheckpointCallback: TypeAlias = Callable[[SMCCheckpoint], None]
SamplerCallback: TypeAlias = Callable[
    ["ParticleState", StepContext, "SMCResult"], StepContext | None
]

logger = logging.getLogger(__name__)


class _ValidatedFlowProposal(FlowProposal):
    """Check Aspire's event shape before Sequince builds target caches."""

    def __init__(self, flow: NormalizingFlow | LegacyFlow, dims: int) -> None:
        super().__init__(_adapt_flow(flow))
        self._dims = dims

    def _validate(self, particles: Array) -> None:
        if particles.ndim != 2 or particles.shape[1] != self._dims:
            raise ValueError(
                "Proposal particles must have shape "
                f"(n_samples, {self._dims}); received {particles.shape}."
            )

    def sample(
        self,
        n_samples: int,
        context: StepContext | None = None,
        *,
        rng: RNGLike = None,
        xp: Any = None,
    ) -> Array:
        particles = super().sample(n_samples, context, rng=rng, xp=xp)
        self._validate(particles)
        return particles

    def sample_and_log_prob(
        self,
        n_samples: int,
        context: StepContext | None = None,
        *,
        rng: RNGLike = None,
        xp: Any = None,
    ) -> tuple[Array, Array]:
        particles, log_prob = super().sample_and_log_prob(
            n_samples, context, rng=rng, xp=xp
        )
        self._validate(particles)
        return particles, log_prob


class CallbackCheckpointWriter(CheckpointWriter):
    """Expose Sequince checkpoints through Aspire's callback convention."""

    def __init__(
        self,
        callback: CheckpointCallback,
        *,
        every: int = 1,
    ) -> None:
        super().__init__(every=every)
        self._callback = callback

    def _write(self, checkpoint: SMCCheckpoint) -> None:
        self._callback(checkpoint)


@overload
def load_checkpoint(checkpoint: None) -> None: ...


@overload
def load_checkpoint(checkpoint: CheckpointInput) -> SMCCheckpoint: ...


def load_checkpoint(
    checkpoint: CheckpointInput | None,
) -> SMCCheckpoint | None:
    """Load a Sequince checkpoint from an object, mapping, or checkpoint file."""
    if checkpoint is None or isinstance(checkpoint, SMCCheckpoint):
        return checkpoint
    if isinstance(checkpoint, Mapping):
        if "samples" in checkpoint:
            raise ValueError(
                "Legacy Aspire checkpoints are not compatible with the "
                "Sequince backend. Start a new sampling run."
            )
        return SMCCheckpoint.from_dict(dict(checkpoint))
    if isinstance(checkpoint, (bytes, bytearray)):
        loaded = pickle.loads(checkpoint)
        if isinstance(loaded, SMCCheckpoint):
            return loaded
        if isinstance(loaded, Mapping):
            return load_checkpoint(loaded)
        raise TypeError(
            "Checkpoint bytes did not contain a Sequince checkpoint"
        )
    if isinstance(checkpoint, (str, Path)):
        if Path(checkpoint).suffix.lower() in (".pkl", ".pickle"):
            return SMCCheckpoint.load_pickle(checkpoint)
        with h5py.File(checkpoint, "r") as handle:
            group = handle.get("checkpoint")
            if (
                group is not None
                and "state" in group
                and "runtime" not in group
                and "runtime.previous" not in group
            ):
                raise ValueError(
                    "Legacy Aspire checkpoints are not compatible with the "
                    "Sequince backend. Start a new sampling run."
                )
            return SMCCheckpoint.load_hdf5(handle)
    raise TypeError(
        f"Unsupported checkpoint type: {type(checkpoint).__name__}"
    )


class Sampler:
    """Base class for Aspire's Sequince-backed samplers.

    Parameters
    ----------
    proposal : NormalizingFlow or FlowProposal
        Fitted proposal providing particle samples and their log densities.
        Samples must have shape ``(n_particles, dims)``.
    log_likelihood : callable
        Function accepting a ``BaseSamples`` container and returning one
        log-likelihood value per particle as a backend-native array.
    log_prior : callable
        Function accepting a ``BaseSamples`` container and returning one
        log-prior value per particle as a backend-native array.
    dims : int
        Number of parameter dimensions.
    xp : module
        Array API namespace used for sampling.
    dtype : dtype, str or None, optional
        Sample dtype. If None, use the backend's default dtype.
    parameters : list[str] or None, optional
        Names of the sampled parameters. Sample containers generate names
        when none are supplied.
    preconditioning_transform : ParticleTransform or None, optional
        Sequince coordinate transform applied during mutation. None selects
        an identity transform. The proposal flow remains in physical space.
    prior_flow : NormalizingFlow or FlowProposal or None, optional
        Deprecated keyword alias for ``proposal``. Supplying both names
        raises TypeError.
    """

    mutation = "minipcn"
    sample: Callable[..., BaseSamples]

    @overload
    def __init__(
        self,
        proposal: NormalizingFlow | LegacyFlow | FlowProposal,
        log_likelihood: Callable[[BaseSamples], Array],
        log_prior: Callable[[BaseSamples], Array],
        dims: int,
        xp: Any,
        dtype: Any | str | None = None,
        parameters: list[str] | None = None,
        preconditioning_transform: ParticleTransform | None = None,
    ) -> None: ...

    @overload
    def __init__(
        self,
        *,
        prior_flow: NormalizingFlow | LegacyFlow | FlowProposal,
        log_likelihood: Callable[[BaseSamples], Array],
        log_prior: Callable[[BaseSamples], Array],
        dims: int,
        xp: Any,
        dtype: Any | str | None = None,
        parameters: list[str] | None = None,
        preconditioning_transform: ParticleTransform | None = None,
    ) -> None: ...

    def __init__(
        self,
        proposal: NormalizingFlow | LegacyFlow | FlowProposal | None = None,
        log_likelihood: Callable[[BaseSamples], Array] | None = None,
        log_prior: Callable[[BaseSamples], Array] | None = None,
        dims: int | None = None,
        xp: Any = None,
        dtype: Any | str | None = None,
        parameters: list[str] | None = None,
        preconditioning_transform: ParticleTransform | None = None,
        *,
        prior_flow: NormalizingFlow | LegacyFlow | FlowProposal | None = None,
    ) -> None:
        if prior_flow is not None:
            if proposal is not None:
                raise TypeError("Specify only one of proposal and prior_flow.")
            warnings.warn(
                "prior_flow is deprecated; use proposal instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            proposal = prior_flow
        if proposal is None:
            raise TypeError("A proposal is required.")
        if (
            log_likelihood is None
            or log_prior is None
            or dims is None
            or xp is None
        ):
            raise TypeError(
                "log_likelihood, log_prior, dims and xp are required."
            )
        self.dims = dims
        self.proposal = proposal
        self._log_likelihood = log_likelihood
        self._log_prior = log_prior
        self.xp = xp
        self.backend_str = determine_backend_name(xp=self.xp)
        self.dtype = dtype
        self.parameters = parameters
        self.history: SMCHistory | MCMCResult | None = None
        self.n_likelihood_evaluations = 0
        self.preconditioning_transform = (
            IdentityTransform()
            if preconditioning_transform is None
            else preconditioning_transform
        )

    @property
    def proposal(self) -> NormalizingFlow | LegacyFlow | FlowProposal:
        """The supplied proposal used to build the validated adapter."""
        return self._proposal_input

    @proposal.setter
    def proposal(
        self, value: NormalizingFlow | LegacyFlow | FlowProposal
    ) -> None:
        flow = value.flow if isinstance(value, FlowProposal) else value
        self._validated_proposal = _ValidatedFlowProposal(flow, self.dims)
        self._proposal_input = value

    @property
    def prior_flow(self) -> NormalizingFlow | LegacyFlow | FlowProposal:
        """Deprecated alias for the supplied proposal."""
        warnings.warn(
            "prior_flow is deprecated; use proposal instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.proposal

    @prior_flow.setter
    def prior_flow(
        self, value: NormalizingFlow | LegacyFlow | FlowProposal
    ) -> None:
        warnings.warn(
            "prior_flow is deprecated; use proposal instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.proposal = value

    @property
    def prior_proposal(self) -> FlowProposal:
        """Deprecated access to the cached proposal adapter."""
        warnings.warn(
            "prior_proposal is deprecated; use _proposal() instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._validated_proposal

    @prior_proposal.setter
    def prior_proposal(self, value: _ValidatedFlowProposal) -> None:
        warnings.warn(
            "prior_proposal is deprecated; use the proposal constructor argument instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._validated_proposal = value

    def log_likelihood(self, samples: BaseSamples) -> Array:
        """Evaluate the log likelihood and update the evaluation counter."""
        self.n_likelihood_evaluations += len(samples)
        return self._log_likelihood(samples)

    def log_prior(self, samples: BaseSamples) -> Array:
        """Evaluate the log prior."""
        return self._log_prior(samples)

    def config_dict(
        self,
        include_sample_calls: str | bool = "last",
    ) -> dict[str, Any]:
        """Return sampler identification and optionally tracked sample calls.

        Parameters
        ----------
        include_sample_calls : bool or {'last', 'all'}, optional
            Which calls to ``sample`` to include under ``sample_calls``.
            The default, 'last', records only the most recent call. True
            records all calls; False omits them. If call tracking is
            unavailable, log a warning and omit the call history.

        Returns
        -------
        dict[str, Any]
            Sampler class name and any requested call arguments. Live
            callbacks and resume state are excluded from saved arguments.

        Raises
        ------
        ValueError
            If ``include_sample_calls`` is not one of the supported values.
        """
        config: dict[str, Any] = {"sampler_class": self.__class__.__name__}
        if include_sample_calls is False:
            return config
        if include_sample_calls is True:
            include_sample_calls = "all"
        if not isinstance(include_sample_calls, str):
            raise ValueError(
                "include_sample_calls must be 'last', 'all', or False; "
                f"received {include_sample_calls!r}"
            )

        calls = getattr(self.sample, "calls", None)
        if calls is None:
            logger.warning(
                "Sampler does not have a sample method with calls attribute."
            )
            return config
        if include_sample_calls.lower() == "last":
            call_kwargs = dict(calls.kwargs[-1]) if calls.kwargs else None
            if call_kwargs is not None:
                for runtime_key in (
                    "callbacks",
                    "checkpoint_callback",
                    "resume_from",
                ):
                    call_kwargs.pop(runtime_key, None)
            config["sample_calls"] = {
                "args": calls.args[-1] if calls.args else None,
                "kwargs": call_kwargs,
            }
        elif include_sample_calls.lower() == "all":
            call_history = calls.to_dict(list_to_dict=True)
            for call_kwargs in call_history["kwargs"].values():
                for runtime_key in (
                    "callbacks",
                    "checkpoint_callback",
                    "resume_from",
                ):
                    call_kwargs.pop(runtime_key, None)
            config["sample_calls"] = call_history
        else:
            raise ValueError(
                "include_sample_calls must be 'last', 'all', or False"
            )
        return config

    def _array_samples(self, particles: Array) -> Samples:
        return Samples(
            particles,
            parameters=self.parameters,
            xp=array_namespace(particles),
            dtype=particles.dtype,
        )

    def _log_prior_array(self, particles: Array) -> Array:
        return self.log_prior(self._array_samples(particles))

    def _log_likelihood_array(self, particles: Array) -> Array:
        return self.log_likelihood(self._array_samples(particles))

    def _log_posterior_array(self, particles: Array) -> Array:
        return self._log_prior_array(particles) + self._log_likelihood_array(
            particles
        )

    def _proposal(self) -> FlowProposal:
        return self._validated_proposal

    def _particle_transform(self) -> ParticleTransform:
        return self.preconditioning_transform

    def _checkpoint_writers(
        self,
        file_path: str | Path | None,
        every: int | None,
        callback: CheckpointCallback | None = None,
    ) -> list[CheckpointWriter]:
        every = every or 1
        writers: list[CheckpointWriter] = []
        if file_path is not None:
            writer_class = (
                PickleCheckpointWriter
                if Path(file_path).suffix.lower() in (".pkl", ".pickle")
                else HDF5CheckpointWriter
            )
            writers.append(writer_class(file_path, every=every))
        if callback is not None:
            writers.append(CallbackCheckpointWriter(callback, every=every))
        return writers

    def _initial_state(
        self,
        n_particles: int,
        posterior: TemperedPosterior | None = None,
        *,
        rng: RNGLike = None,
    ) -> ParticleState:
        state = draw_initial_state(
            self._proposal(),
            n_particles,
            posterior=posterior,
            rng=rng,
            xp=self.xp,
        )
        state = state.with_updates(metadata={**state.metadata, "beta": 0.0})
        return self._validate_initial_state(state)

    def _validate_initial_state(self, state: ParticleState) -> ParticleState:
        self._validated_proposal._validate(state.particles)
        return state

    def _mcmc_initial_state(
        self, n_particles: int, *, rng: RNGLike = None
    ) -> ParticleState:
        state = draw_mcmc_initial_state(
            self._proposal(),
            n_particles,
            self._log_posterior_array,
            rng=rng,
            xp=self.xp,
        )
        return self._validate_initial_state(state)


__all__ = [
    "CallbackCheckpointWriter",
    "Sampler",
    "load_checkpoint",
]
