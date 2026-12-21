Checkpointing and Resuming
==========================

Aspire provides a few simple patterns to resume long runs.

.. warning::

   Saved flows and sampler checkpoints from the pre-Sequince Aspire backend
   cannot be resumed by this backend. Refit the proposal and start a new
   checkpoint file. Existing sample datasets can still be loaded independently.

Saving checkpoints while sampling
---------------------------------

- Pass ``checkpoint_path`` to :py:meth:`aspire.Aspire.sample_posterior`
  to write checkpoints as the sampler runs. Use ``checkpoint_every`` to control
  frequency. SMC also checkpoints at the last iteration, even if it falls
  between scheduled writes. Standalone MCMC checkpoints at the end of each
  chain block. Use ``.h5``/``.hdf5`` for HDF5 or ``.pkl``/``.pickle`` for a native
  Sequince pickle checkpoint. ``checkpoint_save_config`` controls Aspire metadata
  in HDF5 files. Pickle files contain sampler state only.
- For a convenience wrapper, wrap your sampling in
  ``with aspire.auto_checkpoint("run.h5", every=1): ...``. Inside the context,
  ``sample_posterior`` will default to checkpointing to that file, and the config/flow
  will be updated as needed. ``auto_checkpoint("run.pkl", every=1)`` also works,
  using the existing Aspire configuration and fitted flow when resuming.

What gets saved
^^^^^^^^^^^^^^^

- Both formats store Sequince's sampler state, iteration history, and RNG state.
  Pickle files can also be loaded with ``SMCCheckpoint.load_pickle("run.pkl")``.
- For HDF5, Sequince stores its runtime checkpoint under ``/checkpoint/runtime`` in the
  HDF5 file, with iteration history alongside it.
- In HDF5 files, Aspire writes ``/aspire_config`` for Aspire-level configuration,
  ``/sampler_config`` for sampler metadata, and ``/flow`` for the saved flow.
  If these already exist, they are overwritten when saving.
- For native Sequince checkpoints, sampler metadata may be read from either
  ``/sampler_config`` or an embedded ``/aspire_config`` entry. This does not
  make pre-migration checkpoint payloads compatible.

Resuming from a file
--------------------

- Use :py:meth:`aspire.Aspire.resume_from_file` to rebuild an Aspire instance and flow
  from an HDF5 checkpoint file containing Aspire metadata:

  .. code-block:: python

      aspire = Aspire.resume_from_file(
          "run.h5",
          log_likelihood=log_likelihood,
          log_prior=log_prior,
      )
      # Optionally continue checkpointing to the same file
      with aspire.auto_checkpoint("run.h5", every=1):
          samples = aspire.sample_posterior(...)

- ``resume_from_file`` loads the configuration, fitted flow, and latest
  checkpoint. It uses saved sampler options as defaults for
  ``sample_posterior``. Options in ``resume_kwargs`` override saved settings,
  and options passed directly to ``sample_posterior`` take precedence. Set
  ``max_n_steps`` again to limit the number of iterations in the resumed run.

Resuming with ``auto_checkpoint``
---------------------------------

- If you use ``auto_checkpoint(..., resume=True)`` with HDF5, it will attempt to load
  the flow and saved sampler settings when entering the context. If a checkpoint is
  found, it will also load that and prime the instance to resume sampling. If no
  checkpoint is found, it will load the flow and sampler settings (if present) and start
  fresh sampling.

  .. code-block:: python

      aspire = Aspire(...)

      with aspire.auto_checkpoint("run.h5", every=1, resume=True):
          # Flow with be loaded from the file if present and training will be skipped
          aspire.fit(...)
          # If a checkpoint was found, sampling will resume from that; otherwise it will start from scratch
          samples = aspire.sample_posterior(...)

- With a pickle checkpoint, configure the Aspire instance and provide its fitted
  proposal flow first. Specify the sampler and its options when resuming; pickle
  checkpoints do not store Aspire configuration or a separate proposal flow.

  .. code-block:: python

      with aspire.auto_checkpoint("run.pkl", every=1, resume=True):
          samples = aspire.sample_posterior(n_samples=..., sampler="smc")



Manual resume via ``sample_posterior`` args
-------------------------------------------

- Pass a checkpoint file path directly to ``resume_from`` on a configured Aspire
  instance with its fitted proposal flow. Both HDF5 and pickle files are supported:

  .. code-block:: python

      samples = aspire.sample_posterior(
          n_samples=...,
          sampler="smc",
          resume_from="run.pkl",
          checkpoint_path="run.pkl",  # optional: keep writing checkpoints
      )

- You can also pass a native ``SMCCheckpoint`` object or its ``to_dict()``
  representation. For example, load the checkpoint and saved flow from HDF5,
  then call ``sample_posterior``:

  .. code-block:: python

      from aspire.utils import AspireFile
      from sequince.checkpoint import SMCCheckpoint

      aspire = Aspire(..., flow_backend="zuko")
      with AspireFile("run.h5", "r") as f:
          aspire.load_flow(f, path="flow")
          checkpoint = SMCCheckpoint.load_hdf5(f, path="checkpoint")
      samples = aspire.sample_posterior(
          n_samples=..., sampler="smc", resume_from=checkpoint
      )

Notes and tips
--------------

- Checkpoint files may be HDF5 (``.h5``/``.hdf5``) or pickle (``.pkl``/``.pickle``).
  ``resume_from_file`` requires HDF5 with Aspire configuration and flow; use
  ``resume_from`` or ``auto_checkpoint`` on an existing instance for pickle files.
- If a checkpoint is missing in an HDF5 file (e.g., sampling never wrote one), the flow
  and config are still loaded; you can simply start sampling again and checkpointing
  will continue to the same file.
- For manual control, you can always call ``save_config`` / ``save_flow`` yourself
  on an :class:`aspire.utils.AspireFile`.
- SMC and MCMC samplers accept native Sequince iteration callbacks through
  ``callbacks``. Each callback receives ``(state, context, result)`` after an
  iteration and may return an updated context.
- They also accept ``checkpoint_callback`` and ``checkpoint_every`` for custom
  persistence. The callback receives a committed
  :class:`sequince.checkpoint.SMCCheckpoint`, which can be serialized directly
  or inspected before being sent elsewhere.
- When resuming from a pickle file or passing a runtime checkpoint directly,
  supply the sampler options to ``sample_posterior``.
