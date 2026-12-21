import functools
import io
import logging
import pickle
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import array_api_compat.numpy as np_xp
import h5py
import pytest
from array_api_compat import array_namespace

from aspire.utils import (
    asarray,
    build_particle_transform,
    configure_logger,
    convert_dtype,
    dump_state,
    function_id,
    get_flow_class,
    resolve_dtype,
)


@pytest.mark.parametrize(
    ("backend", "module", "class_name"),
    [
        ("zuko", "sequince_density.flows.zuko", "ZukoFlow"),
        ("flowjax", "sequince_density.flows.flowjax", "FlowJax"),
    ],
)
def test_get_flow_class_builtin(
    backend: str, module: str, class_name: str
) -> None:
    implementation = pytest.importorskip(module)
    assert get_flow_class(backend) is getattr(implementation, class_name)
    with pytest.raises(NotImplementedError, match="Flow matching"):
        get_flow_class(backend, flow_matching=True)


def test_get_flow_class_plugin(monkeypatch: pytest.MonkeyPatch) -> None:
    flow_class = type("PluginFlow", (), {"xp": np_xp})
    load = Mock(return_value=flow_class)
    entry_points = Mock(
        return_value=[SimpleNamespace(name="Custom", load=load)]
    )
    monkeypatch.setattr("importlib.metadata.entry_points", entry_points)

    assert get_flow_class("custom") is flow_class
    entry_points.assert_called_once_with(group="aspire.flows")
    load.assert_called_once_with()
    with pytest.raises(NotImplementedError, match="Flow matching"):
        get_flow_class("custom", flow_matching=True)


@pytest.mark.parametrize("attributes", [{}, {"xp": None}])
def test_get_flow_class_plugin_requires_namespace(
    monkeypatch: pytest.MonkeyPatch, attributes: dict[str, Any]
) -> None:
    flow_class = type("PluginFlow", (), attributes)
    entry_point = SimpleNamespace(
        name="custom", load=Mock(return_value=flow_class)
    )
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda **kwargs: [entry_point]
    )
    with pytest.raises(ValueError, match="does not define an `xp` attribute"):
        get_flow_class("custom")


def test_get_flow_class_unknown_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry_point = SimpleNamespace(name="custom", load=Mock())
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda **kwargs: [entry_point]
    )
    with pytest.raises(ValueError, match="Unknown backend 'missing'") as error:
        get_flow_class("missing")
    assert "['zuko', 'flowjax', 'custom']" in str(error.value)
    entry_point.load.assert_not_called()


@pytest.mark.parametrize(
    "prior_bounds",
    [
        None,
        {},
        {"other": (0.0, 1.0)},
        {"angle": (-np_xp.inf, 1.0)},
        {"angle": (0.0, np_xp.inf)},
        {"angle": (np_xp.nan, 1.0)},
        {"angle": (0.0, np_xp.nan)},
        {"angle": (0.0,)},
    ],
    ids=lambda value: value,
)
def test_particle_transform_requires_finite_periodic_bounds(
    prior_bounds: dict[str, tuple[float, ...]] | None,
) -> None:
    with pytest.raises(ValueError, match="Periodic parameter 'angle'.*finite"):
        build_particle_transform(
            parameters=["other", "angle"],
            prior_bounds=prior_bounds,
            periodic_parameters=["angle"],
        )


def test_particle_transform_validates_every_periodic_parameter() -> None:
    with pytest.raises(ValueError, match="Periodic parameter 'second'"):
        build_particle_transform(
            parameters=["first", "second"],
            prior_bounds={"first": (0.0, 1.0)},
            periodic_parameters=["first", "second"],
        )


def test_particle_transform_rejects_undeclared_periodic_parameter() -> None:
    with pytest.raises(ValueError, match="Periodic parameter 'angle'"):
        build_particle_transform(
            parameters=["other"],
            prior_bounds={"angle": (0.0, 1.0)},
            periodic_parameters=["angle"],
        )


def test_particle_transform_wraps_periodic_coordinates(xp: Any) -> None:
    transform = build_particle_transform(
        parameters=["angle", "other"],
        prior_bounds={"angle": (0.0, 2.0)},
        periodic_parameters=["angle"],
        affine_transform=False,
    )
    particles = xp.asarray([[-0.5, 3.0], [2.5, -4.0]])
    transformed, _, _ = transform.forward(particles)
    expected = xp.asarray([[1.5, 3.0], [0.5, -4.0]])
    assert bool(xp.all(xp.abs(transformed - expected) < 1e-7))


@pytest.mark.parametrize(
    ("bounded_transform", "limit"),
    [("logit", 4.59511985013459), ("probit", 2.32634787404084)],
)
def test_bounded_transform_preserves_custom_epsilon(
    xp: Any, bounded_transform: str, limit: float
) -> None:
    transform = build_particle_transform(
        parameters=["x"],
        prior_bounds={"x": (0.0, 1.0)},
        bounded_transform=bounded_transform,
        affine_transform=False,
        eps=0.01,
    )
    particles = xp.asarray([[0.0], [0.5], [1.0]], dtype=xp.float64)
    transformed, log_det, auxiliary = transform.forward(particles)
    expected = xp.asarray([[-limit], [0.0], [limit]], dtype=xp.float64)
    assert bool(xp.all(xp.abs(transformed - expected) < 1e-10))

    restored, inverse_log_det = transform.inverse(
        transformed, auxiliary=auxiliary
    )
    expected_particles = xp.asarray([[0.01], [0.5], [0.99]])
    assert bool(xp.all(xp.abs(restored - expected_particles) < 1e-7))
    assert bool(xp.all(xp.abs(log_det + inverse_log_det) < 1e-10))


def _array_api(name):
    if name == "numpy":
        return np_xp
    if name == "jax":
        return pytest.importorskip("jax.numpy")
    if name == "torch":
        return pytest.importorskip("array_api_compat.torch")
    raise ValueError(f"Unknown array API: {name}")


@pytest.mark.parametrize(
    ("source_api", "target_api", "dtype_name"),
    [
        ("numpy", "torch", "float32"),
        ("torch", "numpy", "float64"),
        ("jax", "torch", "float16"),
    ],
    ids=lambda value: value,
)
def test_convert_dtype_cross_namespace(source_api, target_api, dtype_name):
    source_xp = _array_api(source_api)
    target_xp = _array_api(target_api)
    source_dtype = source_xp.asarray(
        0, dtype=getattr(source_xp, dtype_name)
    ).dtype
    expected = target_xp.asarray(0, dtype=getattr(target_xp, dtype_name)).dtype

    converted = convert_dtype(source_dtype, target_xp)
    assert converted == expected


def test_convert_dtype_from_string():
    jnp = _array_api("jax")
    assert convert_dtype("float32", jnp) == jnp.float32


def test_convert_dtype_same_namespace_returns_original():
    dtype = np_xp.dtype("float32")
    converted = convert_dtype(dtype, np_xp)
    assert converted == dtype


def test_convert_dtype_none_returns_none():
    assert convert_dtype(None, np_xp) is None


def test_convert_dtype_invalid_raises():
    with pytest.raises(ValueError):
        convert_dtype("not_a_real_dtype", np_xp)


@pytest.mark.parametrize(
    ("api_name", "dtype_name"),
    [
        ("numpy", "float32"),
        ("torch", "float64"),
        ("jax", "float16"),
    ],
    ids=lambda value: value,
)
def test_resolve_dtype_from_string(api_name, dtype_name):
    xp = _array_api(api_name)
    assert resolve_dtype(dtype_name, xp) == getattr(xp, dtype_name)


@pytest.mark.parametrize(
    ("api_name", "dtype_name"),
    [("numpy", "int32"), ("torch", "float32"), ("jax", "float64")],
    ids=lambda value: value,
)
def test_resolve_dtype_from_api_dtype(api_name, dtype_name):
    xp = _array_api(api_name)
    dtype = xp.asarray(0, dtype=getattr(xp, dtype_name)).dtype
    assert resolve_dtype(dtype, xp) == dtype


def test_resolve_dtype_passes_through_torch_dtype():
    torch_xp = _array_api("torch")
    dtype = torch_xp.float32
    assert resolve_dtype(dtype, torch_xp) is dtype


def test_resolve_dtype_errors_on_unknown():
    with pytest.raises(ValueError):
        resolve_dtype("not_a_real_dtype", np_xp)


@pytest.mark.parametrize(
    ("input_api", "target_api"),
    [
        ("numpy", "torch"),
        ("numpy", "jax"),
        ("torch", "jax"),
        ("torch", "numpy"),
        ("jax", "numpy"),
        ("jax", "torch"),
    ],
    ids=lambda value: value,
)
@pytest.mark.parametrize("dtype", [None, "float32", "float64"])
def test_asarray(input_api, target_api, dtype):
    xp_input = _array_api(input_api)
    xp_target = _array_api(target_api)
    arr = xp_input.asarray([1, 2, 3])
    converted = asarray(arr, xp_target, dtype=dtype)
    namespace = array_namespace(converted)
    assert namespace is xp_target
    assert np_xp.allclose(converted, [1, 2, 3])
    assert (
        converted.dtype == resolve_dtype(dtype, xp=namespace)
        if dtype
        else arr.dtype
    )


@pytest.mark.parametrize("target_api", ["numpy", "jax"])
def test_asarray_torch_grad(target_api):
    torch_xp = _array_api("torch")
    xp_target = _array_api(target_api)
    arr = torch_xp.tensor([1.0, 2.0, 3.0], requires_grad=True)
    converted = asarray(arr, xp_target)
    namespace = array_namespace(converted)
    assert namespace is xp_target
    assert np_xp.allclose(converted, [1.0, 2.0, 3.0])


def test_dump_state_round_trip(tmp_path):
    state = {"foo": [1, 2, 3], "bar": {"nested": "ok"}}
    filename = tmp_path / "checkpoint.h5"
    with h5py.File(filename, "w") as fp:
        dump_state(state, fp, path="checkpoints", dsetname="state")
        stored = fp["checkpoints"]["state"][...]
    restored = pickle.loads(stored.tobytes())
    assert restored == state


# Define a simple function for testing
def _foo(x):
    return x


@pytest.mark.parametrize(
    "fn", [lambda x: x, functools.partial(lambda x, y: x, y=1), _foo]
)
def test_function_id(fn):
    fn_id = function_id(fn)
    assert isinstance(fn_id, str)
    # Calling again should give the same result
    assert fn_id == function_id(fn)


@pytest.mark.parametrize("log_file", [None, "test.log"])
def test_configure_logger(tmp_path, caplog, log_file):
    if log_file is not None:
        log_file = tmp_path / log_file
    logger = configure_logger(log_level="DEBUG", log_file=log_file)

    with caplog.at_level("DEBUG"):
        logger.debug("This is a debug message.")
        logger.info("This is an info message.")
    assert "This is a debug message." in caplog.text
    assert "This is an info message." in caplog.text

    if log_file is not None:
        with open(log_file, "r") as f:
            logs = f.read()
        assert "This is a debug message." in logs
        assert "This is an info message." in logs


def test_configure_logger_captures_sequince_by_default(monkeypatch):
    stream = io.StringIO()
    aspire_logger = logging.getLogger("aspire")
    sequince_logger = logging.getLogger("sequince")
    monkeypatch.setattr(aspire_logger, "handlers", [])
    monkeypatch.setattr(sequince_logger, "handlers", [])
    monkeypatch.setattr(sequince_logger, "propagate", True)

    configure_logger(stream=stream)
    logging.getLogger("sequince.steps.log").info("SMC iteration 1")

    output = stream.getvalue()
    assert "sequince.steps.log - INFO - SMC iteration 1" in output
    assert sequince_logger.handlers == aspire_logger.handlers
    assert sequince_logger.propagate is False


def test_enable_scipy_array_api():
    import os

    from aspire.utils import enable_scipy_array_api

    # Clear the environment variable if it exists
    orig_val = os.environ.pop("SCIPY_ARRAY_API", None)

    enable_scipy_array_api()
    assert os.environ.get("SCIPY_ARRAY_API") == "1"
    # Restore original environment variable
    if orig_val is not None:
        os.environ["SCIPY_ARRAY_API"] = orig_val


def test_enable_scipy_array_api_respects_existing_setting():
    import os

    from aspire.utils import enable_scipy_array_api

    orig_val = os.environ.get("SCIPY_ARRAY_API", None)
    os.environ["SCIPY_ARRAY_API"] = "0"

    # Catching warnings to verify that a warning is issued
    with pytest.warns(RuntimeWarning, match="SCIPY_ARRAY_API=0"):
        enable_scipy_array_api()
    assert os.environ.get("SCIPY_ARRAY_API") == "0"
    # Reset the environment variable for other tests
    if orig_val is not None:
        os.environ["SCIPY_ARRAY_API"] = orig_val
    else:
        os.environ.pop("SCIPY_ARRAY_API", None)
