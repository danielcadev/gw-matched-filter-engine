import os

import pytest

from gw_mf_engine.search import _backend


@pytest.fixture(scope="session")
def gpu_backend():
    """Allow an explicit vendor for tests on machines with both runtimes."""
    requested = os.getenv("GW_MF_GPU", "auto")
    if requested not in ("auto", "hip", "cuda"):
        pytest.fail("GW_MF_GPU must be auto, hip or cuda")
    name, _ = _backend(requested)
    if name == "cpu":
        if os.getenv("GW_MF_REQUIRE_GPU") == "1":
            pytest.fail("No accessible HIP or CUDA device")
        pytest.skip("An accessible HIP or CUDA device is required")
    return name
