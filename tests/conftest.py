import os

import pytest

from gw_mf_engine.search import _backend


@pytest.fixture(autouse=True)
def require_device(request):
    if request.node.get_closest_marker("gpu"):
        if os.getenv("GW_MF_REQUIRE_GPU") == "1":
            _backend("hip")
        elif _backend("auto")[0] != "hip":
            pytest.skip("An accessible HIP backend is required")
