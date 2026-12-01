"""Smoke check for the optional fastcoref dependency.

This file used to be a standalone script that called ``sys.exit`` at import time.
Under pytest that aborted the whole collection with an INTERNALERROR, so the
offline gate could not run at all. It is now a regular test that skips when the
optional package is missing and is excluded from the offline gate through the
``model`` and ``network`` markers.
"""

import pytest

pytest.importorskip("fastcoref", reason="fastcoref is an optional dependency")


@pytest.mark.model
@pytest.mark.network
def test_fastcoref_model_can_be_created():
    """The optional coreference model can be instantiated on CPU."""
    from fastcoref import FCoref

    model = FCoref(device="cpu")

    assert model is not None
