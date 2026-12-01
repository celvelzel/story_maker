"""What every NLU model that loads a transformer shares.

The intent classifier and the sentiment analyzer load a transformer in the
same way and defend it in the same way.  The version guard, the reset and
the input filter are written once here; the two models inherit them, which
is what the compatibility notes ask of a new NLU module.
"""
from __future__ import annotations

import inspect
import logging


class TransformerModelMixin:
    """The parts of a transformer-backed model that do not depend on the model.

    The model is expected to keep ``model``, ``tokenizer`` and ``device``
    as attributes; the mixin reads and resets them.
    """

    def _check_transformers_version(self) -> None:
        """Warn if transformers version is outside tested range."""
        # The warning belongs to the model that raised it, so the logger
        # follows the concrete class rather than this module.
        logger = logging.getLogger(self.__class__.__module__)
        try:
            import transformers
            v = getattr(transformers, "__version__", "unknown")
            major = int(v.split(".")[0])
            minor = int(v.split(".")[1])
            if major > 4 or (major == 4 and minor >= 50):
                logger.warning(
                    "transformers %s detected – version >= 4.50 may have breaking changes "
                    "in model/tokenizer compatibility. Tested range: 4.40–4.49.",
                    v,
                )
        except Exception:
            pass

    def _reset_model_state(self) -> None:
        """Reset model, tokenizer, and device to clean state."""
        self.model = None
        self.tokenizer = None
        self.device = None

    def _filter_model_inputs(self, inputs):
        """Filter tokenizer outputs to parameters accepted by model.forward."""
        signature = inspect.signature(self.model.forward)
        parameters = signature.parameters
        accepts_kwargs = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        if accepts_kwargs:
            return inputs

        allowed_keys = set(parameters.keys())
        return {key: value for key, value in inputs.items() if key in allowed_keys}
