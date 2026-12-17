# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Compatibility shim applied before transformers builds an attention mask.

transformers >= 5 asks torch on every mask build whether a CUDA graph capture is
underway (masking_utils.sdpa_mask -> is_tracing -> is_cuda_stream_capturing).
torch.cuda.is_current_stream_capturing calls into the CUDA runtime without checking
torch.cuda.is_available() first. With a CUDA-built wheel (what requirements.txt
installs) on a machine with no usable NVIDIA driver, that call raises on Linux - which
transformers catches - but faults with an access violation on Windows, killing the
process. Since no capture can be underway when CUDA is unavailable, answering False
without entering the C call is correct as well as safe.
"""

import torch

import logging
logger = logging.getLogger('pypef.plm')


def _no_capture_possible() -> bool:
    """Stand-in for torch.cuda.is_current_stream_capturing when CUDA is unavailable:
    without CUDA no graph capture can be underway."""
    return False


def ensure_safe_cuda_capture_query() -> bool:
    """Returns True if the guard was installed."""
    if torch.cuda.is_available():
        return False
    patched = False
    # Patch the public alias and the defining module, so callers that reach the
    # function as torch.cuda.graphs.is_current_stream_capturing are covered too.
    for module in (torch.cuda, getattr(torch.cuda, 'graphs', None)):
        if module is not None and hasattr(module, 'is_current_stream_capturing'):
            module.is_current_stream_capturing = _no_capture_possible
            patched = True
    if patched:
        logger.debug('No CUDA device available: torch.cuda.is_current_stream_capturing '
                     'replaced by a constant False to avoid a crash inside transformers.')
    return patched


ensure_safe_cuda_capture_query()
