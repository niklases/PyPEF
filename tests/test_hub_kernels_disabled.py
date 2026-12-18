# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
pypef.plm disables transformers' Hub kernels by default: with them enabled, PLM
training (model.train() re-kernelizes) downloads kernels-community/rotary and fails
with "could not verify publisher trust status" whenever the Hub request fails.

Each case runs in a fresh interpreter, because the default is applied at import time
and the test process may already have imported pypef.plm.
"""

import os
import subprocess
import sys

import pytest

pytest.importorskip('transformers.integrations.hub_kernels')

_CHECK = (
    'import pypef.plm, os; '
    'from transformers.integrations.hub_kernels import _kernels_enabled; '
    'print(os.environ["USE_HUB_KERNELS"], _kernels_enabled())'
)


def _run(env_value):
    env = dict(os.environ)
    env.pop('USE_HUB_KERNELS', None)
    if env_value is not None:
        env['USE_HUB_KERNELS'] = env_value
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [repo_root, env.get('PYTHONPATH')]))
    out = subprocess.run([sys.executable, '-c', _CHECK], env=env, capture_output=True,
                         text=True, check=True, timeout=300)
    return out.stdout.strip().splitlines()[-1]


def test_hub_kernels_disabled_by_default():
    assert _run(None) == 'NO False'


def test_explicit_user_setting_wins():
    assert _run('YES') == 'YES True'
