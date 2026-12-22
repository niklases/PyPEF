# PyPEF - Pythonic Protein Engineering Framework
# https://github.com/niklases/PyPEF
# SPDX-FileCopyrightText: 2021-2026 Niklas Siedhoff
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Pinned Hugging Face revisions of the pretrained PLMs (pypef/plm/utils.py).

PyPEF loads ProSST with trust_remote_code=True, i.e. it executes modeling code from
the Hub, and the golden zero-shot values of the test suite refer to specific weights.
Both are pinned to a commit hash per model. Covered here:

- the pins are full commit hashes, and the Dockerfile preloads the same ones,
- resolve_revision prefers an explicit revision over the pin,
- is_model_cached finds a pinned snapshot without refs/main (a pinned download does
  not write that file; without this, a run would go online every time and fail in the
  offline Docker image) and does not accept a different revision's snapshot,
- load_model_and_tokenizer applies the pin to config, model and tokenizer.

No model is downloaded: the loaders are stubs.
"""

import os
import re

import pytest

from pypef.plm.utils import (
    PINNED_REVISIONS, is_model_cached, load_model_and_tokenizer, resolve_revision
)

DOCKERFILE = os.path.join(os.path.dirname(__file__), '..', 'Dockerfile')
PROSST = 'AI4Protein/ProSST-2048'


def test_pins_are_commit_hashes():
    assert PROSST in PINNED_REVISIONS, "ProSST runs remote code and must stay pinned"
    for model, revision in PINNED_REVISIONS.items():
        assert re.fullmatch(r'[0-9a-f]{40}', revision), f"{model}: {revision}"


def test_dockerfile_preloads_the_pinned_revisions():
    """The image caches what PyPEF loads, so that it works without network."""
    with open(DOCKERFILE) as fh:
        dockerfile = fh.read()
    args = dict(re.findall(r'^ARG (\w+_REVISION)=([0-9a-f]{40})\s*$', dockerfile, re.M))
    assert sorted(args.values()) == sorted(PINNED_REVISIONS.values()), (
        f"Dockerfile ARG revisions {args} do not match PINNED_REVISIONS "
        f"{PINNED_REVISIONS}"
    )
    # Every pinned model is preloaded, and at its ARG (not a hard-coded hash)
    for arg, revision in args.items():
        model = next(m for m, r in PINNED_REVISIONS.items() if r == revision)
        assert f"'{model}', trust_remote_code=True, revision='${arg}'" in dockerfile \
            or f"'{model}', revision='${arg}'" in dockerfile, \
            f"{model} is not preloaded at ${arg}"


def test_resolve_revision():
    assert resolve_revision(PROSST) == PINNED_REVISIONS[PROSST]
    assert resolve_revision(PROSST, 'c0ffee') == 'c0ffee'   # explicit wins
    assert resolve_revision('some/unpinned-model') is None  # Hub's main branch


def _cache_with_snapshot(tmp_path, revision, write_ref=False):
    repo = tmp_path / f'models--{PROSST.replace("/", "--")}'
    (repo / 'snapshots' / revision).mkdir(parents=True)
    if write_ref:
        (repo / 'refs').mkdir()
        (repo / 'refs' / 'main').write_text(revision)
    return str(tmp_path)


def test_is_model_cached_finds_pinned_snapshot_without_refs_main(tmp_path):
    pinned = PINNED_REVISIONS[PROSST]
    cache_dir = _cache_with_snapshot(tmp_path, pinned)
    exists, snapshot_dir, _ = is_model_cached(PROSST, cache_dir, revision=pinned)
    assert exists and snapshot_dir.endswith(pinned)
    # Without a revision only refs/main counts, which a pinned download does not write
    assert is_model_cached(PROSST, cache_dir)[0] is False


def test_is_model_cached_rejects_a_different_revision(tmp_path):
    cache_dir = _cache_with_snapshot(tmp_path, 'a' * 40, write_ref=True)
    exists, snapshot_dir, _ = is_model_cached(
        PROSST, cache_dir, revision=PINNED_REVISIONS[PROSST])
    assert exists is False and snapshot_dir is None
    assert is_model_cached(PROSST, cache_dir)[0] is True  # refs/main route unchanged


def test_is_model_cached_on_an_empty_cache(tmp_path):
    missing = str(tmp_path / 'nope')
    assert is_model_cached(PROSST, missing, revision='a' * 40)[0] is False
    assert is_model_cached(PROSST, str(tmp_path), revision='a' * 40)[0] is False


class _Stub:
    """Records the from_pretrained kwargs instead of downloading anything."""

    calls: list = []

    def __init__(self):
        self.config = type('C', (), {'hidden_size': 2, 'vocab_size': 3})()

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.calls.append((path, kwargs))
        return cls()


# A pinned model without ProSST's weight-parity handling, which needs a real model
ESM = 'facebook/esm2_t33_650M_UR50D'


@pytest.mark.parametrize('requested, expected', [
    (None, PINNED_REVISIONS[ESM]),  # pinned default
    ('b' * 40, 'b' * 40),           # explicit revision wins
])
def test_load_model_and_tokenizer_uses_the_revision(monkeypatch, tmp_path, requested, expected):
    import pypef.plm.utils as plm_utils

    class Model(_Stub):
        calls = []

    class Tokenizer(_Stub):
        calls = []

    monkeypatch.setattr(plm_utils, 'AutoConfig', Model)
    load_model_and_tokenizer(
        ESM, cache_dir=str(tmp_path), model_loader=Model,
        tokenizer_loader=Tokenizer, revision=requested
    )
    assert Model.calls and Tokenizer.calls, "config, model and tokenizer must be loaded"
    for _path, kwargs in Model.calls + Tokenizer.calls:
        assert kwargs['revision'] == expected
