"""
A CPU-only torch wheel (PyPI's default on Windows) makes every PLM/DCA computation
run on the CPU. get_device() warns about that once when an NVIDIA GPU is present.
"""
import logging

import pytest
import torch

from pypef.utils import helpers


@pytest.fixture
def no_cuda(monkeypatch):
    """A machine with an NVIDIA GPU whose torch reports no usable CUDA device."""
    monkeypatch.setattr(helpers, '_warned_about_unused_gpu', False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    monkeypatch.setattr(helpers, 'get_nvidia_gpu_info_pynvml',
                        lambda: ('NVIDIA GeForce RTX 5090', '580.196.07'))


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_cpu_only_torch_build_is_reported_once(no_cuda, monkeypatch, caplog):
    monkeypatch.setattr(torch.version, 'cuda', None)
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cpu'
        assert helpers.get_device() == 'cpu'  # warned once, not per call
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert 'CPU-only build' in msgs[0] and 'RTX 5090' in msgs[0]
    assert 'download.pytorch.org/whl/cu' in msgs[0]  # how to fix it


def test_cuda_build_without_a_usable_device_is_reported(no_cuda, monkeypatch, caplog):
    monkeypatch.setattr(torch.version, 'cuda', '13.2')
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cpu'
    msgs = _warnings(caplog)
    assert len(msgs) == 1
    assert 'torch.cuda.is_available() is False' in msgs[0]
    assert 'CPU-only build' not in msgs[0]  # different cause, different advice


@pytest.mark.parametrize('gpu_info', [
    ('NVMLError', 'no driver'),                      # no NVIDIA driver
    pytest.param(None, id='nvml-raises'),            # pynvml missing or no GPU listed
])
def test_no_nvidia_gpu_warns_nothing(monkeypatch, caplog, gpu_info):
    monkeypatch.setattr(helpers, '_warned_about_unused_gpu', False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)

    def info():
        if gpu_info is None:
            raise IndexError('no GPU information found')
        return gpu_info

    monkeypatch.setattr(helpers, 'get_nvidia_gpu_info_pynvml', info)
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cpu'
    assert _warnings(caplog) == []


def test_available_cuda_device_is_used_without_warning(monkeypatch, caplog):
    monkeypatch.setattr(helpers, '_warned_about_unused_gpu', False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    with caplog.at_level(logging.WARNING, logger='pypef'):
        assert helpers.get_device() == 'cuda'
    assert _warnings(caplog) == []
