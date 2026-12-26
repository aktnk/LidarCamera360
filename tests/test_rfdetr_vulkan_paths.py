"""The Vulkan masker must open paths outside ASCII, whatever the Windows code page."""
import subprocess

import pytest

from raven_app.mask_resources import (
    resolve_vulkan_executable,
    resolve_vulkan_shaders_dir,
)

FOLDER = '日本語 ção Ж'  # no single Windows code page holds all of these


def test_vulkan_masker_opens_a_model_outside_ascii(tmp_path):
    executable = resolve_vulkan_executable()
    shaders = resolve_vulkan_shaders_dir(executable) if executable else None
    if executable is None or shaders is None:
        pytest.skip('the Vulkan masker is not built')
    folder = tmp_path / FOLDER
    folder.mkdir()
    model = folder / 'model.rvk'
    model.write_bytes(b'not a model')
    result = subprocess.run([str(executable), '--model', str(model), '--shaders', str(shaders)],
                            check=False, capture_output=True, timeout=60)
    output = (result.stdout + result.stderr).decode('utf-8', 'replace')
    assert result.returncode == 1
    if 'RVK' not in output and 'Unicode' not in output:
        pytest.skip(f'no usable Vulkan device: {output.strip()}')
    # The file was found and read: only its content is wrong.
    assert 'Invalid RVK file size' in output
