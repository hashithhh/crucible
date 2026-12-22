"""The published weights are checked before they are saved or loaded."""

import hashlib

import pytest

from scripts.try_prompt import download


def test_download_saves_only_a_file_that_matches(tmp_path):
    source = tmp_path / "source.pt"
    source.write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    target = tmp_path / "checkpoints" / "model.pt"

    with pytest.raises(ValueError, match="checksum"):
        download(target, source.as_uri(), "0" * 64)
    assert not target.exists()

    download(target, source.as_uri(), good)
    assert target.read_bytes() == b"weights"
