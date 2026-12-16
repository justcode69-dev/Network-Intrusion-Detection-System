import hashlib

import pytest

from nids.download import download


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "source.zip"
    path.write_bytes(b"hello nids")
    return path


def test_download_verifies_then_skips(source, tmp_path):
    dest = tmp_path / "raw" / "data.zip"
    good = hashlib.sha256(b"hello nids").hexdigest()
    download(source.as_uri(), dest, good)
    assert dest.read_bytes() == b"hello nids"

    source_uri = source.as_uri()
    source.unlink()  # a second call must not need the source
    assert download(source_uri, dest, good) == dest


def test_bad_checksum_leaves_no_file(source, tmp_path):
    dest = tmp_path / "raw" / "data.zip"
    with pytest.raises(ValueError, match="Checksum mismatch"):
        download(source.as_uri(), dest, "0" * 64)
    assert list(dest.parent.iterdir()) == []
