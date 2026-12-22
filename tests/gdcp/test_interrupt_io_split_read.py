"""Regression test for `_InterruptIO` forwarding `FileIO` split-read state."""

from pathlib import Path

from gdcp.backend import _InterruptIO
from gdtensor_conn.iobackend import _SPLIT_READ_BYTES, FileIO


def test_interrupt_io_supports_fileio_split_read(tmp_path: Path) -> None:
    payload = bytes(range(256)) * (_SPLIT_READ_BYTES // 256)
    target = tmp_path / "contiguous_2mib.bin"
    target.write_bytes(payload)

    io = _InterruptIO(FileIO())
    buf = bytearray(len(payload))
    io._pread_strided(0, str(target), 0, len(payload), (), (), buf)
    assert bytes(buf) == payload
