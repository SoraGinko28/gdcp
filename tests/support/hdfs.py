"""Local filesystem-backed fake HDFS client for tests."""

import shutil
from types import SimpleNamespace


class _DiskClient:
    def __init__(self, root):
        self.root = root

    def path(self, remote):
        return self.root / remote.lstrip("/")

    def mkdirs(self, remote, *, create_parent=False):
        self.path(remote).mkdir(parents=create_parent, exist_ok=True)

    def list_status(self, remote):
        return [
            SimpleNamespace(
                path="/" + p.relative_to(self.root).as_posix(),
                isdir=p.is_dir(),
                length=p.stat().st_size,
            )
            for p in self.path(remote).iterdir()
        ]

    def read(self, remote):
        return self.path(remote).open("rb")

    def create(self, remote):
        return self.path(remote).open("xb")

    def rename(self, src, dst, overwrite=False):
        if not overwrite and self.path(dst).exists():
            raise FileExistsError(dst)
        self.path(src).replace(self.path(dst))

    def delete(self, remote, recursive=False):
        path = self.path(remote)
        shutil.rmtree(path) if recursive else path.unlink()
