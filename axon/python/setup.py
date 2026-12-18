import os
import subprocess
import sys
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist

_SETUP_DIR = Path(__file__).resolve().parent
_EMBEDDED_WORKSPACE = _SETUP_DIR / "bazel_workspace"
_WORKSPACE = (
    _EMBEDDED_WORKSPACE if _EMBEDDED_WORKSPACE.is_dir() else _SETUP_DIR.parent.parent
)


class BazelSdist(sdist):
    def make_release_tree(self, base_dir, files):
        # Editable builds can leave native binaries and UCX symlinks in the
        # Python package. The sdist must build those files from its own sources.
        files = [name for name in files if ".so" not in Path(name).name]
        super().make_release_tree(base_dir, files)
        destination = Path(base_dir) / _EMBEDDED_WORKSPACE.name
        if _WORKSPACE == _EMBEDDED_WORKSPACE:
            copytree(
                _WORKSPACE,
                destination,
                ignore=ignore_patterns("bazel-*", "MODULE.bazel.lock", "__pycache__"),
            )
            return

        sources = subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--",
                ".bazelignore",
                ".bazelrc",
                ".bazelversion",
                "BUILD.bazel",
                "LICENSE",
                "MODULE.bazel",
                "version.bzl",
                "axon",
                "build_deps",
                "rpc_core",
                "scripts",
                "test_code",
                "test_cuda",
                "third_party",
                "ucx_context",
            ],
            cwd=_WORKSPACE,
        )
        for name in sources.split(b"\0")[:-1]:
            relative = Path(os.fsdecode(name))
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            copy2(_WORKSPACE / relative, output)


class BazelExtension(Extension):
    def __init__(self, name, bazel_target):
        super().__init__(name, sources=[])
        self.bazel_target = bazel_target


class BazelBuildExt(build_ext):
    """Build the extension and place its UCX libraries alongside it."""

    def run(self):
        try:
            subprocess.check_call(
                ["bazel", "version"],
                cwd=_WORKSPACE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            raise RuntimeError("Bazel must be installed to build this extension.")

        if sys.implementation.name != "cpython" or sys.version_info[:2] not in (
            (3, 12),
            (3, 14),
        ):
            raise RuntimeError("Axon requires CPython 3.12 or 3.14.")
        flags = [f"--config=python3{sys.version_info.minor}"]
        if _WORKSPACE == _EMBEDDED_WORKSPACE:
            flags += ["--config=cpu", "--symlink_prefix=/"]
        targets = [
            self.extensions[0].bazel_target,
            "//axon/python:copy_ucx_core_libs",
            "//axon/python:copy_ucx_transport_libs",
        ]
        print(f"Building with Bazel: {' '.join(targets)}")
        subprocess.check_call(["bazel", "build", *flags, *targets], cwd=_WORKSPACE)
        bazel_bin = subprocess.check_output(
            ["bazel", "info", *flags, "bazel-bin"], cwd=_WORKSPACE, text=True
        ).strip()
        bazel_axon = Path(bazel_bin) / "axon" / "python" / "axon"
        extension = _SETUP_DIR / self.get_ext_fullpath(self.extensions[0].name)
        extension.parent.mkdir(parents=True, exist_ok=True)
        install = _symlink if self.inplace else copy2
        install(bazel_axon / "_axon.so", extension)
        for name in ("libs", "ucx_modules"):
            output = extension.parent / name
            output.mkdir(parents=True, exist_ok=True)
            for library in (bazel_axon / name).iterdir():
                install(library, output / library.name)

    def build_extension(self, ext):
        # Handled in run(); nothing to do here.
        pass


def _symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


setup(
    ext_modules=[
        BazelExtension("axon._axon", "//axon/python:axon/_axon.so"),
    ],
    cmdclass={"build_ext": BazelBuildExt, "sdist": BazelSdist},
    packages=["axon"],
)
