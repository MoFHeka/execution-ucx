import subprocess
import sys
import sysconfig
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns
from tempfile import TemporaryDirectory

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.sdist import sdist

_SETUP_DIR = Path(__file__).resolve().parent
_FROM_SDIST = (_SETUP_DIR / "MODULE.bazel").is_file()
_WORKSPACE = _SETUP_DIR if _FROM_SDIST else _SETUP_DIR.parent.parent
_WORKSPACE_FILES = (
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
    "third_party",
    "ucx_context",
)
_BAZEL_PYTHON_FILES = {
    "BUILD.bazel",
    "README.md",
    "_axon.exports",
    "axon",
    "requirements.txt",
    "requirements_lock.txt",
    "src",
    "tests.bzl",
    "wheel.bzl",
}
_IGNORE_GENERATED = ignore_patterns(
    ".*",
    "__pycache__",
    "*.egg-info",
    "*.pyc",
    "*.so",
    "*.so.*",
    "*_test.cpp",
    "bazel-*",
    "build",
    "dist",
)


def _ignore_workspace_files(directory, names):
    relative = Path(directory).relative_to(_WORKSPACE)
    if relative == Path("axon/python"):
        return set(names) - _BAZEL_PYTHON_FILES
    if relative == Path("axon/python/axon"):
        return _IGNORE_GENERATED(directory, names) | {"libs", "ucx_modules"}
    return _IGNORE_GENERATED(directory, names)


class BazelSdist(sdist):
    def make_release_tree(self, base_dir, files):
        # Keep packaging metadata at the root and preserve the Bazel paths
        # of the native sources and the Python package.
        workspace_sources = {*_WORKSPACE_FILES, "tests", "version.py"}
        files = [name for name in files if Path(name).parts[0] not in workspace_sources]
        super().make_release_tree(base_dir, files)
        release = Path(base_dir)
        for name in _WORKSPACE_FILES:
            source = _WORKSPACE / name
            if source.is_dir():
                copytree(
                    source,
                    release / name,
                    symlinks=True,
                    ignore=_ignore_workspace_files,
                )
            else:
                copy2(source, release / name)
        copy2(_WORKSPACE / "version.bzl", release / "version.py")


class BazelExtension(Extension):
    def __init__(self, name, bazel_target):
        super().__init__(name, sources=[])
        self.bazel_target = bazel_target


class BazelBuildExt(build_ext):
    """Build the extension and place its UCX libraries alongside it."""

    def run(self):
        if (
            sys.implementation.name != "cpython"
            or not (3, 12) <= sys.version_info[:2] < (3, 16)
            or sysconfig.get_config_var("Py_GIL_DISABLED")
        ):
            raise RuntimeError(
                "Axon requires CPython 3.12 through 3.15 with the GIL enabled."
            )

        try:
            subprocess.check_call(
                ["bazel", "version"],
                cwd=_WORKSPACE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            raise RuntimeError("Bazel must be installed to build this extension.")

        python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
        flags = [
            f"--repo_env=HERMETIC_PYTHON_VERSION={python_version}",
            f"--@rules_python//python/config_settings:python_version={python_version}",
        ]
        if _FROM_SDIST:
            flags += [
                "--config=cpu",
                "--config=release",
                "--strip=always",
                "--symlink_prefix=/",
            ]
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
        _install_native_file(
            bazel_axon / "_axon.so", extension, symlink=self.inplace, strip=_FROM_SDIST
        )
        for name in ("libs", "ucx_modules"):
            output = extension.parent / name
            output.mkdir(parents=True, exist_ok=True)
            for library in (bazel_axon / name).iterdir():
                _install_native_file(
                    library, output / library.name, symlink=self.inplace
                )

    def build_extension(self, ext):
        # Handled in run(); nothing to do here.
        pass


def _install_native_file(
    src: Path, dst: Path, *, symlink: bool, strip: bool = False
) -> None:
    # Bazel outputs can be read-only. Replace the destination directory entry
    # after staging the new file on the same filesystem.
    with TemporaryDirectory(dir=dst.parent) as directory:
        staged = Path(directory) / dst.name
        if symlink:
            staged.symlink_to(src)
        elif strip:
            subprocess.check_call(["strip", "--strip-all", "-o", staged, src])
        else:
            copy2(src, staged)
        staged.replace(dst)


setup(
    ext_modules=[
        BazelExtension("axon._axon", "//axon/python:axon/_axon.so"),
    ],
    cmdclass={"build_ext": BazelBuildExt, "sdist": BazelSdist},
    packages=["axon"],
    package_dir={"axon": "axon/python/axon"} if _FROM_SDIST else {},
)
