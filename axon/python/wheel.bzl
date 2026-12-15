"""Macro for building Python wheels for multiple Python versions.

This module provides functionality to build Python wheel packages
that support multiple Python versions. For C++ extension modules,
each Python version requires a separate build with the corresponding
Python toolchain.
"""

load("@rules_python//python:packaging.bzl", "py_wheel")

_PYTHON_VERSIONS = ["3.12", "3.13", "3.14", "3.15"]

def _copy_to_dir_impl(ctx):
    out_dir = ctx.actions.declare_directory(ctx.attr.dirname)

    # Helper script to copy files
    # We use a script to avoid command line length limits if there are many files
    script = """
    out_dir="$1"
    match_pattern="$2"
    rpath="$3"
    shift 3
    
    

    mkdir -p "$out_dir"
    
    for f in "$@"; do
        basename=$(basename "$f")
        
        # Skip fully versioned files (.so.X.Y.Z)
        if [[ "$basename" =~ \\.so\\.[0-9]+\\.[0-9]+ ]]; then
            continue
        fi
        
        # If this is an unversioned .so, check if a .so.X version exists in the input list
        if [[ "$basename" == *.so ]]; then
            has_versioned=false
            for other in "$@"; do
                other_base=$(basename "$other")
                if [[ "$other_base" != "$basename" && "$other_base" == "${basename}."* && ! "$other_base" =~ \\.so\\.[0-9]+\\.[0-9]+ ]]; then
                    has_versioned=true
                    break
                fi
            done
            if [[ "$has_versioned" == true ]]; then
                continue
            fi
        fi
        
        # Check pattern match using case (portable)
        case "$basename" in
            $match_pattern)
                if [[ -f "$f" ]]; then
                    cp -L "$f" "$out_dir/"
                    chmod +w "$out_dir/$basename"
                    if [[ -n "$rpath" ]] && [[ "$basename" == *.so* ]]; then
                        patchelf --set-rpath "$rpath" "$out_dir/$basename"
                    fi
                fi
                ;;
        esac
    done
    """

    ctx.actions.run_shell(
        inputs = ctx.files.srcs,
        outputs = [out_dir],
        command = script,
        arguments = [out_dir.path, ctx.attr.match_pattern, ctx.attr.rpath] + [f.path for f in ctx.files.srcs],
        mnemonic = "CopyAndPatchFiles",
        use_default_shell_env = True,
    )

    return [DefaultInfo(files = depset([out_dir]), runfiles = ctx.runfiles(files = [out_dir]))]

copy_to_dir = rule(
    implementation = _copy_to_dir_impl,
    attrs = {
        "srcs": attr.label_list(allow_files = True),
        "dirname": attr.string(default = "libs"),
        "match_pattern": attr.string(default = "*"),
        "rpath": attr.string(default = ""),
    },
)

def axon_python_wheel(name, version, description = "", **kwargs):
    """Build a native Axon wheel for the selected CPython toolchain.

    Args:
      name: Name for the wheel target
      version: Project version from version.bzl.
      description: Package description
      **kwargs: Additional arguments passed to py_wheel
    """

    python_abi = select({
        "@rules_python//python/config_settings:is_python_" + version: "cp" + version.replace(".", "")
        for version in _PYTHON_VERSIONS
    })
    py_wheel(
        name = name,
        distribution = "axon-ucx",
        version = version,
        summary = description or "Axon Runtime Python bindings for distributed execution",
        python_tag = python_abi,
        abi = python_abi,
        platform = "linux_x86_64",
        python_requires = ">=3.12,<3.16",
        requires = ["numpy"],
        # Package metadata
        author = "He Jia",
        author_email = "mofhejia@163.com",
        license = "Apache-2.0",
        project_urls = {"Homepage": "https://github.com/MoFHeka/execution-ucx"},
        classifiers = [
            "Development Status :: 3 - Alpha",
            "Intended Audience :: Developers",
            "Programming Language :: Python :: 3",
            "Programming Language :: Python :: Implementation :: CPython",
            "Topic :: Software Development :: Libraries :: Python Modules",
        ] + ["Programming Language :: Python :: " + version for version in _PYTHON_VERSIONS],
        **kwargs,
    )
