# Axon UCX

Axon provides Python bindings for a distributed runtime built on UCX active messages and Axon RPC. The published wheels support CPython 3.12, 3.13, 3.14, and 3.15 with the GIL enabled on Linux x86-64 with glibc 2.39 or newer.

```sh
python -m pip install axon-ucx
```

The `.tar.gz` source distribution builds the CPU extension locally for the same CPython versions. It requires Bazel 7.7.1 and the native build tools and UCX runtime dependencies listed in the [publishing workflow](https://github.com/MoFHeka/execution-ucx/blob/main/.github/workflows/publish.yml).

See the [Axon repository](https://github.com/MoFHeka/execution-ucx) for examples and SDK documentation.
