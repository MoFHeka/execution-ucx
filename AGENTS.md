# AGENTS.md

## Environment Settings
- Using the Bazel executable from the `axon` conda environment
- Run Python tests and benchmarks run in `axon` conda environment

## Style Settings
- You may not use `throw` except it's strictly necessary. Use return code based method instead.

## Test Settings
- Running corresponding c++ tests and Python tests after making any modification

## Lint Settings
- Running `bazel run //:format` after making any modification

## Other Requirements
- When the request is unclear, reject the request and ask me directly until everything is clear.
- You must ensure that there's no redundant and temporary code after making modification
- Before submitting PR, changes must be reviewed by human
