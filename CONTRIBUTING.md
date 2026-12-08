# Contributing to cmm-rs

For a bug, include the cmm version, OS, Rust toolchain (if built from source),
and the smallest reproducible example. Don't attach memory stores or configs
that contain private data. For larger changes, open an issue first to discuss
the user problem and proposed approach.

## Local checks

Use stable Rust. Run these from the workspace root:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked
cargo test --workspace --all-targets --locked
cargo test --workspace --doc --locked
cargo run --locked -p cmm-memory --example remember_and_recall
```

For changes to GPU support, also run `cargo check --workspace --all-features --locked`.
The standard checks use the CPU-only build and don't require a GPU or an API key.
Include a regression test for behavior changes and add a changelog entry for
user-facing changes.

## Releasing (maintainers)

Keep the workspace version, local dependency versions, and both versions in
`server.json` in sync. Update the changelog and check the packaged files from a
checkout with symlink support (each crate links to the two root license files).
Use `cargo publish --dry-run --workspace --locked` to verify all workspace
packages together. If your Cargo version cannot verify unpublished dependencies
in a workspace run, dry-run and release in dependency order: `cmm-core`,
`cmm-memory`, `cmm-mcp`, then `cmm-cli` and `cmm-eval`.

A matching `v<version>` tag builds both binaries for Linux, macOS, and Windows
and uploads archives to the workflow run. The workflow does not create a
GitHub Release or publish crates. Attach the archives to a GitHub Release
separately. List the server in the MCP Registry only after the corresponding
`cmm-cli` package is available on crates.io.
