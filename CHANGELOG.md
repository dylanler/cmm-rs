# Changelog

## Unreleased

### Added

- Linux, macOS, and Windows checks and tag-triggered binary builds.
- An executable Rust embedding example and a manual stdio MCP setup example.
- Contribution guidelines, issue and pull request templates, and MCP Registry metadata.

### Fixed

- Included the Apache 2.0 license and completed Cargo package metadata and workspace dependency versions.
- Use the platform home directory for the default memory file and user-level harness configs.
- Escape paths in generated Codex configuration and reject invalid existing JSON without replacing it.
- Keep stdio as the default server transport and reject simultaneous stdio and HTTP flags.
- Report memory store write errors to stdio MCP and HTTP clients rather than returning success.
