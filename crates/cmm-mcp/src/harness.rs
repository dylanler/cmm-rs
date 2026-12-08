//! One-command plug-and-play harness configurator.
//!
//! Generates (and optionally installs) ready-to-use MCP & hook configs for:
//! - Claude Code (`.mcp.json` + Claude Code hooks)
//! - OpenAI Codex CLI (`~/.codex/config.toml`)
//! - T3 Code (`.t3code/mcp.json`)
//! - Google Antigravity (`~/.gemini/antigravity/mcp_config.json`)
//! - Cursor (`.cursor/mcp.json`)
//! - Windsurf (`~/.codeium/windsurf/mcp_config.json`)
//! - Generic MCP JSON

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Harness {
    ClaudeCode,
    Codex,
    T3Code,
    Antigravity,
    Cursor,
    Windsurf,
    Generic,
}

impl Harness {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "claude" | "claude-code" | "claudecode" => Some(Self::ClaudeCode),
            "codex" | "codex-cli" | "openai-codex" => Some(Self::Codex),
            "t3" | "t3-code" | "t3code" => Some(Self::T3Code),
            "antigravity" | "google-antigravity" | "gemini-antigravity" => Some(Self::Antigravity),
            "cursor" => Some(Self::Cursor),
            "windsurf" => Some(Self::Windsurf),
            "generic" | "mcp" => Some(Self::Generic),
            _ => None,
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::Codex => "OpenAI Codex CLI",
            Self::T3Code => "T3 Code",
            Self::Antigravity => "Google Antigravity",
            Self::Cursor => "Cursor",
            Self::Windsurf => "Windsurf",
            Self::Generic => "Generic MCP",
        }
    }

    pub fn default_config_path(&self, project_scoped: bool) -> PathBuf {
        let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        match self {
            Self::ClaudeCode => {
                if project_scoped {
                    PathBuf::from(".mcp.json")
                } else {
                    home.join(".claude.json")
                }
            }
            Self::Codex => home.join(".codex/config.toml"),
            Self::T3Code => PathBuf::from(".t3code/mcp.json"),
            Self::Antigravity => home.join(".gemini/antigravity/mcp_config.json"),
            Self::Cursor => {
                if project_scoped {
                    PathBuf::from(".cursor/mcp.json")
                } else {
                    home.join(".cursor/mcp.json")
                }
            }
            Self::Windsurf => home.join(".codeium/windsurf/mcp_config.json"),
            Self::Generic => PathBuf::from("mcp.json"),
        }
    }
}

pub struct GeneratedConfig {
    pub harness: Harness,
    pub target_path: PathBuf,
    pub content: String,
    pub notes: String,
}

pub fn generate_config(
    harness: Harness,
    binary_path: &str,
    store_path: &str,
    project_scoped: bool,
) -> GeneratedConfig {
    let target_path = harness.default_config_path(project_scoped);

    match harness {
        Harness::Codex => {
            let content = format!(
                "[mcp_servers.cmm]\ncommand = {}\nargs = [\"serve\", \"--stdio\", \"--store\", {}]\n",
                toml_string(binary_path),
                toml_string(store_path)
            );
            GeneratedConfig {
                harness,
                target_path,
                content,
                notes:
                    "Append to ~/.codex/config.toml (or run with --apply to install automatically)."
                        .into(),
            }
        }
        Harness::ClaudeCode => {
            let cfg = json!({
                "mcpServers": {
                    "cmm": {
                        "command": binary_path,
                        "args": ["serve", "--stdio", "--store", store_path]
                    }
                }
            });
            let notes = format!(
                "One-liner alternative: `claude mcp add cmm -- {binary_path} serve --stdio --store {store_path}`\nOptional Claude Code PreCompact hook: `cmm consolidate --store {store_path}`"
            );
            GeneratedConfig {
                harness,
                target_path,
                content: serde_json::to_string_pretty(&cfg).unwrap(),
                notes,
            }
        }
        _ => {
            let cfg = json!({
                "mcpServers": {
                    "cmm": {
                        "command": binary_path,
                        "args": ["serve", "--stdio", "--store", store_path]
                    }
                }
            });
            GeneratedConfig {
                harness,
                target_path,
                content: serde_json::to_string_pretty(&cfg).unwrap(),
                notes: format!(
                    "Drop into {} or run `cmm init {} --apply` to merge safely without overwriting existing MCP servers.",
                    harness.default_config_path(project_scoped).display(),
                    match harness {
                        Harness::T3Code => "t3-code",
                        Harness::Antigravity => "antigravity",
                        Harness::Cursor => "cursor",
                        Harness::Windsurf => "windsurf",
                        _ => "generic",
                    }
                ),
            }
        }
    }
}

fn toml_string(value: &str) -> String {
    let mut quoted = serde_json::to_string(value).unwrap();
    if quoted.contains('\u{7f}') {
        quoted = quoted.replace('\u{7f}', "\\u007f");
    }
    quoted
}

/// Safely merge `cmm` MCP server entry into an existing JSON or TOML harness config.
pub fn apply_config(gen: &GeneratedConfig) -> std::io::Result<()> {
    if let Some(parent) = gen.target_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    if gen.harness == Harness::Codex {
        let mut existing = if gen.target_path.exists() {
            fs::read_to_string(&gen.target_path)?
        } else {
            String::new()
        };
        if !existing.contains("[mcp_servers.cmm]") {
            if !existing.is_empty() && !existing.ends_with('\n') {
                existing.push('\n');
            }
            existing.push('\n');
            existing.push_str(&gen.content);
            fs::write(&gen.target_path, existing)?;
        }
        return Ok(());
    }

    merge_json_mcp(&gen.target_path, &gen.content)
}

fn merge_json_mcp(path: &Path, new_json: &str) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};

    let incoming: Value =
        serde_json::from_str(new_json).map_err(|e| Error::new(ErrorKind::InvalidInput, e))?;
    let cmm_entry = incoming
        .pointer("/mcpServers/cmm")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "missing cmm server configuration"))?;
    let mut root: Value = match fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw).map_err(|e| Error::new(ErrorKind::InvalidData, e))?,
        Err(e) if e.kind() == ErrorKind::NotFound => json!({}),
        Err(e) => return Err(e),
    };
    let servers = root
        .as_object_mut()
        .ok_or_else(|| Error::new(ErrorKind::InvalidData, "expected a JSON object"))?
        .entry("mcpServers")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidData,
                "expected mcpServers to be an object",
            )
        })?;
    servers.insert("cmm".into(), Value::Object(cmm_entry.clone()));

    fs::write(path, serde_json::to_string_pretty(&root).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_codex_config_escapes_windows_paths_and_quotes() {
        let config = generate_config(
            Harness::Codex,
            r"C:\Program Files\cmm.exe",
            "C:\\Users\\Ada\\a\"b.json",
            false,
        );
        assert!(config
            .content
            .contains(r#"command = "C:\\Program Files\\cmm.exe""#));
        assert!(config.content.contains(r#""C:\\Users\\Ada\\a\"b.json""#));
    }

    #[test]
    fn merge_preserves_invalid_config_and_other_servers() {
        let path = std::env::temp_dir().join(format!("cmm-harness-{}.json", std::process::id()));
        let incoming = r#"{"mcpServers":{"cmm":{"command":"cmm"}}}"#;
        for existing in ["{ unfinished", "[]", r#"{"mcpServers":[]}"#] {
            fs::write(&path, existing).unwrap();
            assert_eq!(
                merge_json_mcp(&path, incoming).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
            assert_eq!(fs::read_to_string(&path).unwrap(), existing);
        }
        fs::write(
            &path,
            r#"{"mcpServers":{"other":{"command":"other"}},"setting":true}"#,
        )
        .unwrap();
        merge_json_mcp(&path, incoming).unwrap();
        let result: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(
            result,
            json!({"mcpServers":{"cmm":{"command":"cmm"},"other":{"command":"other"}},"setting":true})
        );
        fs::remove_file(path).unwrap();
    }
}
