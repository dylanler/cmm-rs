use std::io::Write;
use std::process::{Command, Stdio};

use serde_json::Value;

#[test]
fn serve_defaults_to_stdio() {
    let store = std::env::temp_dir().join(format!("cmm-cli-test-{}.json", std::process::id()));
    let mut child = Command::new(env!("CARGO_BIN_EXE_cmm"))
        .args(["serve", "--device", "cpu", "--store"])
        .arg(store)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"}\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success());
    let reply: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(reply["result"]["serverInfo"]["name"], "cmm-rs");
}

#[test]
fn serve_rejects_conflicting_transport_options() {
    let output = Command::new(env!("CARGO_BIN_EXE_cmm"))
        .args(["serve", "--stdio", "--http", "invalid address"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot be used with"));
}

#[test]
fn init_uses_platform_home_for_user_config_and_store() {
    let home = std::env::temp_dir().join("cmm example home");
    let output = Command::new(env!("CARGO_BIN_EXE_cmm"))
        .env(if cfg!(windows) { "USERPROFILE" } else { "HOME" }, &home)
        .args(["init", "cursor"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(&home.join(".cursor/mcp.json").display().to_string()));
    let store = home.join(".cmm-rs").join("memory.json");
    assert!(stdout.contains(&serde_json::to_string(&store).unwrap()));
}

#[cfg(windows)]
#[test]
fn windows_defaults_to_legacy_store_only_when_profile_store_is_missing() {
    let root = std::env::temp_dir().join(format!("cmm-legacy-home-{}", std::process::id()));
    let home = root.join("profile");
    let legacy = root.join(".cmm-rs").join("memory.json");
    let preferred = home.join(".cmm-rs").join("memory.json");
    std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
    std::fs::create_dir_all(preferred.parent().unwrap()).unwrap();
    std::fs::write(&legacy, "").unwrap();
    let init = || {
        let output = Command::new(env!("CARGO_BIN_EXE_cmm"))
            .current_dir(&root)
            .env_remove("HOME")
            .env("USERPROFILE", &home)
            .args(["init", "cursor"])
            .output()
            .unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap()
    };
    let legacy_output = init();
    std::fs::write(&preferred, "").unwrap();
    let preferred_output = init();
    std::fs::remove_dir_all(&root).unwrap();
    assert!(legacy_output
        .contains(&serde_json::to_string(&legacy.strip_prefix(&root).unwrap()).unwrap()));
    assert!(preferred_output.contains(&serde_json::to_string(&preferred).unwrap()));
}
