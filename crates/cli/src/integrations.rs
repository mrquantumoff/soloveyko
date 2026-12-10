use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use toml_edit::{Array, DocumentMut, Item, Table, Value as TomlValue};

const SERVER_KEY: &str = "soloveyko";
const MCP_ARG: &str = "mcp";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum McpClientId {
    ClaudeCode,
    ClaudeDesktop,
    Codex,
}

impl McpClientId {
    pub const ALL: &[Self] = &[Self::ClaudeCode, Self::ClaudeDesktop, Self::Codex];

    pub fn name(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::ClaudeDesktop => "Claude Desktop",
            Self::Codex => "Codex",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Anthropic CLI (~/.claude.json user scope)",
            Self::ClaudeDesktop => "Claude desktop app (claude_desktop_config.json)",
            Self::Codex => "OpenAI Codex CLI & IDE extensions (~/.codex/config.toml)",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct McpClientStatus {
    pub id: McpClientId,
    pub name: &'static str,
    pub description: &'static str,
    pub config_path: String,
    pub detected: bool,
    pub enabled: bool,
    pub outdated: bool,
    pub configured_command: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct McpIntegrationsStatus {
    pub command: String,
    pub args: Vec<String>,
    pub clients: Vec<McpClientStatus>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct McpClientError {
    pub client: McpClientId,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AutoEnableMcpResult {
    pub status: McpIntegrationsStatus,
    pub updated: Vec<McpClientId>,
    pub errors: Vec<McpClientError>,
}

#[derive(Debug, Clone)]
pub struct EnvPaths {
    pub home_dir: Option<PathBuf>,
    pub config_dir: Option<PathBuf>,
    pub claude_config_dir: Option<PathBuf>,
    pub codex_home: Option<PathBuf>,
    pub path_dirs: Vec<PathBuf>,
}

fn env_nonempty(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
}

impl EnvPaths {
    pub fn from_system() -> Self {
        let path_dirs = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default();
        Self {
            home_dir: dirs::home_dir(),
            config_dir: dirs::config_dir(),
            claude_config_dir: env_nonempty("CLAUDE_CONFIG_DIR"),
            codex_home: env_nonempty("CODEX_HOME"),
            path_dirs,
        }
    }
}

pub fn current_mcp_command() -> Result<String> {
    #[cfg(target_os = "linux")]
    if let Some(appimage) = std::env::var_os("APPIMAGE").filter(|v| !v.is_empty()) {
        return Ok(appimage.to_string_lossy().into_owned());
    }
    let exe = std::env::current_exe().context("locating current soloveyko executable")?;
    Ok(exe.to_string_lossy().into_owned())
}

fn has_exe_in_path(dirs: &[PathBuf], name: &str) -> bool {
    for dir in dirs {
        #[cfg(windows)]
        {
            for ext in ["", ".exe", ".cmd", ".bat"] {
                if dir.join(format!("{name}{ext}")).is_file() {
                    return true;
                }
            }
        }
        #[cfg(not(windows))]
        {
            if dir.join(name).is_file() {
                return true;
            }
        }
    }
    false
}

struct ClientTarget {
    config_path: Option<PathBuf>,
    detected: bool,
}

fn resolve_target(env: &EnvPaths, client: McpClientId) -> ClientTarget {
    match client {
        McpClientId::ClaudeCode => {
            let (config_path, claude_dir) = if let Some(dir) = &env.claude_config_dir {
                (Some(dir.join(".claude.json")), Some(dir.clone()))
            } else if let Some(home) = &env.home_dir {
                (Some(home.join(".claude.json")), Some(home.join(".claude")))
            } else {
                (None, None)
            };
            let detected = config_path.as_ref().is_some_and(|p| p.exists())
                || claude_dir.as_ref().is_some_and(|d| d.exists())
                || has_exe_in_path(&env.path_dirs, "claude");
            ClientTarget { config_path, detected }
        }
        McpClientId::ClaudeDesktop => {
            let config_path = env
                .config_dir
                .as_ref()
                .map(|c| c.join("Claude").join("claude_desktop_config.json"));
            let detected = config_path.as_ref().is_some_and(|p| p.exists() || p.parent().is_some_and(Path::exists));
            ClientTarget { config_path, detected }
        }
        McpClientId::Codex => {
            let dir = env
                .codex_home
                .clone()
                .or_else(|| env.home_dir.as_ref().map(|h| h.join(".codex")));
            let config_path = dir.as_ref().map(|d| d.join("config.toml"));
            let detected = config_path.as_ref().is_some_and(|p| p.exists())
                || dir.as_ref().is_some_and(|d| d.exists())
                || has_exe_in_path(&env.path_dirs, "codex");
            ClientTarget { config_path, detected }
        }
    }
}

struct ParsedState {
    enabled: bool,
    outdated: bool,
    configured_command: Option<String>,
    error: Option<String>,
}

fn inspect_json_config(path: Option<&Path>, current_cmd: &str) -> ParsedState {
    let Some(path) = path else {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: Some("could not determine config directory".into()),
        };
    };
    if !path.exists() {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: None,
        };
    }
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            return ParsedState {
                enabled: false,
                outdated: false,
                configured_command: None,
                error: Some(format!("could not read {}: {e}", path.display())),
            };
        }
    };
    if raw.trim().is_empty() {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: None,
        };
    }
    let val: Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            return ParsedState {
                enabled: false,
                outdated: false,
                configured_command: None,
                error: Some(format!("invalid JSON in {}: {e}", path.display())),
            };
        }
    };
    let Some(entry) = val
        .get("mcpServers")
        .and_then(Value::as_object)
        .and_then(|s| s.get(SERVER_KEY))
        .and_then(Value::as_object)
    else {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: None,
        };
    };

    let configured_command = entry.get("command").and_then(Value::as_str).map(str::to_string);
    let configured_args: Vec<&str> = entry
        .get("args")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let enabled = configured_command.is_some();
    let outdated = enabled && (configured_command.as_deref() != Some(current_cmd) || configured_args != [MCP_ARG]);
    ParsedState {
        enabled,
        outdated,
        configured_command,
        error: None,
    }
}

fn inspect_toml_config(path: Option<&Path>, current_cmd: &str) -> ParsedState {
    let Some(path) = path else {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: Some("could not determine config directory".into()),
        };
    };
    if !path.exists() {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: None,
        };
    }
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            return ParsedState {
                enabled: false,
                outdated: false,
                configured_command: None,
                error: Some(format!("could not read {}: {e}", path.display())),
            };
        }
    };
    if raw.trim().is_empty() {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: None,
        };
    }
    let doc: DocumentMut = match raw.parse() {
        Ok(d) => d,
        Err(e) => {
            return ParsedState {
                enabled: false,
                outdated: false,
                configured_command: None,
                error: Some(format!("invalid TOML in {}: {e}", path.display())),
            };
        }
    };
    let Some(entry) = doc
        .get("mcp_servers")
        .and_then(Item::as_table_like)
        .and_then(|s| s.get(SERVER_KEY))
        .and_then(Item::as_table_like)
    else {
        return ParsedState {
            enabled: false,
            outdated: false,
            configured_command: None,
            error: None,
        };
    };

    let disabled = entry.get("enabled").and_then(Item::as_bool) == Some(false);
    let configured_command = entry.get("command").and_then(Item::as_str).map(str::to_string);
    let configured_args: Vec<&str> = entry
        .get("args")
        .and_then(Item::as_array)
        .map(|arr| arr.iter().filter_map(TomlValue::as_str).collect())
        .unwrap_or_default();
    let enabled = !disabled && configured_command.is_some();
    let outdated = enabled && (configured_command.as_deref() != Some(current_cmd) || configured_args != [MCP_ARG]);
    ParsedState {
        enabled,
        outdated,
        configured_command,
        error: None,
    }
}

fn atomic_write_config(path: &Path, content: &str, private_if_new: bool) -> Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "config".to_string());
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{name}.{}.{n}.tmp", std::process::id()));
    if let Err(e) = fs::write(&tmp, content.as_bytes()).with_context(|| format!("writing {}", tmp.display())) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let _ = fs::set_permissions(&tmp, meta.permissions());
        } else if private_if_new {
            let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
        }
    }
    #[cfg(not(unix))]
    let _ = private_if_new;
    if let Err(e) = fs::rename(&tmp, path).with_context(|| format!("renaming {} -> {}", tmp.display(), path.display())) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

fn set_json_enabled(path: &Path, client: McpClientId, cmd: &str, enabled: bool) -> Result<()> {
    let existed = path.exists();
    let raw = if existed {
        fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
    } else {
        String::new()
    };

    if !enabled && (!existed || raw.trim().is_empty()) {
        return Ok(());
    }

    let mut root: Value = if raw.trim().is_empty() {
        Value::Object(Map::new())
    } else {
        serde_json::from_str(&raw).with_context(|| format!("parsing JSON in {}", path.display()))?
    };
    let obj = root
        .as_object_mut()
        .with_context(|| format!("expected a JSON object at root of {}", path.display()))?;

    let private = client == McpClientId::ClaudeCode;
    if enabled {
        let servers = match obj.entry("mcpServers").or_insert_with(|| Value::Object(Map::new())) {
            Value::Object(m) => m,
            _ => bail!("`mcpServers` in {} is not a JSON object", path.display()),
        };
        let entry = match client {
            McpClientId::ClaudeCode => json!({
                "type": "stdio",
                "command": cmd,
                "args": [MCP_ARG],
            }),
            McpClientId::ClaudeDesktop => json!({
                "command": cmd,
                "args": [MCP_ARG],
            }),
            McpClientId::Codex => unreachable!(),
        };
        servers.insert(SERVER_KEY.to_string(), entry);
        let mut serialized = serde_json::to_string_pretty(&root)?;
        serialized.push('\n');
        atomic_write_config(path, &serialized, private)?;
    } else if let Some(Value::Object(servers)) = obj.get_mut("mcpServers")
        && servers.remove(SERVER_KEY).is_some()
    {
        let mut serialized = serde_json::to_string_pretty(&root)?;
        serialized.push('\n');
        atomic_write_config(path, &serialized, private)?;
    }
    Ok(())
}

fn set_toml_enabled(path: &Path, cmd: &str, enabled: bool) -> Result<()> {
    let existed = path.exists();
    let raw = if existed {
        fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?
    } else {
        String::new()
    };

    if !enabled && (!existed || raw.trim().is_empty()) {
        return Ok(());
    }

    let mut doc: DocumentMut = if raw.trim().is_empty() {
        DocumentMut::new()
    } else {
        raw.parse().with_context(|| format!("parsing TOML in {}", path.display()))?
    };

    if enabled {
        if !doc.contains_key("mcp_servers") {
            let mut tbl = Table::new();
            tbl.set_implicit(true);
            doc.insert("mcp_servers", Item::Table(tbl));
        }
        let servers = doc
            .get_mut("mcp_servers")
            .and_then(Item::as_table_like_mut)
            .with_context(|| format!("`mcp_servers` in {} is not a TOML table", path.display()))?;

        let needs_table = !servers.get(SERVER_KEY).is_some_and(Item::is_table_like);
        if needs_table {
            servers.insert(SERVER_KEY, Item::Table(Table::new()));
        }
        let entry = servers
            .get_mut(SERVER_KEY)
            .and_then(Item::as_table_like_mut)
            .expect("inserted table above");

        entry.insert("command", toml_edit::value(cmd));
        let mut arr = Array::new();
        arr.push(MCP_ARG);
        entry.insert("args", Item::Value(TomlValue::Array(arr)));
        if entry.get("enabled").and_then(Item::as_bool) == Some(false) {
            entry.remove("enabled");
        }
        atomic_write_config(path, &doc.to_string(), false)?;
    } else if let Some(servers) = doc.get_mut("mcp_servers").and_then(Item::as_table_like_mut)
        && servers.remove(SERVER_KEY).is_some()
    {
        if servers.is_empty() {
            doc.remove("mcp_servers");
        }
        atomic_write_config(path, &doc.to_string(), false)?;
    }
    Ok(())
}

pub fn status_with(env: &EnvPaths, current_cmd: &str) -> McpIntegrationsStatus {
    let clients = McpClientId::ALL
        .iter()
        .map(|&id| {
            let target = resolve_target(env, id);
            let parsed = match id {
                McpClientId::ClaudeCode | McpClientId::ClaudeDesktop => {
                    inspect_json_config(target.config_path.as_deref(), current_cmd)
                }
                McpClientId::Codex => inspect_toml_config(target.config_path.as_deref(), current_cmd),
            };
            McpClientStatus {
                id,
                name: id.name(),
                description: id.description(),
                config_path: target
                    .config_path
                    .map_or_else(String::new, |p| p.to_string_lossy().into_owned()),
                detected: target.detected,
                enabled: parsed.enabled,
                outdated: parsed.outdated,
                configured_command: parsed.configured_command,
                error: parsed.error,
            }
        })
        .collect();
    McpIntegrationsStatus {
        command: current_cmd.to_string(),
        args: vec![MCP_ARG.to_string()],
        clients,
    }
}

pub fn status() -> Result<McpIntegrationsStatus> {
    let cmd = current_mcp_command()?;
    Ok(status_with(&EnvPaths::from_system(), &cmd))
}

pub fn set_enabled_with(
    env: &EnvPaths,
    current_cmd: &str,
    client: McpClientId,
    enabled: bool,
) -> Result<McpIntegrationsStatus> {
    let target = resolve_target(env, client);
    let path = target
        .config_path
        .with_context(|| format!("could not determine config path for {}", client.name()))?;
    match client {
        McpClientId::ClaudeCode | McpClientId::ClaudeDesktop => set_json_enabled(&path, client, current_cmd, enabled)?,
        McpClientId::Codex => set_toml_enabled(&path, current_cmd, enabled)?,
    }
    Ok(status_with(env, current_cmd))
}

pub fn set_enabled(client: McpClientId, enabled: bool) -> Result<McpIntegrationsStatus> {
    let cmd = current_mcp_command()?;
    set_enabled_with(&EnvPaths::from_system(), &cmd, client, enabled)
}

pub fn auto_enable_detected_with(env: &EnvPaths, current_cmd: &str) -> AutoEnableMcpResult {
    let initial = status_with(env, current_cmd);
    let mut updated = Vec::new();
    let mut errors = Vec::new();
    for client in initial.clients {
        if !(client.detected || client.enabled) {
            continue;
        }
        if let Some(err) = client.error {
            errors.push(McpClientError { client: client.id, message: err });
            continue;
        }
        if !client.enabled || client.outdated {
            match set_enabled_with(env, current_cmd, client.id, true) {
                Ok(_) => updated.push(client.id),
                Err(e) => errors.push(McpClientError {
                    client: client.id,
                    message: format!("{e:#}"),
                }),
            }
        }
    }
    AutoEnableMcpResult {
        status: status_with(env, current_cmd),
        updated,
        errors,
    }
}

pub fn auto_enable_detected() -> Result<AutoEnableMcpResult> {
    let cmd = current_mcp_command()?;
    Ok(auto_enable_detected_with(&EnvPaths::from_system(), &cmd))
}

/// Ensures `OsString` unused lint never fires when Windows/Unix differs.
#[allow(dead_code)]
fn _keep_osstring(_: OsString) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_env(label: &str) -> (PathBuf, EnvPaths) {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("soloveyko-mcp-int-{label}-{}-{nanos}", std::process::id()));
        let home = root.join("home");
        let config = root.join("config");
        let bin = root.join("bin");
        fs::create_dir_all(&home).unwrap();
        fs::create_dir_all(&config).unwrap();
        fs::create_dir_all(&bin).unwrap();
        let env = EnvPaths {
            home_dir: Some(home),
            config_dir: Some(config),
            claude_config_dir: None,
            codex_home: None,
            path_dirs: vec![bin],
        };
        (root, env)
    }

    #[test]
    fn claude_code_preserves_keys_permissions_and_rejects_corrupt_json() {
        let (root, env) = temp_env("claude-code");
        let home = env.home_dir.as_ref().unwrap();
        let claude_json = home.join(".claude.json");
        fs::write(&claude_json, r#"{"numStartups": 5, "mcpServers": {"other": {"command": "node"}}}"#).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&claude_json, fs::Permissions::from_mode(0o600)).unwrap();
        }

        let s = status_with(&env, "/usr/bin/soloveyko");
        let cc = s.clients.iter().find(|c| c.id == McpClientId::ClaudeCode).unwrap();
        assert!(cc.detected);
        assert!(!cc.enabled);

        let after = set_enabled_with(&env, "/usr/bin/soloveyko", McpClientId::ClaudeCode, true).unwrap();
        let cc = after.clients.iter().find(|c| c.id == McpClientId::ClaudeCode).unwrap();
        assert!(cc.enabled);
        assert!(!cc.outdated);
        assert_eq!(cc.configured_command.as_deref(), Some("/usr/bin/soloveyko"));

        let parsed: Value = serde_json::from_str(&fs::read_to_string(&claude_json).unwrap()).unwrap();
        assert_eq!(parsed["numStartups"], 5);
        assert_eq!(parsed["mcpServers"]["other"]["command"], "node");
        assert_eq!(parsed["mcpServers"]["soloveyko"]["type"], "stdio");
        assert_eq!(parsed["mcpServers"]["soloveyko"]["args"], json!(["mcp"]));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&claude_json).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Disable removes only soloveyko
        let off = set_enabled_with(&env, "/usr/bin/soloveyko", McpClientId::ClaudeCode, false).unwrap();
        assert!(!off.clients.iter().find(|c| c.id == McpClientId::ClaudeCode).unwrap().enabled);
        let parsed: Value = serde_json::from_str(&fs::read_to_string(&claude_json).unwrap()).unwrap();
        assert!(parsed["mcpServers"].get("soloveyko").is_none());
        assert_eq!(parsed["mcpServers"]["other"]["command"], "node");

        // Corrupt JSON is reported in status and never overwritten
        fs::write(&claude_json, "{corrupt json").unwrap();
        let bad = status_with(&env, "/usr/bin/soloveyko");
        assert!(bad.clients.iter().find(|c| c.id == McpClientId::ClaudeCode).unwrap().error.is_some());
        assert!(set_enabled_with(&env, "/usr/bin/soloveyko", McpClientId::ClaudeCode, true).is_err());
        assert_eq!(fs::read_to_string(&claude_json).unwrap(), "{corrupt json");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn codex_toml_preserves_comments_extra_keys_and_handles_disabled_flag() {
        let (root, env) = temp_env("codex");
        let codex_dir = env.home_dir.as_ref().unwrap().join(".codex");
        fs::create_dir_all(&codex_dir).unwrap();
        let cfg = codex_dir.join("config.toml");
        fs::write(
            &cfg,
            "# Global Codex settings\nmodel = \"gpt-5\"\n\n[mcp_servers.other]\ncommand = \"npx\"\n\n[mcp_servers.soloveyko]\ncommand = \"/old/soloveyko\"\nargs = [\"mcp\"]\ntool_timeout_sec = 300\nenabled = false\n",
        )
        .unwrap();

        let s = status_with(&env, "/new/soloveyko");
        let cx = s.clients.iter().find(|c| c.id == McpClientId::Codex).unwrap();
        assert!(cx.detected);
        assert!(!cx.enabled);

        let on = set_enabled_with(&env, "/new/soloveyko", McpClientId::Codex, true).unwrap();
        let cx = on.clients.iter().find(|c| c.id == McpClientId::Codex).unwrap();
        assert!(cx.enabled);
        assert!(!cx.outdated);
        let written = fs::read_to_string(&cfg).unwrap();
        assert!(written.contains("# Global Codex settings"));
        assert!(written.contains("tool_timeout_sec = 300"));
        assert!(written.contains(r#"command = "/new/soloveyko""#));
        assert!(!written.contains("enabled = false"));

        // Outdated detection when path changes
        let outdated = status_with(&env, "/newer/soloveyko");
        assert!(outdated.clients.iter().find(|c| c.id == McpClientId::Codex).unwrap().outdated);

        // Disable leaves unrelated entries intact
        set_enabled_with(&env, "/newer/soloveyko", McpClientId::Codex, false).unwrap();
        let after = fs::read_to_string(&cfg).unwrap();
        assert!(after.contains("[mcp_servers.other]"));
        assert!(!after.contains("soloveyko"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn auto_enable_only_updates_detected_or_already_enabled_clients() {
        let (root, env) = temp_env("auto");
        // Mark Claude Code detected via binary in PATH, leave Claude Desktop & Codex undetected,
        // and create a pre-enabled outdated Claude Desktop config to confirm enabled clients get refreshed.
        fs::write(env.path_dirs[0].join("claude"), b"").unwrap();
        let desktop_cfg = env.config_dir.as_ref().unwrap().join("Claude/claude_desktop_config.json");
        fs::create_dir_all(desktop_cfg.parent().unwrap()).unwrap();
        fs::write(
            &desktop_cfg,
            r#"{"mcpServers":{"soloveyko":{"command":"/old/soloveyko","args":["mcp"]}}}"#,
        )
        .unwrap();

        let res = auto_enable_detected_with(&env, "/opt/soloveyko");
        assert!(res.errors.is_empty());
        assert_eq!(res.updated, vec![McpClientId::ClaudeCode, McpClientId::ClaudeDesktop]);
        let cc = res.status.clients.iter().find(|c| c.id == McpClientId::ClaudeCode).unwrap();
        let cd = res.status.clients.iter().find(|c| c.id == McpClientId::ClaudeDesktop).unwrap();
        let cx = res.status.clients.iter().find(|c| c.id == McpClientId::Codex).unwrap();
        assert!(cc.enabled && !cc.outdated);
        assert!(cd.enabled && !cd.outdated);
        assert!(!cx.detected && !cx.enabled);
        assert!(!env.home_dir.as_ref().unwrap().join(".codex/config.toml").exists());

        let _ = fs::remove_dir_all(&root);
    }
}
