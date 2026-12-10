import { useCallback, useEffect, useId, useState } from "react";
import type { McpClientId, McpClientStatus, McpIntegrationsStatus } from "../api";
import { call } from "../backend";
import { readMcpAutoEnable, writeMcpAutoEnable } from "../mcpSettings";
import { Icon, Modal } from "../ui";

interface Props {
  onClose: () => void;
  onError: (message: string) => void;
}

function statusBadge(client: McpClientStatus): { label: string; tone: string } {
  if (client.error) return { label: "Config error", tone: "error" };
  if (client.outdated) return { label: "Outdated path", tone: "warn" };
  if (client.enabled) return { label: "Enabled", tone: "ok" };
  if (client.detected) return { label: "Detected", tone: "info" };
  return { label: "Not detected", tone: "muted" };
}

export function SettingsDialog({ onClose, onError }: Props) {
  const [status, setStatus] = useState<McpIntegrationsStatus | null>(null);
  const [autoEnable, setAutoEnable] = useState(() => readMcpAutoEnable());
  const [busy, setBusy] = useState<McpClientId | "auto" | null>(null);
  const [copied, setCopied] = useState(false);
  const [announcement, setAnnouncement] = useState("");
  const autoId = useId();

  const load = useCallback(async () => {
    try {
      setStatus(await call("mcp_integrations"));
    } catch (e) {
      onError(`Couldn't read MCP settings: ${String(e)}`);
    }
  }, [onError]);

  useEffect(() => {
    void load();
  }, [load]);

  const toggleAutoEnable = async (next: boolean) => {
    if (busy) return;
    setAutoEnable(next);
    writeMcpAutoEnable(next);
    if (!next) return;
    setBusy("auto");
    try {
      const res = await call("auto_enable_mcp");
      setStatus(res.status);
      const names = res.status.clients.filter((c) => res.updated.includes(c.id)).map((c) => c.name);
      setAnnouncement(names.length ? `Enabled for ${names.join(", ")}` : "No agents needed changes");
      for (const err of res.errors) {
        onError(`Could not configure ${err.client}: ${err.message}`);
      }
    } catch (e) {
      onError(`Could not auto-enable MCP: ${String(e)}`);
    } finally {
      setBusy(null);
    }
  };

  const setClientEnabled = async (client: McpClientStatus, enabled: boolean) => {
    if (busy) return;
    if (!enabled && autoEnable && client.detected) {
      setAutoEnable(false);
      writeMcpAutoEnable(false);
    }
    setBusy(client.id);
    try {
      setStatus(await call("set_mcp_integration", { client: client.id, enabled }));
      setAnnouncement(`${client.name} ${enabled ? "enabled" : "disabled"}`);
    } catch (e) {
      onError(`Could not update ${client.name}: ${String(e)}`);
    } finally {
      setBusy(null);
    }
  };

  const manualJson = status
    ? JSON.stringify(
        {
          mcpServers: {
            soloveyko: {
              command: status.command,
              args: status.args,
            },
          },
        },
        null,
        2,
      )
    : "";

  const copySnippet = async () => {
    if (!manualJson) return;
    try {
      await navigator.clipboard.writeText(manualJson);
      setCopied(true);
      setAnnouncement("Config copied");
      setTimeout(() => setCopied(false), 1600);
    } catch {
      onError("Could not copy config to clipboard");
    }
  };

  return (
    <Modal
      title="Settings"
      onClose={onClose}
      footer={
        <>
          <span className="spacer" />
          <button className="primary" onClick={onClose}>
            Done
          </button>
        </>
      }
    >
      <div className="settings-section">
        <h3>AI agents (MCP)</h3>
        <div className="settings-auto">
          <input
            id={`${autoId}-input`}
            type="checkbox"
            checked={autoEnable}
            aria-disabled={busy !== null}
            aria-describedby={`${autoId}-desc`}
            onChange={(e) => void toggleAutoEnable(e.target.checked)}
          />
          <div>
            <label className="settings-auto-title" htmlFor={`${autoId}-input`}>
              Auto-enable MCP for Claude &amp; Codex
            </label>
            <p className="muted" id={`${autoId}-desc`}>
              Automatically registers Soloveyko&apos;s MCP server in detected Claude Code, Claude Desktop, and Codex configs and refreshes the path on startup.
            </p>
          </div>
        </div>

        {status ? (
          <div className="mcp-clients" aria-busy={busy !== null}>
            {status.clients.map((client) => {
              const badge = statusBadge(client);
              const isBusy = busy !== null;
              return (
                <div key={client.id} className={`mcp-card${client.enabled ? " active" : ""}`} role="group" aria-labelledby={`${autoId}-${client.id}`}>
                  <div className="mcp-main">
                    <div className="mcp-head">
                      <span className="mcp-name" id={`${autoId}-${client.id}`}>
                        {client.name}
                      </span>
                      <span className={`mcp-badge mcp-badge-${badge.tone}`}>{badge.label}</span>
                    </div>
                    <div className="muted">{client.description}</div>
                    {client.configPath && <code className="mcp-path">{client.configPath}</code>}
                    {client.error && <div className="mcp-error">{client.error}</div>}
                  </div>
                  <div className="mcp-actions">
                    {client.outdated && (
                      <button className="primary" aria-disabled={isBusy} aria-label={`Update ${client.name}`} onClick={() => void setClientEnabled(client, true)}>
                        Update
                      </button>
                    )}
                    {client.enabled ? (
                      <button className="ghost" aria-disabled={isBusy} aria-label={`Disable ${client.name}`} onClick={() => void setClientEnabled(client, false)}>
                        Disable
                      </button>
                    ) : (
                      <button
                        className={client.detected ? "primary" : undefined}
                        aria-disabled={isBusy}
                        aria-label={`Enable ${client.name}`}
                        onClick={() => void setClientEnabled(client, true)}
                      >
                        Enable
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <p className="muted">Checking installed agents…</p>
        )}

        {status && (
          <details className="mcp-manual">
            <summary>Manual config (other MCP clients)</summary>
            <div className="mcp-snippet-wrap">
              <pre className="mcp-snippet">{manualJson}</pre>
              <button type="button" className="ghost" onClick={() => void copySnippet()}>
                <Icon name={copied ? "check" : "copy"} />
                {copied ? "Copied" : "Copy"}
              </button>
            </div>
          </details>
        )}
        <p className="sr-only" role="status">
          {busy ? "Updating…" : announcement}
        </p>
      </div>
    </Modal>
  );
}
