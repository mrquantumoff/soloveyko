const STORAGE_KEY = "soloveyko.mcpAutoEnable";

export function readMcpAutoEnable(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

export function writeMcpAutoEnable(enabled: boolean): void {
  try {
    localStorage.setItem(STORAGE_KEY, enabled ? "true" : "false");
  } catch {
    // Storage can be unavailable; preference lasts for this session only.
  }
}
