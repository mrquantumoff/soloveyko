import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { readMcpAutoEnable, writeMcpAutoEnable } from "../mcpSettings";
import { SettingsDialog } from "./SettingsDialog";

const flush = () => act(() => new Promise((r) => setTimeout(r, 0)));

describe("SettingsDialog", () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeAll(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    if (!HTMLDialogElement.prototype.showModal) {
      HTMLDialogElement.prototype.showModal = function () {
        this.setAttribute("open", "");
      };
    }
  });

  beforeEach(() => {
    localStorage.clear();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    host.remove();
  });

  it("loads client statuses, auto-enables detected Claude & Codex, and allows per-client toggling", async () => {
    const onError = vi.fn();
    await act(async () => {
      root.render(<SettingsDialog onClose={() => {}} onError={onError} />);
    });
    await flush();

    expect(host.textContent).toContain("Claude Code");
    expect(host.textContent).toContain("Claude Desktop");
    expect(host.textContent).toContain("Codex");
    expect(onError).not.toHaveBeenCalled();

    const checkbox = host.querySelector<HTMLInputElement>('input[type="checkbox"]')!;
    expect(checkbox.checked).toBe(false);

    // Turning auto-enable ON enables detected Claude Code and Codex (leaving undetected Claude Desktop disabled).
    await act(async () => {
      checkbox.click();
    });
    await flush();

    expect(checkbox.checked).toBe(true);
    expect(readMcpAutoEnable()).toBe(true);
    const cards = Array.from(host.querySelectorAll(".mcp-card"));
    expect(cards).toHaveLength(3);
    expect(cards[0]!.textContent).toContain("Enabled");
    expect(cards[1]!.textContent).toContain("Not detected");
    expect(cards[2]!.textContent).toContain("Enabled");

    // Disabling a detected client turns auto-enable OFF so startup won't re-enable it.
    const disableClaude = cards[0]!.querySelector("button")!;
    expect(disableClaude.textContent).toBe("Disable");
    expect(disableClaude.getAttribute("aria-label")).toBe("Disable Claude Code");
    expect(cards[0]!.getAttribute("role")).toBe("group");
    await act(async () => {
      disableClaude.click();
    });
    await flush();

    expect(readMcpAutoEnable()).toBe(false);
    expect(checkbox.checked).toBe(false);
    expect(host.querySelector('[role="status"]')!.textContent).toBe("Claude Code disabled");
    expect(disableClaude.disabled).toBe(false);
    expect(cards[0]!.textContent).toContain("Detected");

    // Re-enabling a single client works independently of auto-enable.
    const enableDesktop = cards[1]!.querySelector("button")!;
    expect(enableDesktop.textContent).toBe("Enable");
    await act(async () => {
      enableDesktop.click();
    });
    await flush();
    expect(cards[1]!.textContent).toContain("Enabled");

    // Reset mock state back to clean for any subsequent tests.
    writeMcpAutoEnable(false);
    await act(async () => {
      cards[1]!.querySelector("button")!.click();
      cards[2]!.querySelector("button")!.click();
    });
    await flush();
  });
});
