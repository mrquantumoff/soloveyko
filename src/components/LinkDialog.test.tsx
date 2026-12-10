import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { LinkDialog } from "./LinkDialog";

const wait = (ms: number) => act(() => new Promise((r) => setTimeout(r, ms)));

describe("LinkDialog", () => {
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
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    host.remove();
  });

  it("keeps focus in the search box and announces the results", async () => {
    await act(async () => {
      root.render(<LinkDialog initial={null} onFetched={async () => {}} onClose={() => {}} onError={vi.fn()} />);
    });
    const input = host.querySelector<HTMLInputElement>('input[aria-label="Song link or search"]')!;
    input.focus();
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "demo song");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => {
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });

    const status = host.querySelector('[role="status"]')!;
    expect(status.textContent).toBe("Searching YouTube…");
    expect(document.activeElement).toBe(input);

    await wait(350);
    expect(status.textContent).toBe("3 YouTube results");
    expect(document.activeElement).toBe(input);
    expect(host.querySelectorAll(".search-result")).toHaveLength(3);
  });

  it("exposes download progress as a progressbar and keeps the chosen result focused", async () => {
    await act(async () => {
      root.render(<LinkDialog initial={null} onFetched={() => new Promise(() => {})} onClose={() => {}} onError={vi.fn()} />);
    });
    const input = host.querySelector<HTMLInputElement>("input")!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(input, "demo song");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    await act(async () => {
      input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
    });
    await wait(350);

    const first = host.querySelector<HTMLButtonElement>(".search-result")!;
    first.focus();
    await act(async () => first.click());
    expect(first.getAttribute("aria-disabled")).toBe("true");
    expect(document.activeElement).toBe(first);
    expect(host.querySelector('[role="progressbar"][aria-label="Download progress"]')).not.toBeNull();
  });
});

describe("Modal focus", () => {
  it("returns focus to the control that opened the dialog", async () => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    const opener = document.createElement("button");
    const host = document.createElement("div");
    document.body.append(opener, host);
    opener.focus();
    const root = createRoot(host);
    await act(async () => {
      root.render(<LinkDialog initial={null} onFetched={async () => {}} onClose={() => {}} onError={vi.fn()} />);
    });
    host.querySelector<HTMLInputElement>("input")!.focus();
    await act(async () => root.unmount());
    expect(document.activeElement).toBe(opener);
    opener.remove();
    host.remove();
  });
});
