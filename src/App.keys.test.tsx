import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, test } from "vitest";
import { App } from "./App";
import { APPLE_FIXTURE } from "./lyrics/fixture";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let unmount: () => void;

beforeEach(async () => {
  host = document.body.appendChild(document.createElement("div"));
  const root = createRoot(host);
  await act(async () => root.render(<App />));
  unmount = () => act(() => root.unmount());
});

afterEach(() => {
  unmount();
  host.remove();
});

const press = (target: Element, key: string) =>
  act(() => {
    target.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, cancelable: true }));
    target.dispatchEvent(new KeyboardEvent("keyup", { key, bubbles: true, cancelable: true }));
  });

const button = (name: string) => [...host.querySelectorAll("button")].find((b) => b.textContent?.trim() === name)!;

const spaceOn = (target: Element) => {
  const keydown = new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true });
  act(() => void target.dispatchEvent(keydown));
  return keydown;
};

test("Space is the play shortcut when nothing interactive has focus", () => {
  expect(spaceOn(document.body).defaultPrevented).toBe(true);
});

const tabTo = (target: Element) => act(() => void target.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true })));
const click = (target: Element) =>
  act(async () => {
    target.dispatchEvent(new PointerEvent("pointerdown", { bubbles: true }));
    (target as HTMLElement).click();
  });

test("Space on a button reached with Tab is left to the button", () => {
  tabTo(button("New"));
  expect(spaceOn(button("New")).defaultPrevented).toBe(false);
});

test("Space after clicking a button still plays", async () => {
  tabTo(button("New"));
  await click(button("Models"));
  expect(spaceOn(button("Models")).defaultPrevented).toBe(true);
});

const loadFixture = async () => {
  await click(button("Import lyrics"));
  const textarea = host.querySelector<HTMLTextAreaElement>("dialog textarea")!;
  const setValue = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!;
  await act(async () => {
    setValue.call(textarea, APPLE_FIXTURE);
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await click(button("Import"));
  await click(button("Flib"));
};

const undo = () => host.querySelector<HTMLButtonElement>('button[aria-label="Undo"]')!;

test("arrow keys on a splitter resize it", () => {
  const splitter = host.querySelector('[role="separator"][aria-orientation="vertical"]')!;
  const before = Number(splitter.getAttribute("aria-valuenow"));
  press(splitter, "ArrowRight");
  expect(Number(splitter.getAttribute("aria-valuenow"))).toBeGreaterThan(before);
});

test("arrow keys on a splitter leave the selected word's timing alone", async () => {
  await loadFixture();
  press(host.querySelector('[role="separator"]')!, "ArrowRight");
  expect(undo().disabled).toBe(true);
  press(document.body, "ArrowRight");
  expect(undo().disabled).toBe(false);
});

test("a gap below zero is reverted and reported", async () => {
  const gap = host.querySelector<HTMLInputElement>('input[aria-label="Largest gap to fill in milliseconds"]')!;
  gap.value = "-5";
  await act(async () => void gap.dispatchEvent(new FocusEvent("focusout", { bubbles: true })));
  expect(gap.value).toBe("300");
  expect(host.querySelector('[role="alert"]')?.textContent).toContain("The gap must be a number of milliseconds");
});

test("karaoke rows are focusable and answer Enter", async () => {
  await loadFixture();
  const row = [...host.querySelectorAll<HTMLElement>('.karaoke [role="button"]')].find((r) => r.textContent?.includes("Zorp"))!;
  expect(row.tabIndex).toBe(0);
  const enter = new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true });
  act(() => void row.dispatchEvent(enter));
  expect(enter.defaultPrevented).toBe(true);
});
