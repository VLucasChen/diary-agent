import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { highlight } from "../../src/components/EntryPanel";

const text = "Physio changed the exercises to include single leg raises. Sore the next morning.";
const marked = (q?: string) => render(<p>{highlight(text, q)}</p>).container.querySelector("mark")?.textContent;

describe("highlight", () => {
  it("marks the quote in the entry", () => {
    expect(marked("Sore the next morning")).toBe("Sore the next morning");
  });

  it("ignores case and extra spaces, as the verifier does", () => {
    expect(marked("  physio   CHANGED the exercises ")).toBe("Physio changed the exercises");
  });

  it("marks nothing when there is no quote or it is not in the entry", () => {
    expect(marked(undefined)).toBeUndefined();
    expect(marked("never written")).toBeUndefined();
  });
});
