import { describe, expect, it } from "vitest";
import { concat, encodeWav } from "../../src/wav";

const text = (b: ArrayBuffer, at: number, n: number) => String.fromCharCode(...new Uint8Array(b, at, n));

describe("encodeWav", () => {
  it("writes a 44-byte header for mono 16-bit PCM at the given rate", async () => {
    const blob = encodeWav(new Float32Array([0, 0.5, -0.5, 1, -1, 2]), 16000);
    const b = await blob.arrayBuffer();
    const v = new DataView(b);
    expect(blob.type).toBe("audio/wav");
    expect(b.byteLength).toBe(44 + 6 * 2);
    expect(text(b, 0, 4)).toBe("RIFF");
    expect(text(b, 8, 4)).toBe("WAVE");
    expect(text(b, 12, 4)).toBe("fmt ");
    expect(v.getUint16(20, true)).toBe(1); // PCM
    expect(v.getUint16(22, true)).toBe(1); // mono
    expect(v.getUint32(24, true)).toBe(16000);
    expect(v.getUint32(28, true)).toBe(32000); // byte rate
    expect(v.getUint16(34, true)).toBe(16);
    expect(text(b, 36, 4)).toBe("data");
    expect(v.getUint32(40, true)).toBe(12);
    // Samples: 0, half, -half, full, -full, and a value over 1 clipped to full.
    expect([0, 1, 2, 3, 4, 5].map((i) => v.getInt16(44 + i * 2, true))).toEqual([0, 16383, -16384, 32767, -32768, 32767]);
  });

  it("concat joins chunks in order", () => {
    expect(Array.from(concat([new Float32Array([1, 2]), new Float32Array([]), new Float32Array([3])]))).toEqual([1, 2, 3]);
  });
});
