import type { AgentMessage } from "@mariozechner/pi-agent-core";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { getHistoryLimitFromSessionKey, limitHistoryTurns } from "./history.js";

describe("getHistoryLimitFromSessionKey", () => {
  it("matches channel history limits across canonical provider aliases", () => {
    expect(
      getHistoryLimitFromSessionKey("agent:main:z-ai:channel:general", {
        channels: {
          "z.ai": {
            historyLimit: 17,
          },
        },
      }),
    ).toBe(17);
  });

  describe("OPENCLAW_HISTORY_LIMIT_OVERRIDE env var", () => {
    const ENV_KEY = "OPENCLAW_HISTORY_LIMIT_OVERRIDE";
    let original: string | undefined;

    beforeEach(() => {
      original = process.env[ENV_KEY];
    });

    afterEach(() => {
      if (original === undefined) {
        delete process.env[ENV_KEY];
      } else {
        process.env[ENV_KEY] = original;
      }
    });

    it("returns the override value when set, regardless of session key or config", () => {
      process.env[ENV_KEY] = "0";
      expect(getHistoryLimitFromSessionKey(undefined, undefined)).toBe(0);
      expect(
        getHistoryLimitFromSessionKey("agent:main:slack:dm:U123", {
          channels: { slack: { dmHistoryLimit: 50 } },
        }),
      ).toBe(0);
    });

    it("supports a 'keep last 1' tool-chain-safe value", () => {
      process.env[ENV_KEY] = "1";
      expect(
        getHistoryLimitFromSessionKey("agent:main:slack:dm:U123", {
          channels: { slack: { dmHistoryLimit: 50 } },
        }),
      ).toBe(1);
    });

    it("falls through to per-channel config when the env var is empty or non-numeric", () => {
      process.env[ENV_KEY] = "";
      expect(
        getHistoryLimitFromSessionKey("agent:main:z-ai:channel:general", {
          channels: { "z.ai": { historyLimit: 17 } },
        }),
      ).toBe(17);

      process.env[ENV_KEY] = "garbage";
      expect(
        getHistoryLimitFromSessionKey("agent:main:z-ai:channel:general", {
          channels: { "z.ai": { historyLimit: 17 } },
        }),
      ).toBe(17);
    });

    it("rejects negative override values", () => {
      process.env[ENV_KEY] = "-5";
      expect(
        getHistoryLimitFromSessionKey("agent:main:z-ai:channel:general", {
          channels: { "z.ai": { historyLimit: 17 } },
        }),
      ).toBe(17);
    });
  });
});

describe("limitHistoryTurns", () => {
  const u = (text: string): AgentMessage => ({ role: "user", content: text });
  const a = (text: string): AgentMessage => ({ role: "assistant", content: text });

  it("returns all messages when limit is undefined", () => {
    const msgs = [u("a"), a("b"), u("c"), a("d")];
    expect(limitHistoryTurns(msgs, undefined)).toEqual(msgs);
  });

  it("returns all messages when limit is negative", () => {
    const msgs = [u("a"), a("b"), u("c"), a("d")];
    expect(limitHistoryTurns(msgs, -1)).toEqual(msgs);
  });

  it("returns an empty array when limit is 0 (full disable)", () => {
    const msgs = [u("a"), a("b"), u("c"), a("d")];
    expect(limitHistoryTurns(msgs, 0)).toEqual([]);
  });

  it("returns an empty array when limit is 0 even with no messages", () => {
    expect(limitHistoryTurns([], 0)).toEqual([]);
  });

  it("keeps the last user turn (and its assistant reply) when limit is 1", () => {
    const msgs = [u("first"), a("r1"), u("second"), a("r2"), u("third"), a("r3")];
    expect(limitHistoryTurns(msgs, 1)).toEqual([u("third"), a("r3")]);
  });

  it("keeps multiple user turns and their replies when limit > 1", () => {
    const msgs = [u("first"), a("r1"), u("second"), a("r2"), u("third"), a("r3")];
    expect(limitHistoryTurns(msgs, 2)).toEqual([u("second"), a("r2"), u("third"), a("r3")]);
  });
});
