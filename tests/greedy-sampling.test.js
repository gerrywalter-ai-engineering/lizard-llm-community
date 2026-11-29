import test from "node:test";
import assert from "node:assert/strict";

import { generateWithRuntimeSession } from "../src/runtime/index.js";
import { GREEDY_ONLY_ENGINES, samplingForEngine } from "../src/runtime/sampling.js";
import { runTwoTokenLoadCheck } from "../src/lib/model-load-check.js";

test("samplingForEngine forces greedy for Caterpillar and Ostrich", () => {
  for (const engine of GREEDY_ONLY_ENGINES) {
    assert.deepEqual(
      samplingForEngine(engine, { temperature: 0.7, topP: 0.9, topK: 40, seed: 7 }),
      { temperature: 0, topP: 1, topK: 40, seed: 7 },
    );
    assert.deepEqual(samplingForEngine(engine, null), { temperature: 0, topP: 1 });
  }
});

test("samplingForEngine leaves other engines untouched", () => {
  const generation = { temperature: 0.7, topP: 0.9 };
  assert.equal(samplingForEngine("lizard-native", generation), generation);
  assert.deepEqual(samplingForEngine("llama-cpp", undefined), {});
});

// A runtime stub that records what reaches the engine, and rejects non-greedy
// sampling for Caterpillar exactly like native/caterpillar-runner does.
function recordingRuntime(engine) {
  const seen = { session: null, stream: null };
  return {
    seen,
    runtime: {
      async createSession({ config }) {
        seen.session = config;
        return {
          async *generateStream(args) {
            seen.stream = args;
            if (engine === "caterpillar" && args.temperature > 0) {
              throw new Error("Caterpillar currently accepts deterministic temperature=0 sampling");
            }
            yield { type: "delta", text: "ok" };
            yield { type: "complete", metadata: {} };
          },
          async close() {},
        };
      },
    },
  };
}

const appConfig = { runtimeDirectory: "E:\\tmp", generation: { temperature: 0.8, topP: 0.95, topK: 40 } };

test("generateWithRuntimeSession applies greedy sampling for Caterpillar on every path", async () => {
  const { runtime, seen } = recordingRuntime("caterpillar");
  const result = await generateWithRuntimeSession({
    requestedEngine: "caterpillar",
    env: {},
    recommendation: { selected: {} },
    modelArtifact: { modelId: "tiny", modelPath: "E:\\tiny.gguf" },
    prompt: "Reply with the single word: ok",
    maxTokens: 2,
    config: appConfig,
    runtime,
  });
  assert.equal(result.output, "ok");
  assert.equal(seen.stream.temperature, 0);
  assert.equal(seen.stream.topP, 1);
  assert.equal(seen.stream.topK, 40);
  assert.equal(seen.session.generation.temperature, 0);
  // The caller's config object is not mutated.
  assert.equal(appConfig.generation.temperature, 0.8);
});

test("generateWithRuntimeSession keeps the configured temperature for lizard-native", async () => {
  const { runtime, seen } = recordingRuntime("lizard-native");
  await generateWithRuntimeSession({
    requestedEngine: "lizard-native",
    env: {},
    recommendation: { selected: {} },
    modelArtifact: { modelId: "tiny", modelPath: "E:\\tiny.gguf" },
    prompt: "hi",
    maxTokens: 2,
    config: appConfig,
    runtime,
  });
  assert.equal(seen.stream.temperature, 0.8);
  assert.equal(seen.stream.topP, 0.95);
});

test("two-token load check passes for Caterpillar with a non-zero app temperature", async () => {
  // Mirrors verifyAndArmLocalEndpoint in src/ui/server.js: the check generates
  // through generateWithRuntimeSession with the app config as is.
  const { runtime } = recordingRuntime("caterpillar");
  const verification = await runTwoTokenLoadCheck({
    generate: ({ prompt, maxTokens, onDelta }) => generateWithRuntimeSession({
      requestedEngine: "caterpillar",
      env: {},
      recommendation: { selected: {} },
      modelArtifact: { modelId: "tiny", modelPath: "E:\\tiny.gguf" },
      prompt,
      maxTokens,
      config: appConfig,
      onDelta,
      runtime,
    }),
  });
  assert.equal(verification.ok, true, verification.message ?? "");
});
