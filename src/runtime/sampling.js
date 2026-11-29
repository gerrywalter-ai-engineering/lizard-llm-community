// Sampling rules that depend on the engine, in one place.
//
// Caterpillar only supports deterministic (temperature 0, greedy) sampling - its
// speculative decode path is exact only for argmax - and the runner rejects
// anything else at generate time ("Caterpillar currently accepts deterministic
// temperature=0 sampling", native/caterpillar-runner/src/server.cpp). Ostrich is
// a fork of that same engine and rejects the same way.
//
// Every generation path has to apply this, not only chat: the onboarding app's
// two-token load check went through generateWithRuntimeSession without it, the
// check failed on every Caterpillar load, and the local API port never opened.

export const GREEDY_ONLY_ENGINES = Object.freeze(["caterpillar", "ostrich"]);

export function isGreedyOnlyEngine(engine) {
  return GREEDY_ONLY_ENGINES.includes(engine);
}

/**
 * Returns the generation settings an engine will actually accept.
 * For greedy-only engines temperature is forced to 0 and topP to 1; every other
 * field (topK, seed, ...) is kept. For other engines the input is returned as is.
 *
 * @param {string|null|undefined} engine
 * @param {{temperature?: number|null, topP?: number|null}|null|undefined} generation
 */
export function samplingForEngine(engine, generation) {
  if (!isGreedyOnlyEngine(engine)) return generation ?? {};
  return { ...(generation ?? {}), temperature: 0, topP: 1 };
}
