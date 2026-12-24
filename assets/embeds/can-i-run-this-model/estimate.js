/**
 * The estimates of the calculator: the memory that a model needs, and the
 * fastest that one GPU can decode it. index.html reads the form and the specs
 * file, calls `estimate`, and shows the result.
 *
 * A model is `{ parameters, layers, hidden, context, batch, precision, cache, draft }`.
 * - `precision` is `{ bytesPerParameter, columns }`. `columns` are the
 *   precisions of the specs file that can give the compute figure, in order of
 *   preference.
 * - `layers` and `hidden` give the size of attention: each layer has keys and
 *   values that are `hidden` numbers wide for each token.
 * - `cache` is true with a KV cache.
 * - `draft` is `{ drafter, parameters, length, acceptance }`, or null without
 *   speculative decoding. `drafter` is a key of `DRAFTERS`, `length` is the
 *   count of tokens in one draft, and `acceptance` is a fraction from 0 to 1.
 *   Speculative decoding needs a KV cache.
 *
 * A GPU is `{ memoryGb, bandwidthGbPerS, compute }`. `compute` maps a
 * precision to `{ tflops }`.
 */

/**
 * The estimate for one model on one GPU. Times are in milliseconds.
 *
 * One cycle is `draftPasses` passes of the draft model (`draftStep` each) and
 * then one pass of the model (`target`). It yields `tokensPerCycle` tokens for
 * each sequence. Without speculative decoding, a cycle is one decode step:
 * `draftStep` is null, `draftPasses` is 0 and `tokensPerCycle` is 1.
 *
 * `ceiling` is the upper bound of tokens/s. `crossover` is the count of tokens
 * per step, at the context length of the model, where compute takes over from
 * memory as the limit. It is null with a KV cache.
 *
 * `compute`, the `computeMs` and `ms` of each pass, `cycleMs`, `ceiling` and
 * `crossover` are null when the GPU has no compute figure at the precision of
 * the model.
 */
export function estimate(model, gpu) {
  const { parameters, layers, hidden, context, batch, precision, cache, draft } = model;
  if (draft && !cache) {
    throw new Error('Speculative decoding needs a KV cache; got a model with a draft and no cache.');
  }
  const memory = memoryRequired(model);
  const compute = precision.columns.map((column) => gpu.compute.get(column)).find(Boolean) ?? null;
  const pass = (gbRead, flops) => {
    const memoryMs = (gbRead / gpu.bandwidthGbPerS) * 1e3;
    const computeMs = compute && (flops / (compute.tflops * 1e12)) * 1e3;
    return { memoryMs, computeMs, ms: compute && Math.max(memoryMs, computeMs) };
  };

  const decode = draft ? DECODINGS.speculative : cache ? DECODINGS.cache : DECODINGS.none;
  const cycle = decode(model, memory, pass);
  const cycleMs = compute && cycle.target.ms + (cycle.draftStep ? cycle.draftPasses * cycle.draftStep.ms : 0);
  return {
    ...memory,
    memoryLeftGb: gpu.memoryGb - memory.requiredGb,
    compute,
    ...cycle,
    cycleMs,
    ceiling: compute && (batch * cycle.tokensPerCycle) / (cycleMs / 1e3),
    crossover: compute && !cache
      ? (precision.bytesPerParameter * parameters * compute.tflops * 1e12)
        / (gpu.bandwidthGbPerS * 1e9 * 2 * (parameters + 2 * layers * hidden * context))
      : null,
  };
}

/**
 * The memory that the model needs, in GB, and its parts: the weights, the KV
 * cache and the weights of the draft model. A part that the model does not
 * use is 0. `keyValues` is the count of numbers in the keys and values of
 * every layer for every token of the context. A KV cache stores them.
 */
export function memoryRequired({ parameters, layers, hidden, context, batch, precision, cache, draft }) {
  const gbOf = (values) => (values * precision.bytesPerParameter) / 1e9;
  const keyValues = 2 * layers * hidden * context * batch;
  const weightsGb = gbOf(parameters);
  const cacheGb = cache ? gbOf(keyValues) : 0;
  const draftGb = draft ? gbOf(draft.parameters) : 0;
  return { weightsGb, keyValues, cacheGb, draftGb, requiredGb: weightsGb + cacheGb + draftGb };
}

/**
 * The cycle of each decoding method. `pass(gbRead, flops)` gives the times of
 * one pass that reads `gbRead` GB and does `flops` FLOPs. For each token that
 * a pass pushes through, it does 2 FLOPs for each parameter, and 2 FLOPs for
 * each key and value that the token attends to.
 */
const DECODINGS = {
  /** Each step pushes every token of the context through the weights, and each token attends to the whole context. */
  none({ parameters, context, batch }, memory, pass) {
    return {
      target: pass(memory.weightsGb, 2 * context * (batch * parameters + memory.keyValues)),
      draftStep: null,
      draftPasses: 0,
      tokensPerCycle: 1,
    };
  },

  /** Each step pushes one new token through the weights and reads the whole cache. */
  cache({ parameters, batch }, memory, pass) {
    return {
      target: pass(memory.weightsGb + memory.cacheGb, 2 * (batch * parameters + memory.keyValues)),
      draftStep: null,
      draftPasses: 0,
      tokensPerCycle: 1,
    };
  },

  /** The draft model makes `draft.length` tokens, then the model checks them in one pass over `draft.length + 1` tokens. */
  speculative({ parameters, batch, draft }, memory, pass) {
    if (!(draft.drafter in DRAFTERS)) {
      throw new Error(`Unknown drafter ${JSON.stringify(draft.drafter)}; supported: ${Object.keys(DRAFTERS).join(', ')}.`);
    }
    const drafter = DRAFTERS[draft.drafter];
    return {
      target: pass(memory.weightsGb + memory.cacheGb, 2 * (draft.length + 1) * (batch * parameters + memory.keyValues)),
      draftStep: pass(memory.draftGb, 2 * batch * draft.parameters),
      draftPasses: drafter.passes(draft),
      tokensPerCycle: drafter.tokensPerCycle(draft),
    };
  },
};

/**
 * The kinds of drafter. Each has one set of weights and reads them once for
 * each pass. `passes` is the count of passes that make one draft.
 * `tokensPerCycle` is the average count of tokens that one cycle yields.
 */
export const DRAFTERS = {
  /** One pass makes one draft token. */
  sequential: {
    passes: ({ length }) => length,
    tokensPerCycle: acceptedTokens,
  },
  /** One pass makes every draft token, each from its own head. */
  parallel: {
    passes: () => 1,
    tokensPerCycle: acceptedTokens,
  },
};

/**
 * The average count of tokens that one cycle yields when each draft token is
 * accepted with the same chance (Leviathan et al., 2023,
 * https://arxiv.org/abs/2211.17192).
 */
function acceptedTokens({ length, acceptance }) {
  return acceptance === 1 ? length + 1 : (1 - acceptance ** (length + 1)) / (1 - acceptance);
}
