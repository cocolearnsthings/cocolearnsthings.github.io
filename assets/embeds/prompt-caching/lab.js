/**
 * Prompt caching lab: runs two experiments against Claude on Amazon Bedrock
 * and draws each response's `usage` block as bars.
 *
 * The Bedrock API key is read from its input field at the moment of each
 * request and goes only into the Authorization header. Do NOT copy it into a
 * variable that outlives a request, into storage, into a URL or into a log.
 * Model output and API errors are untrusted text: put them in the page with
 * `textContent` only, never as HTML.
 */
import { SYSTEM_PROMPT } from './system-prompt.js';

/**
 * Experiment 1: sends two batches of separate conversations that share one
 * system prompt, with a pause between the batches for the cache entry to expire.
 */
async function runSharedPrefixExperiment(experiment, ui) {
  const settings = readSettings();
  const batchSize = readInteger(ui.batchSize, 'Conversations per batch');
  const waitSeconds = readInteger(ui.wait, 'Wait between batches');
  const runId = newRunId();

  for (const batch of [0, 1]) {
    if (batch === 1) {
      const lastStart = Math.max(...experiment.records.map((record) => record.startedAt));
      await countdown(experiment, lastStart + waitSeconds * 1000);
    }
    const records = Array.from({ length: batchSize }, (_, i) => {
      const number = batch * batchSize + i;
      const question = { type: 'text', text: SHARED_QUESTIONS[number] };
      if (ui.userBreakpoint.checked) question.cache_control = { type: 'ephemeral' };
      return addRecord(experiment, {
        label: `Thread ${number + 1}`,
        group: `Batch ${batch + 1}`,
        body: buildBody({
          systemHeader: `Run ID: ${runId}`,
          systemPrompt: settings.systemPrompt,
          messages: [{ role: 'user', content: [question] }],
          effort: 'low',
          maxTokens: 1024,
          dropMismatchedThinking: false,
        }),
      });
    });
    // A cache entry can be read only after the response that writes it has
    // started. Requests that start together all write and none of them read.
    if (ui.warmFirst.checked) {
      await send(experiment, settings, records[0]);
      await Promise.all(records.slice(1).map((record) => send(experiment, settings, record)));
    } else {
      await Promise.all(records.map((record) => send(experiment, settings, record)));
    }
    const failed = records.filter((record) => record.error);
    if (failed.length > 0) {
      throw new Error(`The experiment stopped because ${failed.length} of ${records.length} requests in batch ${batch + 1} failed. A failed request writes no cache entry, so the results of the batch do not show the cache correctly.`);
    }
  }
}

/**
 * Experiment 2: runs one scripted conversation twice at the same time. The
 * left run sends the history back unchanged. The right run puts the current
 * time on the newest user message only, so that message has different text
 * when the next request sends it again as history.
 */
async function runGrowingThreadExperiment(experiment) {
  const settings = readSettings();
  await Promise.all([
    runThread({ label: 'History sent back unchanged', stampNewestMessage: false }),
    runThread({ label: 'Time on the newest message only', stampNewestMessage: true }),
  ]);

  async function runThread({ label, stampNewestMessage }) {
    const runId = newRunId();
    const history = [];
    for (const [turn, question] of THREAD_QUESTIONS.entries()) {
      const text = stampNewestMessage ? `[${new Date().toISOString()}] ${question}` : question;
      const messages = [...history, { role: 'user', content: [{ type: 'text', text, cache_control: { type: 'ephemeral' } }] }];
      const record = addRecord(experiment, {
        label: `Request ${turn + 1}`,
        group: label,
        body: buildBody({
          systemHeader: `Run ID: ${runId}`,
          systemPrompt: settings.systemPrompt,
          messages,
          effort: 'medium',
          maxTokens: 4096,
          // A reasoning block is tied to the history that produced it. Without
          // this setting, the API can reject a request that sends a reasoning
          // block back after an earlier message has changed.
          dropMismatchedThinking: stampNewestMessage,
        }),
      });
      await send(experiment, settings, record);
      if (record.error) return;
      if (record.response.stop_reason !== 'end_turn') {
        record.error = `This run stopped because stop_reason is "${record.response.stop_reason}", not "end_turn".`;
        render(experiment);
        return;
      }
      history.push(
        { role: 'user', content: [{ type: 'text', text: question }] },
        { role: 'assistant', content: record.response.content },
      );
    }
  }
}

/**
 * Sends one request to Bedrock, stores the response or the error on the
 * record, and redraws the experiment. An HTTP error does not throw.
 */
async function send(experiment, settings, record) {
  const url = `https://bedrock-runtime.${settings.region}.amazonaws.com/model/${encodeURIComponent(settings.modelId)}/invoke`;
  record.url = url;
  record.cacheCandidates = record.parts
    .map((part, i) => (experiment.writtenPrefixes.has(part.key) ? i : -1))
    .filter((i) => i >= 0)
    .reverse();
  record.startedAt = Date.now();
  record.state = 'sent';
  render(experiment);
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { Authorization: `Bearer ${settings.readKey()}`, 'Content-Type': 'application/json' },
      body: JSON.stringify(record.body),
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
      signal: experiment.controller.signal,
    });
    record.status = response.status;
    record.response = await response.json();
    if (!response.ok) {
      record.error = `Bedrock returned HTTP ${response.status}: ${record.response.message ?? JSON.stringify(record.response)}`;
    } else if (!record.response.usage) {
      record.error = 'The response has no "usage" block, so there is nothing to draw.';
    } else {
      attributeCacheUse(experiment, record);
    }
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    record.error = `The request did not get a response from ${new URL(url).host}: ${error.message}`;
  }
  record.durationMs = Date.now() - record.startedAt;
  record.state = 'done';
  render(experiment);
}

/**
 * The request body for Bedrock InvokeModel, with a cache breakpoint at the
 * end of the system prompt. The caller sets any breakpoint in `messages`.
 */
function buildBody({ systemHeader, systemPrompt, messages, effort, maxTokens, dropMismatchedThinking }) {
  const thinking = { type: 'adaptive', display: 'summarized' };
  if (dropMismatchedThinking) thinking.block_binding = { prefix_mismatch_behavior: 'drop_block' };
  return {
    anthropic_version: 'bedrock-2023-05-31',
    ...(dropMismatchedThinking ? { anthropic_beta: ['thinking-binding-controls-2026-08-01'] } : {}),
    max_tokens: maxTokens,
    thinking,
    output_config: { effort },
    system: [
      { type: 'text', text: systemHeader },
      { type: 'text', text: systemPrompt, cache_control: { type: 'ephemeral' } },
    ],
    messages,
  };
}

/**
 * Works out which parts of the prompt the cache read and the cache write of a
 * response cover, and records the token totals that the response proves.
 *
 * The API reports totals only. A read of N tokens means that the first N
 * tokens matched a prefix that an earlier request cached, and a prefix can be
 * cached only where a request set a breakpoint. So the read must end at one of
 * the prefixes that earlier requests of this experiment wrote.
 */
function attributeCacheUse(experiment, record) {
  const read = record.response.usage.cache_read_input_tokens ?? 0;
  const written = record.response.usage.cache_creation_input_tokens ?? 0;
  const known = experiment.knownPrefixTokens;
  const keyOf = (i) => record.parts[i].key;

  if (read === 0) {
    record.readEnd = -1;
  } else {
    const sameSize = record.cacheCandidates.find((i) => known.get(keyOf(i)) === read);
    const unmeasured = record.cacheCandidates.find((i) => !known.has(keyOf(i)));
    record.readEnd = sameSize ?? unmeasured ?? null;
  }
  if (read > 0 && record.readEnd !== null) known.set(keyOf(record.readEnd), read);
  if (written > 0) known.set(keyOf(record.lastBreakpoint), read + written);

  const cachedThrough = written > 0 ? record.lastBreakpoint : record.readEnd;
  for (const i of record.breakpoints) {
    if (cachedThrough !== null && i <= cachedThrough) experiment.writtenPrefixes.add(keyOf(i));
  }
}

/**
 * Splits a request body into the parts that the lower bar shows: the system
 * prompt, then one part per message. Each part carries the text of the whole
 * prompt up to its end, without breakpoint markers, as the identity of that prefix.
 */
function describeParts(body) {
  const withoutMarkers = (value) => JSON.stringify(value, (key, v) => (key === 'cache_control' ? undefined : v));
  const hasMarker = (blocks) => blocks.some((block) => block.cache_control);
  const length = (blocks) => blocks.reduce((sum, block) => sum + (block.text ?? block.thinking ?? '').length, 0);

  const parts = [{ label: 'system', chars: length(body.system), breakpoint: hasMarker(body.system), key: withoutMarkers([body.system]) }];
  body.messages.forEach((message, i) => {
    parts.push({
      label: `${message.role} ${Math.floor(i / 2) + 1}`,
      chars: length(message.content),
      breakpoint: hasMarker(message.content),
      key: withoutMarkers([body.system, body.messages.slice(0, i + 1)]),
    });
  });
  return parts;
}

function addRecord(experiment, { label, group, body }) {
  const parts = describeParts(body);
  const breakpoints = parts.map((part, i) => (part.breakpoint ? i : -1)).filter((i) => i >= 0);
  const record = { label, group, body, parts, breakpoints, lastBreakpoint: breakpoints.at(-1), state: 'queued', open: false };
  experiment.records.push(record);
  render(experiment);
  return record;
}

/* ---------- Drawing ---------- */

function render(experiment) {
  const groups = new Map();
  for (const record of experiment.records) {
    if (!groups.has(record.group)) groups.set(record.group, []);
    groups.get(record.group).push(record);
  }
  const scale = Math.max(1, ...experiment.records.map((record) => usageSegments(record).reduce((sum, s) => sum + barLength(s.tokens), 0)));
  const columnHeads = () => el('div', { className: 'row-head column-heads' },
    el('span', {}),
    ...['Read', 'Written', 'Not cached', 'Output', 'Time'].map((name) => el('span', { className: 'num', textContent: name })),
  );
  const children = [...groups].map(([name, records]) =>
    el('div', { className: 'group' }, el('h3', { textContent: name }), columnHeads(), ...records.map((record) => renderRecord(record, experiment, scale))),
  );
  if (experiment.waitEl) children.splice(1, 0, experiment.waitEl);
  experiment.resultsEl.replaceChildren(...children);
}

function renderRecord(record, experiment, scale) {
  const head = el('div', { className: 'row-head' }, el('span', { className: 'row-label', textContent: record.label }));
  const summary = el('summary', {}, head);
  const row = el('details', { className: 'row', open: record.open }, summary);
  row.addEventListener('toggle', () => { record.open = row.open; });

  if (record.state !== 'done') {
    head.append(el('span', { className: 'row-state', textContent: record.state === 'sent' ? 'Waiting for the response' : 'Queued' }));
  } else if (record.response?.usage) {
    const usage = record.response.usage;
    head.append(...[
      format(usage.cache_read_input_tokens ?? 0),
      format(usage.cache_creation_input_tokens ?? 0),
      format(usage.input_tokens ?? 0),
      format(usage.output_tokens ?? 0),
      `${(record.durationMs / 1000).toFixed(1)} s`,
    ].map((value) => el('span', { className: 'num', textContent: value })));
    summary.append(renderUsageBar(record, scale), renderPartsBar(record, experiment, scale));
  }
  if (record.error) summary.append(el('p', { className: 'error', textContent: record.error }));

  row.append(el('div', { className: 'row-body' },
    el('h4', { textContent: 'Request' }),
    el('pre', { textContent: `POST ${record.url ?? '(not sent yet)'}\nAuthorization: Bearer ••••••••\nContent-Type: application/json\n\n${JSON.stringify(record.body, null, 2)}` }),
    el('h4', { textContent: 'Response' }),
    el('pre', { textContent: record.response ? `HTTP ${record.status}\n\n${JSON.stringify(record.response, null, 2)}` : '(no response yet)' }),
  ));
  return row;
}

/**
 * The drawn length of a token count. The square root keeps a count of a few
 * tokens visible next to a count of a few thousand.
 */
const barLength = (tokens) => Math.sqrt(tokens);

/** One segment per token count in the response's `usage` block. */
function usageSegments(record) {
  const usage = record.response?.usage;
  if (!usage) return [];
  return [
    { kind: 'read', field: 'cache_read_input_tokens' },
    { kind: 'write', field: 'cache_creation_input_tokens' },
    { kind: 'uncached', field: 'input_tokens' },
    { kind: 'output', field: 'output_tokens' },
  ].map((segment) => ({ ...segment, tokens: usage[segment.field] ?? 0 }));
}

function renderUsageBar(record, scale) {
  return el('div', { className: 'bar' }, ...usageSegments(record).filter((s) => s.tokens > 0).map((segment) => {
    const node = el('div', {
      className: `segment ${segment.kind}`,
      title: `usage.${segment.field}: ${format(segment.tokens)}`,
      textContent: format(segment.tokens),
    });
    node.style.width = `${(barLength(segment.tokens) / scale) * 100}%`;
    return node;
  }));
}

function renderPartsBar(record, experiment, scale) {
  const usage = record.response.usage;
  const read = usage.cache_read_input_tokens ?? 0;
  const written = usage.cache_creation_input_tokens ?? 0;
  if (record.readEnd === null) {
    return el('p', { className: 'note', textContent: `The page cannot tell where this cache read of ${format(read)} tokens ends, because no earlier request of this run wrote a matching prefix.` });
  }
  if (read + written === 0) {
    const reason = record.cacheCandidates.length > 0
      ? 'The cache entry had expired, or a different server handled the request.'
      : 'The prompt up to the breakpoint may be shorter than the minimum that this model caches.';
    return el('p', { className: 'note', textContent: `Nothing was read from the cache or written to it. ${reason}` });
  }

  const writeEnd = written > 0 ? record.lastBreakpoint : record.readEnd;
  const groups = [
    { kind: 'read', tokens: read, from: 0, to: record.readEnd },
    { kind: 'write', tokens: written, from: record.readEnd + 1, to: writeEnd },
    { kind: 'uncached', tokens: usage.input_tokens ?? 0, from: writeEnd + 1, to: record.parts.length - 1 },
  ];
  return el('div', { className: 'bar parts' }, ...groups.filter((group) => group.tokens > 0).map((group) => {
    const node = el('div', { className: `part-group ${group.kind}` }, ...partsOf(group).map((part) => {
      const partNode = el('div', {
        className: `part${part.breakpoint ? ' breakpoint' : ''}`,
        title: `${part.label}: ${part.exact ? '' : '≈ '}${format(part.tokens)} tokens ${part.exact
          ? '(from the difference between two usage totals)'
          : '(estimate: an exact total for several parts, split by character count)'}${part.breakpoint ? '. Cache breakpoint at the end.' : ''}`,
        textContent: `${part.label} ${part.exact ? '' : '≈'}${format(part.tokens)}`,
      });
      partNode.style.flexGrow = barLength(Math.max(part.tokens, 1));
      return partNode;
    }));
    node.style.width = `${(barLength(group.tokens) / scale) * 100}%`;
    return node;
  }));

  function partsOf(group) {
    const parts = record.parts.slice(group.from, group.to + 1);
    if (parts.length === 0) return [{ label: 'after the last breakpoint', tokens: group.tokens, exact: true, breakpoint: false }];
    // The group's own total is exact. Inside the group, every prefix whose
    // token total a response has proved gives one more exact boundary. Parts
    // between two exact boundaries share that exact total by character count.
    const groupStart = { read: 0, write: read, uncached: read + written }[group.kind];
    const groupEnd = groupStart + group.tokens;
    const sized = [];
    let chunk = [];
    let chunkStart = groupStart;
    parts.forEach((part, offset) => {
      chunk.push(part);
      const isLast = offset === parts.length - 1;
      const proved = experiment.knownPrefixTokens.get(part.key);
      const chunkEnd = isLast ? groupEnd : proved;
      if (chunkEnd === undefined || chunkEnd < chunkStart || chunkEnd > groupEnd) return;
      const chars = chunk.reduce((sum, p) => sum + p.chars, 0) || 1;
      for (const p of chunk) {
        sized.push({
          label: p.label,
          breakpoint: p.breakpoint,
          exact: chunk.length === 1,
          tokens: chunk.length === 1 ? chunkEnd - chunkStart : Math.round(((chunkEnd - chunkStart) * p.chars) / chars),
        });
      }
      chunk = [];
      chunkStart = chunkEnd;
    });
    return sized;
  }
}

/* ---------- Page wiring ---------- */

function main() {
  const $ = (id) => document.getElementById(id);
  $('region').append(...REGIONS.map((region) => el('option', { value: region, textContent: region })));
  $('model-id').value = DEFAULT_MODEL_ID;
  $('system-prompt').value = SYSTEM_PROMPT;

  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const selectTab = (selected) => {
    for (const tab of tabs) {
      const isSelected = tab === selected;
      tab.setAttribute('aria-selected', String(isSelected));
      tab.tabIndex = isSelected ? 0 : -1;
      $(tab.getAttribute('aria-controls')).hidden = !isSelected;
    }
  };
  for (const [i, tab] of tabs.entries()) {
    tab.addEventListener('click', () => selectTab(tab));
    tab.addEventListener('keydown', (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      const next = tabs[(i + step + tabs.length) % tabs.length];
      selectTab(next);
      next.focus();
    });
  }

  wireExperiment('shared', runSharedPrefixExperiment, {
    batchSize: $('shared-batch-size'),
    wait: $('shared-wait'),
    warmFirst: $('shared-warm-first'),
    userBreakpoint: $('shared-user-breakpoint'),
  });
  wireExperiment('thread', runGrowingThreadExperiment, {});

  function wireExperiment(name, run, ui) {
    const runButton = $(`${name}-run`);
    const stopButton = $(`${name}-stop`);
    const exportButton = $(`${name}-export`);
    const statusEl = $(`${name}-status`);
    let experiment;

    runButton.addEventListener('click', async () => {
      experiment = {
        name,
        records: [],
        knownPrefixTokens: new Map(),
        writtenPrefixes: new Set(),
        controller: new AbortController(),
        resultsEl: $(`${name}-results`),
        statusEl,
      };
      runButton.disabled = true;
      stopButton.disabled = false;
      exportButton.disabled = true;
      statusEl.textContent = 'Running…';
      render(experiment);
      try {
        await run(experiment, ui);
        statusEl.textContent = 'Done.';
      } catch (error) {
        statusEl.textContent = error.name === 'AbortError' ? 'Stopped.' : error.message;
      }
      runButton.disabled = false;
      stopButton.disabled = true;
      exportButton.disabled = experiment.records.length === 0;
    });
    stopButton.addEventListener('click', () => experiment.controller.abort());
    exportButton.addEventListener('click', () => download(`prompt-caching-${name}.json`, {
      experiment: name,
      exportedAt: new Date().toISOString(),
      records: experiment.records.map(({ label, group, url, startedAt, durationMs, body, status, response, error }) => (
        { label, group, url, startedAt: startedAt && new Date(startedAt).toISOString(), durationMs, request: body, status, response, error }
      )),
    }));
  }
}

function readSettings() {
  const keyInput = document.getElementById('api-key');
  const region = document.getElementById('region').value;
  const modelId = document.getElementById('model-id').value.trim();
  const systemPrompt = document.getElementById('system-prompt').value;
  if (keyInput.value.trim() === '') throw new Error('Enter a Bedrock API key in Setup first.');
  if (!REGIONS.includes(region)) throw new Error(`Unknown Region "${region}". Supported: ${REGIONS.join(', ')}.`);
  if (!/^[A-Za-z0-9._:-]+$/.test(modelId)) throw new Error(`"${modelId}" is not a model ID. Example: ${DEFAULT_MODEL_ID}.`);
  if (systemPrompt.trim() === '') throw new Error('The shared system prompt is empty. Reload the page to get the default prompt back.');
  return { region, modelId, systemPrompt, readKey: () => keyInput.value.trim() };
}

function readInteger(input, name) {
  const value = Number(input.value);
  const min = Number(input.min);
  const max = Number(input.max);
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new Error(`"${name}" is ${input.value || 'empty'}. Enter a whole number from ${min} to ${max}.`);
  }
  return value;
}

/** Shows the time that is left until `until` (epoch ms) in the experiment's status line, and resolves when it is reached. */
function countdown(experiment, until) {
  const clock = (ms) => {
    const seconds = Math.max(0, Math.ceil(ms / 1000));
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  };
  const startedAt = Date.now();
  const clockEl = el('span', { className: 'wait-clock' });
  const noteEl = el('span', { className: 'wait-note', textContent: 'until the cache entry of batch 1 has expired' });
  const progressEl = el('progress', { max: until - startedAt, value: 0 });
  experiment.waitEl = el('div', { className: 'wait' }, clockEl, noteEl, progressEl);
  render(experiment);

  return new Promise((resolve, reject) => {
    const tick = () => {
      const left = until - Date.now();
      if (left <= 0) {
        clearInterval(timer);
        clockEl.textContent = clock(until - startedAt);
        noteEl.textContent = 'waited. The cache entry of batch 1 has expired.';
        progressEl.value = progressEl.max;
        experiment.statusEl.textContent = 'Running…';
        resolve();
        return;
      }
      clockEl.textContent = clock(left);
      progressEl.value = Date.now() - startedAt;
      experiment.statusEl.textContent = `Waiting for the cache entry to expire: ${clock(left)}`;
    };
    const timer = setInterval(tick, 1000);
    experiment.controller.signal.addEventListener('abort', () => {
      clearInterval(timer);
      noteEl.textContent = 'left when the run was stopped.';
      reject(new DOMException('The run was stopped.', 'AbortError'));
    });
    tick();
  });
}

function download(filename, data) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }));
  el('a', { href: url, download: filename }).click();
  URL.revokeObjectURL(url);
}

function el(tag, properties, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

const format = (tokens) => tokens.toLocaleString('en-AU');

const newRunId = () => crypto.randomUUID();

// Each Region here must also be in the connect-src list of the
// Content-Security-Policy in index.html, or the browser blocks the request.
const REGIONS = ['us-east-1', 'us-east-2', 'us-west-2'];

const DEFAULT_MODEL_ID = 'us.anthropic.claude-sonnet-5-5';

const SHARED_QUESTIONS = [
  'What time do you close on Saturdays?',
  'How much is standard shipping to Sydney?',
  'Can I return a book I bought in a final sale?',
  'How many points do I need for a voucher?',
  'Do you ship to New Zealand?',
  'How much is a ticket to an author talk?',
  'When do you buy second-hand books?',
  'How long is a gift card valid?',
  'How long does a special order take?',
  'Can I cancel my order after it is packed?',
];

const THREAD_QUESTIONS = [
  'I live in Melbourne and want three paperbacks at $24.99 each. What is my total with standard shipping?',
  'I am a Harbour Readers member. What would the same order cost on the first Tuesday of the month?',
  'What if I add a fourth copy at the same price on that Tuesday? Does anything change for shipping?',
  'How many loyalty points does the four-book Tuesday order earn?',
  'I also have a $10.00 voucher. Apply it to the four-book Tuesday order and give me the new total.',
  'If I return one of the four books later, what happens to my refund, my shipping and my points?',
];

main();
