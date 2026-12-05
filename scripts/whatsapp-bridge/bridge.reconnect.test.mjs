/**
 * Unit tests for the reconnect scheduling and version resolution guards.
 *
 * Regression tests for the reconnect-wedge trap: startSocket() awaits
 * network I/O (fetchLatestBaileysVersion has no AbortSignal) before it
 * creates a socket, and the close handler used to re-enter it via a bare
 * `setTimeout(startSocket, ...)`. A rejection was unhandled and a stalled
 * fetch left the bridge permanently disconnected while its HTTP server
 * kept answering 503 — observed in the field as a bridge that logged
 * "Reconnecting in 3s..." once and then went silent for 27+ hours.
 *
 * These tests avoid importing bridge.js because that file starts an HTTP
 * server and Baileys socket at module load. Keep the helper module pure.
 */

import { strict as assert } from 'node:assert';

import {
  createLatestVersionFetcher,
  createReconnectScheduler,
  createVersionResolver,
} from './bridge_helpers.js';

const tick = () => new Promise(resolve => setImmediate(resolve));

// -- createReconnectScheduler ---------------------------------------------

// A rejecting start function is caught and rescheduled at the retry delay;
// a subsequent success stops the retry chain.
{
  const timers = [];
  const logs = [];
  let attempts = 0;
  const startFn = async () => {
    attempts += 1;
    if (attempts === 1) throw new Error('boom');
  };

  const schedule = createReconnectScheduler(startFn, {
    retryDelayMs: 5000,
    log: line => logs.push(line),
    setTimeoutFn: (fn, ms) => timers.push({ fn, ms }),
  });

  schedule(3000);
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 3000);

  timers[0].fn();
  await tick();
  await tick();

  assert.equal(attempts, 1);
  assert.equal(logs.length, 1);
  assert.match(logs[0], /boom/);
  assert.equal(timers.length, 2, 'rejection must schedule a retry');
  assert.equal(timers[1].ms, 5000);

  timers[1].fn();
  await tick();
  await tick();

  assert.equal(attempts, 2);
  assert.equal(timers.length, 2, 'success must not schedule another attempt');
  assert.equal(logs.length, 1);
}

// A synchronous throw from the start function is contained the same way as
// an async rejection.
{
  const timers = [];
  const logs = [];
  const schedule = createReconnectScheduler(
    () => { throw new Error('sync boom'); },
    {
      retryDelayMs: 1000,
      log: line => logs.push(line),
      setTimeoutFn: (fn, ms) => timers.push({ fn, ms }),
    },
  );

  schedule(0);
  timers[0].fn();
  await tick();
  await tick();

  assert.equal(logs.length, 1);
  assert.match(logs[0], /sync boom/);
  assert.equal(timers.length, 2);
}

// -- createVersionResolver ------------------------------------------------

// A successful fetch returns and caches the version.
{
  const resolveVersion = createVersionResolver(
    async () => ({ version: [2, 3000, 99] }),
    { log: () => {} },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 99]);
}

// A fetch that never settles resolves within the timeout bound instead of
// pending forever; before any success there is no cache, so the resolver
// yields null (callers fall back to the Baileys default).
{
  const logs = [];
  const resolveVersion = createVersionResolver(
    () => new Promise(() => {}),
    { timeoutMs: 20, log: line => logs.push(line) },
  );
  assert.equal(await resolveVersion(), null);
  assert.equal(logs.length, 1);
}

// After one success, later failures fall back to the cached version.
{
  const logs = [];
  let calls = 0;
  const resolveVersion = createVersionResolver(
    async () => {
      calls += 1;
      if (calls === 1) return { version: [2, 3000, 42] };
      throw new Error('network down');
    },
    { timeoutMs: 20, log: line => logs.push(line) },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 42]);
  assert.deepEqual(await resolveVersion(), [2, 3000, 42]);
  assert.equal(logs.length, 1);
  assert.match(logs[0], /network down/);
}

// -- createLatestVersionFetcher -------------------------------------------

// The first source that answers isLatest:true wins; later sources are not asked.
{
  const logs = [];
  let secondCalls = 0;
  const fetchVersion = createLatestVersionFetcher([
    ['web', async () => ({ version: [2, 3000, 1057574009], isLatest: true })],
    ['repo', async () => { secondCalls += 1; return { version: [2, 3000, 1], isLatest: true }; }],
  ], { log: line => logs.push(line) });
  assert.deepEqual(await fetchVersion(), { version: [2, 3000, 1057574009] });
  assert.equal(secondCalls, 0);
  assert.equal(logs.length, 1);
  assert.match(logs[0], /2\.3000\.1057574009 \(from web\)/);
  await fetchVersion();
  assert.equal(logs.length, 1, 'an unchanged version is not logged again');
}

// Regression (2026-12-05): Baileys answers a failed lookup with its bundled number
// and isLatest:false instead of throwing. That answer must never be adopted — the
// next source is tried instead.
{
  const fetchVersion = createLatestVersionFetcher([
    ['repo', async () => ({ version: [2, 3000, 1035194821], isLatest: false, error: { message: 'Not Found' } })],
    ['web', async () => ({ version: [2, 3000, 1057574009], isLatest: true })],
  ], { log: () => {} });
  assert.deepEqual(await fetchVersion(), { version: [2, 3000, 1057574009] });
}

// When no source is current it throws (naming each failure), so the resolver keeps
// its last good version rather than caching the stale bundled one.
{
  const logs = [];
  let calls = 0;
  const resolveVersion = createVersionResolver(
    createLatestVersionFetcher([
      ['web', async () => {
        calls += 1;
        if (calls === 1) return { version: [2, 3000, 77], isLatest: true };
        throw new Error('sw.js timed out');
      }],
      ['repo', async () => ({ version: [2, 3000, 1035194821], isLatest: false, error: { message: 'Not Found' } })],
    ], { log: () => {} }),
    { timeoutMs: 50, log: line => logs.push(line) },
  );
  assert.deepEqual(await resolveVersion(), [2, 3000, 77]);
  assert.deepEqual(await resolveVersion(), [2, 3000, 77], 'stale bundled number must not replace the cache');
  assert.equal(logs.length, 1);
  assert.match(logs[0], /web: sw\.js timed out; repo: Not Found/);
}

console.log('bridge.reconnect.test.mjs: all assertions passed');
