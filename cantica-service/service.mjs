import { execFile } from 'node:child_process';
import { access, mkdtemp, rm } from 'node:fs/promises';
import { createWriteStream } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { setTimeout as delay } from 'node:timers/promises';
import { promisify } from 'node:util';

const run = promisify(execFile);

function required(name) {
  const value = process.env[name]?.trim();
  if (!value) throw new Error(`Missing ${name}`);
  return value;
}

function seconds(name) {
  const value = Number(required(name));
  if (!Number.isSafeInteger(value) || value < 1 || value > 86400) {
    throw new Error(`${name} must be between 1 and 86400 seconds`);
  }
  return value * 1000;
}

const worker = new URL(required('CANTICA_WORKER_URL'));
if (worker.protocol !== 'https:' && !['localhost', '127.0.0.1'].includes(worker.hostname)) {
  throw new Error('The Worker URL must use HTTPS');
}
const token = required('HOMR_SERVICE_TOKEN');
const [binary, ...models] = ['HOMR_BINARY', 'HOMR_SEGNET', 'HOMR_ENCODER', 'HOMR_DECODER']
  .map(name => resolve(required(name)));
await Promise.all([binary, ...models].map(file => access(file)));
const pollInterval = seconds('HOMR_POLL_SECONDS');
const jobTimeout = seconds('HOMR_JOB_TIMEOUT_SECONDS');

const shutdown = new AbortController();
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.once(signal, () => shutdown.abort());
}
const failures = new Map();

async function callWorker(route, params, options = {}) {
  const url = new URL(`/internal/homr/${route}`, worker);
  url.search = new URLSearchParams(params).toString();
  const response = await fetch(url, {
    ...options,
    redirect: 'error',
    headers: { Authorization: `Bearer ${token}`, ...options.headers },
    signal: AbortSignal.any([shutdown.signal, AbortSignal.timeout(60000)]),
  });
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(`${route} returned HTTP ${response.status}`);
  }
  return response;
}

async function processJob(job) {
  const dir = await mkdtemp(join(tmpdir(), 'cantica-homr-'));
  try {
    const pdf = join(dir, 'score.pdf');
    const response = await callWorker('pdf', job);
    await pipeline(Readable.fromWeb(response.body), createWriteStream(pdf));
    const { stdout } = await run(binary, [pdf, ...models], {
      signal: shutdown.signal,
      timeout: jobTimeout,
      maxBuffer: 8 * 1024 * 1024,
    });
    await callWorker('result', job, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: stdout,
    });
    failures.delete(job.key);
    console.log(`Published homr-rs note map for ${job.key}`);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

async function poll() {
  let cursor;
  do {
    const response = await callWorker('jobs', cursor ? { cursor } : {});
    const page = await response.json();
    for (const job of page.jobs) {
      if (shutdown.signal.aborted) return;
      const prior = failures.get(job.key);
      if (prior?.etag === job.etag && prior.retryAt > Date.now()) continue;
      try {
        await processJob(job);
      } catch (error) {
        if (shutdown.signal.aborted) return;
        const attempts = prior?.etag === job.etag ? prior.attempts + 1 : 1;
        failures.set(job.key, {
          etag: job.etag,
          attempts,
          retryAt: Date.now() + Math.min(3600000, pollInterval * 2 ** Math.min(attempts, 10)),
        });
        console.error(`homr-rs failed for ${job.key}: ${error.message}`);
      }
    }
    cursor = page.cursor;
  } while (cursor && !shutdown.signal.aborted);
}

console.log('Cantica homr-rs service started');
while (!shutdown.signal.aborted) {
  try {
    await poll();
  } catch (error) {
    if (!shutdown.signal.aborted) console.error(`homr-rs poll failed: ${error.message}`);
  }
  await delay(pollInterval, undefined, { signal: shutdown.signal }).catch(error => {
    if (error.name !== 'AbortError') throw error;
  });
}
