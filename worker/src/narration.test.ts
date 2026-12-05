import { describe, expect, it } from 'vitest';
import type { Bucket } from './app';
import { allowedNumbers, narrationRoute, parseSegments, readChat, unsupportedNumbers, type NarrationDeps } from './narration';

function memoryBucket(): Bucket & { keys: () => string[] } {
  const objects = new Map<string, ArrayBuffer>();
  return {
    keys: () => [...objects.keys()],
    async get(key) {
      const data = objects.get(key);
      return data ? { arrayBuffer: async () => data, text: async () => new TextDecoder().decode(data) } : null;
    },
    async put(key, value) {
      objects.set(key, typeof value === 'string' ? (new TextEncoder().encode(value).buffer as ArrayBuffer) : value);
    },
    async list() {
      return { objects: [], truncated: false };
    },
  };
}

const DIGEST = { stage: 'screen', kept: [{ title: 'Paper A', relevance: 0.82 }], relevanceMin: 0.6, candidates: 140 };
const LLM = { base_url: 'https://llm.example/v1', api_key: 'sk-secret', model: 'm' };

function deps(replies: string[], key?: string) {
  const calls: { url: string; body: string }[] = [];
  const bucket = memoryBucket();
  const d: NarrationDeps = {
    bucket,
    elevenLabsKey: key,
    ttsModel: 'eleven_v3',
    narratorVoice: 'AAAAAAAAAAAAAAAAAAAA',
    agentVoices: { librarian: 'BBBBBBBBBBBBBBBBBBBB' },
    fetch: (async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      calls.push({ url, body: String(init?.body ?? '') });
      if (url.includes('/chat/completions'))
        return Response.json({ choices: [{ message: { content: replies.shift() ?? '' } }] });
      if (url.includes('text-to-speech')) return new Response(new Uint8Array([1, 2, 3]));
      return new Response('nope', { status: 404 });
    }) as typeof fetch,
  };
  return { d, calls, bucket };
}

const post = (body: unknown) =>
  new Request('https://w/x', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });

const reply = (segments: { speaker: string; text: string }[]) => JSON.stringify({ segments });

describe('numbers', () => {
  it('accepts the digest numbers in Vietnamese and percent forms', () => {
    const allowed = allowedNumbers(DIGEST);
    expect(unsupportedNumbers('Điểm 0,82 tức 82%, ngưỡng 0.6, 140 ứng viên, 3 ý', allowed)).toEqual([]);
    expect(unsupportedNumbers('độ chính xác 97.5', allowed)).toEqual(['97.5']);
  });
});

describe('readChat', () => {
  it('reads a streamed answer and a plain one', async () => {
    const sse = [
      'data: {"choices":[{"delta":{"content":"Xin "}}]}',
      '',
      'data: {"choices":[{"delta":{"content":"chào"}}]}',
      '',
      'data: [DONE]',
    ].join('\n');
    expect(await readChat(new Response(sse))).toBe('Xin chào');
    expect(await readChat(Response.json({ choices: [{ message: { content: 'ok' } }] }))).toBe('ok');
  });
});

describe('parseSegments', () => {
  it('keeps known speakers, maps unknown ones to the narrator', () => {
    const s = parseSegments(`ok ${reply([{ speaker: 'Librarian', text: 'a' }, { speaker: 'ghost', text: 'b' }])}`, new Set(['narrator', 'librarian']));
    expect(s.map((x) => x.speaker)).toEqual(['librarian', 'narrator']);
  });
});

describe('narration routes', () => {
  it('writes a script once, then serves it from the cache without the LLM', async () => {
    const { d, calls } = deps([reply([{ speaker: 'narrator', text: 'Bài Paper A có điểm 0.82.' }])]);
    const body = { stage_key: 'screen', mode: 'explain', digest: DIGEST, cast: ['librarian'], llm: LLM };
    const first = await narrationRoute(d, 'run-1', [], post(body));
    expect(first.status).toBe(201);
    const script = (await first.json()) as { script_key: string; segments: unknown[]; tts: boolean };
    expect(script.segments).toHaveLength(1);
    expect(script.tts).toBe(false);
    const again = await narrationRoute(d, 'run-1', [], post({ ...body, llm: undefined }));
    expect(again.status).toBe(200);
    expect(((await again.json()) as { cached: boolean }).cached).toBe(true);
    expect(calls.filter((c) => c.url.includes('chat'))).toHaveLength(1);
  });

  it('never keeps the LLM key', async () => {
    const { d, bucket } = deps([reply([{ speaker: 'narrator', text: 'Paper A.' }])]);
    await narrationRoute(d, 'run-1', [], post({ stage_key: 'screen', mode: 'explain', digest: DIGEST, llm: LLM }));
    for (const key of bucket.keys()) {
      expect(key).not.toContain('sk-secret');
      expect(await (await bucket.get(key))!.text()).not.toContain('sk-secret');
    }
  });

  it('asks once to fix invented numbers, then drops their sentences', async () => {
    const bad = reply([{ speaker: 'narrator', text: 'Paper A đạt 0.82. Độ chính xác 97.5 phần trăm.' }]);
    const { d, calls } = deps([bad, bad]);
    const res = await narrationRoute(d, 'run-1', [], post({ stage_key: 'screen', mode: 'explain', digest: DIGEST, llm: LLM }));
    const out = (await res.json()) as { segments: { text: string }[]; dropped_numbers: string[] };
    expect(calls.filter((c) => c.url.includes('chat'))).toHaveLength(2);
    expect(out.segments[0]!.text).toBe('Paper A đạt 0.82.');
    expect(out.dropped_numbers).toEqual(['97.5']);
  });

  it('needs an LLM when nothing is cached', async () => {
    const { d } = deps([]);
    const res = await narrationRoute(d, 'run-1', [], post({ stage_key: 'screen', mode: 'explain', digest: DIGEST }));
    expect(res.status).toBe(400);
    expect(((await res.json()) as { error: string }).error).toBe('llm_required');
  });

  it('uses the shared model only when the body has no key of its own', async () => {
    const shared = { base_url: 'https://lab.example/v1', api_key: 'sk-lab', model: 'lab' };
    const { d, calls } = deps([reply([{ speaker: 'narrator', text: 'Mở đầu.' }])]);
    d.sharedLlm = async () => shared;
    // A personal key wins, even with a bad endpoint: no quiet switch to the lab's key.
    const bad = await narrationRoute(d, 'run-1', [], post({ stage_key: 'screen', mode: 'explain', digest: DIGEST, llm: { ...LLM, base_url: 'http://x.example' } }));
    expect(((await bad.json()) as { error: string }).error).toBe('llm_required');
    expect(calls).toHaveLength(0);
    const res = await narrationRoute(d, 'run-1', [], post({ stage_key: 'screen', mode: 'explain', digest: DIGEST }));
    expect(res.status).toBe(201);
    expect(calls.map((c) => c.url)).toEqual(['https://lab.example/v1/chat/completions']);
  });

  it('answers tts_not_configured without the ElevenLabs secret, and makes audio per segment with it', async () => {
    const segments = [
      { speaker: 'narrator', text: 'Mở đầu.' },
      { speaker: 'librarian', text: 'Tôi giữ Paper A.' },
    ];
    const none = deps([reply(segments)]);
    const made = await narrationRoute(none.d, 'run-1', [], post({ stage_key: 'screen', mode: 'dialogue', digest: DIGEST, cast: ['librarian'], llm: LLM }));
    const { script_key } = (await made.json()) as { script_key: string };
    expect((await narrationRoute(none.d, 'run-1', [script_key, 'audio', '0'], post({}))).status).toBe(503);

    const withKey: NarrationDeps = { ...none.d, elevenLabsKey: 'xi' };
    const audio = await narrationRoute(withKey, 'run-1', [script_key, 'audio', '1'], post({}));
    expect(audio.status).toBe(200);
    expect(audio.headers.get('content-type')).toBe('audio/mpeg');
    const tts = none.calls.filter((c) => c.url.includes('text-to-speech'));
    expect(tts[0]!.url).toContain('BBBBBBBBBBBBBBBBBBBB');
    expect(none.bucket.keys().filter((k) => k.endsWith('.mp3'))).toEqual([
      expect.stringMatching(/^i2h\/narration\/run-1\/screen\/dialogue\/BBBBBBBBBBBBBBBBBBBB\/02-librarian-[0-9a-f]{12}\.mp3$/),
    ]);
    // Played again: from R2, no second ElevenLabs call.
    await narrationRoute(withKey, 'run-1', [script_key, 'audio', '1'], post({}));
    expect(none.calls.filter((c) => c.url.includes('text-to-speech'))).toHaveLength(1);
  });
});
