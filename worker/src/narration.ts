// Spoken explanations of a run's steps, in Vietnamese, made only when a person asks for one.
//
//   POST /v1/projects/:p/runs/:r/narration                      write (or reuse) the script of one step
//        {stage_key, mode: explain|dialogue, digest, cast?, llm?} → {script_key, segments, cached, tts}
//   POST /v1/projects/:p/runs/:r/narration/:scriptKey/audio/:i  one segment as audio/mpeg {voices?}
//
// The caller is already a member of the project (app.ts checks it before calling here).
// `digest` is the step's own content as the app shows it (papers, scores, cards, agent messages); the
// script is written from it alone, and numbers the model wrote that the digest does not hold are sent back
// once for correction, then the sentences holding them are dropped.
// The person's LLM key comes in `llm` like a run start and is never stored, hashed into a key or logged.
// Without a key of their own, the lab's shared model (Settings › Language model) is used when it is set.
// Cache (R2, outside the run folder the engine mirrors):
//   i2h/narration/<runId>/<scriptKey>.json   script; key = hash of mode, stage, digest and prompt version
//   i2h/narration/<runId>/<stage>/<mode>/<voiceId>/<NN>-<speaker>-<hash>.mp3   one line, made only when the
//                                            person turns audio on; hash = model, voice and text
//   i2h/narration/voices/<name>.txt          a voice name resolved to its ElevenLabs id
import type { Bucket } from './app';
import { hasOwnKey } from './sharedLlm';

export interface NarrationDeps {
  bucket: Bucket;
  /** Outbound fetch (the person's LLM endpoint and ElevenLabs); injected so tests need no network. */
  fetch: typeof fetch;
  /** Secret ELEVENLABS_API_KEY; without it scripts still work and audio answers 503 tts_not_configured. */
  elevenLabsKey?: string;
  /** ElevenLabs model id; it must speak Vietnamese (eleven_v3, eleven_flash_v2_5). */
  ttsModel: string;
  /** The narrator's voice: an ElevenLabs voice id or a voice name in the account. */
  narratorVoice: string;
  /** Default voice per agent role (id or name); a role without one speaks with the narrator's voice. */
  agentVoices: Record<string, string>;
  /** The lab's shared model (sharedLlm.ts) when stored and enabled; used only when the body's llm has no key. */
  sharedLlm?: () => Promise<unknown>;
}

const PROMPT_VERSION = 'v1';
export const ROLES = [
  'steward',
  'strategist',
  'librarian',
  'theorist',
  'methodologist',
  'skeptic',
  'pi',
  'interpreter',
  'reporter',
  'reviewer',
  'code',
] as const;
const ROLE_NAMES: Record<string, string> = {
  narrator: 'Người dẫn chuyện',
  steward: 'Steward (người quản lý dữ liệu)',
  strategist: 'Strategist (chiến lược tìm kiếm)',
  librarian: 'Librarian (thủ thư, tìm và sàng lọc bài báo)',
  theorist: 'Theorist (nhà lý thuyết)',
  methodologist: 'Methodologist (chuyên gia phương pháp)',
  skeptic: 'Skeptic (người phản biện)',
  pi: 'PI (trưởng nhóm nghiên cứu)',
  interpreter: 'Interpreter (diễn giải kết quả)',
  reporter: 'Reporter (người viết báo cáo)',
  reviewer: 'Reviewer (người bình duyệt độc lập)',
  code: 'Code (lập trình thí nghiệm)',
};
const MAX_DIGEST = 48_000;
const MAX_SEGMENTS = 24;
const MAX_SEGMENT_CHARS = 1_200;
const MAX_SCRIPT_CHARS = 6_000;
const STAGE_KEY = /^[A-Za-z0-9_-]{1,60}$/;
const SCRIPT_KEY = /^[0-9a-f]{64}$/;
const VOICE_ID = /^[A-Za-z0-9]{20}$/;

export interface Segment {
  speaker: string;
  text: string;
}
interface Script {
  stage_key: string;
  mode: 'explain' | 'dialogue';
  segments: Segment[];
  /** Numbers the model kept writing that the step's data does not hold; their sentences were dropped. */
  dropped_numbers: string[];
  created_at: string;
}

const json = (status: number, body: unknown) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', 'Cache-Control': 'no-store' },
  });
const fail = (status: number, error: string, message: string) => json(status, { error, message });

async function sha256(text: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** JSON with object keys sorted, so the same content always hashes the same. */
export function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`;
  if (value && typeof value === 'object')
    return `{${Object.keys(value)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${canonical((value as Record<string, unknown>)[k])}`)
      .join(',')}}`;
  return JSON.stringify(value ?? null);
}

// ---------------------------------------------------------------------------------------------------
// Numbers: what the script may say
// ---------------------------------------------------------------------------------------------------

const NUMBER = /\d+(?:[.,]\d+)*/g;

/** A number in a canonical form: "0,82" and "0.82" and "0.820" are the same; "1.234" (Vietnamese thousands) is 1234. */
function normal(raw: string): string[] {
  const forms = new Set<string>();
  const add = (s: string) => {
    const n = Number(s);
    if (Number.isFinite(n)) forms.add(String(Math.round(n * 10_000) / 10_000));
  };
  add(raw.replace(/,/g, '.'));
  if (/^\d{1,3}([.,]\d{3})+$/.test(raw)) add(raw.replace(/[.,]/g, ''));
  add(raw.replace(/,/g, ''));
  return [...forms];
}

/** Every number the digest holds, with its percentage forms (0.82 ↔ 82). */
export function allowedNumbers(digest: unknown): Set<string> {
  const allowed = new Set<string>();
  for (const raw of canonical(digest).match(NUMBER) ?? [])
    for (const form of normal(raw)) {
      allowed.add(form);
      const n = Number(form);
      allowed.add(String(Math.round(n * 100 * 10_000) / 10_000));
      allowed.add(String(Math.round((n / 100) * 10_000) / 10_000));
      allowed.add(String(Math.round(n * 10) / 10));
      allowed.add(String(Math.round(n)));
    }
  return allowed;
}

/** Numbers in `text` the digest does not hold. Small counts (≤ 12) are allowed: "hai bước", "3 ý chính". */
export function unsupportedNumbers(text: string, allowed: Set<string>): string[] {
  const out: string[] = [];
  for (const raw of text.match(NUMBER) ?? []) {
    const forms = normal(raw);
    if (forms.some((f) => allowed.has(f) || (Number(f) <= 12 && Number.isInteger(Number(f))))) continue;
    out.push(raw);
  }
  return [...new Set(out)];
}

function dropSentences(text: string, numbers: string[]): string {
  return text
    .split(/(?<=[.!?…])\s+/)
    .filter((sentence) => !numbers.some((n) => sentence.includes(n)))
    .join(' ')
    .trim();
}

// ---------------------------------------------------------------------------------------------------
// The script
// ---------------------------------------------------------------------------------------------------

function prompt(mode: Script['mode'], stageKey: string, cast: string[], digest: unknown): string {
  const speakers = ['narrator', ...cast].map((s) => `- "${s}": ${ROLE_NAMES[s] ?? s}`).join('\n');
  const task =
    mode === 'explain'
      ? `Viết một đoạn thuyết minh (khoảng 180–350 từ) do "narrator" đọc, giải thích bước "${stageKey}" của một lượt nghiên cứu cho người mới đọc tài liệu khoa học:
1. Bước này làm gì trong quy trình nghiên cứu khoa học và vì sao cần nó (một hai câu).
2. Kết quả thật của bước này: nêu cụ thể bài báo, điểm số, phát hiện, khoảng trống, giả thuyết… có trong DỮ LIỆU.
3. Cách đọc các con số và tiêu chí (ví dụ điểm liên quan, ngưỡng giữ lại) bằng lời dễ hiểu.
4. Bước này chuyển gì sang bước sau.
Chia thành 3–6 đoạn, mỗi đoạn là một segment của "narrator".`
      : `Viết một cuộc hội thoại ngắn (8–16 lượt) giữa các agent đã làm bước "${stageKey}", để người mới hiểu các agent đã làm gì và vì sao.
Dựa trên tin nhắn và hoạt động thật của các agent trong DỮ LIỆU (feed, turns); mỗi agent nói đúng vai của mình.
"narrator" mở đầu một câu giới thiệu bước này và kết thúc bằng một câu tóm tắt điều rút ra.`;
  return `Bạn là người hướng dẫn khoa học nói tiếng Việt tự nhiên, rõ ràng, dành cho người nghe (văn nói, không markdown, không gạch đầu dòng).

${task}

Người nói được phép (chỉ dùng đúng các mã này):
${speakers}

QUY TẮC BẮT BUỘC:
- Chỉ dùng thông tin trong DỮ LIỆU. Không bịa bài báo, tác giả, con số, kết quả.
- Mọi con số phải lấy đúng từ DỮ LIỆU, viết bằng chữ số giống như trong DỮ LIỆU (ví dụ 0.82 giữ là 0.82). Không làm tròn, không tự tính số mới.
- Tên bài báo, thuật ngữ chuyên ngành giữ nguyên tiếng Anh, có thể giải thích ngắn bằng tiếng Việt.
- Nếu DỮ LIỆU thiếu, nói rõ là bước này chưa có kết quả đó, đừng đoán.
- Mỗi segment tối đa 900 ký tự.

Trả lời CHỈ bằng JSON: {"segments":[{"speaker":"narrator","text":"..."}]}

DỮ LIỆU (JSON của bước này):
${JSON.stringify(digest)}`;
}

interface Llm {
  base_url: string;
  api_key: string;
  model: string;
}

function parseLlm(value: unknown): Llm | null {
  if (!value || typeof value !== 'object') return null;
  const { base_url, api_key, model } = value as Record<string, unknown>;
  if (typeof base_url !== 'string' || typeof api_key !== 'string' || typeof model !== 'string') return null;
  if (!api_key || !model) return null;
  let url: URL;
  try {
    url = new URL(base_url);
  } catch {
    return null;
  }
  const local = url.hostname === 'localhost' || url.hostname === '127.0.0.1';
  if (!(url.protocol === 'https:' || (url.protocol === 'http:' && local)) || url.username || url.search) return null;
  return { base_url: base_url.replace(/\/+$/, ''), api_key, model };
}

class LlmError extends Error {}

/** Text of an OpenAI-compatible chat answer, streamed (as the engine asks 9router) or as one JSON body. */
export async function readChat(response: Response): Promise<string> {
  const raw = await response.text();
  if (!/^data:/m.test(raw)) {
    const body = JSON.parse(raw) as { choices?: { message?: { content?: unknown } }[] };
    const content = body.choices?.[0]?.message?.content;
    return typeof content === 'string' ? content : '';
  }
  let text = '';
  for (const line of raw.split(/\r?\n/)) {
    const data = line.startsWith('data:') ? line.slice(5).trim() : '';
    if (!data || data === '[DONE]') continue;
    try {
      const chunk = JSON.parse(data) as { choices?: { delta?: { content?: unknown } }[] };
      const piece = chunk.choices?.[0]?.delta?.content;
      if (typeof piece === 'string') text += piece;
    } catch {
      // a keep-alive or a partial line: nothing to add
    }
  }
  return text;
}

async function chat(deps: NarrationDeps, llm: Llm, messages: { role: string; content: string }[]): Promise<string> {
  const response = await deps
    .fetch(`${llm.base_url}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${llm.api_key}` },
      body: JSON.stringify({ model: llm.model, messages, stream: true }),
    })
    .catch(() => null);
  if (!response) throw new LlmError('the LLM endpoint could not be reached');
  if (!response.ok) throw new LlmError(`the LLM endpoint answered ${response.status}`);
  const content = await readChat(response).catch(() => '');
  if (!content.trim()) throw new LlmError('the LLM returned no text');
  return content;
}

/** The model's segments, cleaned: known speakers only, capped in number and length. */
export function parseSegments(text: string, speakers: Set<string>): Segment[] {
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start < 0 || end <= start) throw new LlmError('the LLM did not return JSON');
  let parsed: unknown;
  try {
    parsed = JSON.parse(text.slice(start, end + 1));
  } catch {
    throw new LlmError('the LLM returned malformed JSON');
  }
  const list = (parsed as { segments?: unknown }).segments;
  if (!Array.isArray(list)) throw new LlmError('the LLM returned no segments');
  const segments: Segment[] = [];
  let total = 0;
  for (const item of list) {
    if (!item || typeof item !== 'object') continue;
    const { speaker, text: said } = item as Record<string, unknown>;
    if (typeof said !== 'string' || !said.trim()) continue;
    const who = typeof speaker === 'string' && speakers.has(speaker.toLowerCase()) ? speaker.toLowerCase() : 'narrator';
    const clipped = said.replace(/\s+/g, ' ').trim().slice(0, MAX_SEGMENT_CHARS);
    if (total + clipped.length > MAX_SCRIPT_CHARS || segments.length >= MAX_SEGMENTS) break;
    total += clipped.length;
    segments.push({ speaker: who, text: clipped });
  }
  if (!segments.length) throw new LlmError('the LLM returned no usable segments');
  return segments;
}

async function writeScript(deps: NarrationDeps, runId: string, request: Request): Promise<Response> {
  const body = (await request.json().catch(() => null)) as Record<string, unknown> | null;
  if (!body || typeof body !== 'object') return fail(400, 'bad_request', 'body must be a JSON object');
  const stageKey = body.stage_key;
  const mode = body.mode;
  if (typeof stageKey !== 'string' || !STAGE_KEY.test(stageKey)) return fail(400, 'bad_request', 'stage_key is required');
  if (mode !== 'explain' && mode !== 'dialogue') return fail(400, 'bad_request', 'mode must be explain or dialogue');
  if (!body.digest || typeof body.digest !== 'object') return fail(400, 'bad_request', 'digest is required');
  const digestText = canonical(body.digest);
  if (digestText.length > MAX_DIGEST) return fail(413, 'too_large', `digest is longer than ${MAX_DIGEST} characters`);
  const cast = (Array.isArray(body.cast) ? body.cast : [])
    .map((c) => String(c).toLowerCase())
    .filter((c): c is (typeof ROLES)[number] => (ROLES as readonly string[]).includes(c));

  const scriptKey = await sha256(canonical({ v: PROMPT_VERSION, runId, stageKey, mode, cast, digest: body.digest }));
  const path = `i2h/narration/${runId}/${scriptKey}.json`;
  const cached = await deps.bucket.get(path);
  if (cached) {
    const script = JSON.parse(await cached.text()) as Script;
    return json(200, { script_key: scriptKey, ...script, cached: true, tts: Boolean(deps.elevenLabsKey) });
  }

  // A personal key wins, even a malformed one (it answers 400 rather than quietly using the lab's key).
  const llm = parseLlm(hasOwnKey(body.llm) ? body.llm : await deps.sharedLlm?.());
  if (!llm) return fail(400, 'llm_required', 'Set your LLM endpoint, model and key in Settings to write the explanation.');
  const speakers = new Set(['narrator', ...cast]);
  const allowed = allowedNumbers(body.digest);
  const messages = [{ role: 'user', content: prompt(mode, stageKey, cast, body.digest) }];
  let segments: Segment[];
  let dropped: string[] = [];
  try {
    const first = await chat(deps, llm, messages);
    segments = parseSegments(first, speakers);
    let bad = unsupportedNumbers(segments.map((s) => s.text).join(' '), allowed);
    if (bad.length) {
      const again = await chat(deps, llm, [
        ...messages,
        { role: 'assistant', content: first },
        {
          role: 'user',
          content: `Các con số sau không có trong DỮ LIỆU: ${bad.join(', ')}. Viết lại toàn bộ JSON, bỏ hoặc sửa các con số đó cho đúng DỮ LIỆU.`,
        },
      ]);
      segments = parseSegments(again, speakers);
      bad = unsupportedNumbers(segments.map((s) => s.text).join(' '), allowed);
      if (bad.length) {
        dropped = bad;
        segments = segments
          .map((s) => ({ ...s, text: dropSentences(s.text, bad) }))
          .filter((s) => s.text.length > 0);
        if (!segments.length) throw new LlmError('the explanation held only numbers the step does not have');
      }
    }
  } catch (error) {
    if (error instanceof LlmError) return fail(502, 'llm_failed', `Could not write the explanation: ${error.message}.`);
    throw error;
  }
  const script: Script = { stage_key: stageKey, mode, segments, dropped_numbers: dropped, created_at: new Date().toISOString() };
  await deps.bucket.put(path, JSON.stringify(script), { httpMetadata: { contentType: 'application/json' } });
  return json(201, { script_key: scriptKey, ...script, cached: false, tts: Boolean(deps.elevenLabsKey) });
}

// ---------------------------------------------------------------------------------------------------
// Audio
// ---------------------------------------------------------------------------------------------------

/** A voice id as given, or a voice name looked up once in the ElevenLabs account. */
async function voiceId(deps: NarrationDeps, voice: string): Promise<string | null> {
  if (VOICE_ID.test(voice)) return voice;
  const path = `i2h/narration/voices/${encodeURIComponent(voice.toLowerCase())}.txt`;
  const known = await deps.bucket.get(path);
  if (known) return (await known.text()).trim();
  const response = await deps
    .fetch(`https://api.elevenlabs.io/v2/voices?search=${encodeURIComponent(voice)}&page_size=20`, {
      headers: { 'xi-api-key': deps.elevenLabsKey ?? '' },
    })
    .catch(() => null);
  if (!response?.ok) return null;
  const body = (await response.json().catch(() => null)) as { voices?: { voice_id: string; name: string }[] } | null;
  const voices = body?.voices ?? [];
  const match =
    voices.find((v) => v.name.toLowerCase() === voice.toLowerCase()) ??
    voices.find((v) => v.name.toLowerCase().includes(voice.toLowerCase()));
  if (!match) return null;
  await deps.bucket.put(path, match.voice_id);
  return match.voice_id;
}

function voiceFor(deps: NarrationDeps, speaker: string, overrides: Record<string, unknown>): string {
  const own = overrides[speaker];
  if (typeof own === 'string' && own.trim()) return own.trim().slice(0, 100);
  if (speaker !== 'narrator' && deps.agentVoices[speaker]) return deps.agentVoices[speaker];
  const narrator = overrides.narrator;
  return typeof narrator === 'string' && narrator.trim() ? narrator.trim().slice(0, 100) : deps.narratorVoice;
}

async function audio(deps: NarrationDeps, runId: string, scriptKey: string, index: number, request: Request) {
  if (!SCRIPT_KEY.test(scriptKey) || !Number.isInteger(index) || index < 0) return fail(404, 'not_found', 'not found');
  const stored = await deps.bucket.get(`i2h/narration/${runId}/${scriptKey}.json`);
  if (!stored) return fail(404, 'not_found', 'explanation not found');
  const script = JSON.parse(await stored.text()) as Script;
  const segment = script.segments[index];
  if (!segment) return fail(404, 'not_found', 'no such segment');
  if (!deps.elevenLabsKey)
    return fail(503, 'tts_not_configured', 'Audio is not set up yet: the ELEVENLABS_API_KEY secret is missing.');
  const body = request.headers.get('content-type')?.includes('json')
    ? ((await request.json().catch(() => ({}))) as Record<string, unknown>)
    : {};
  const overrides = body.voices && typeof body.voices === 'object' ? (body.voices as Record<string, unknown>) : {};
  const narrator = voiceFor(deps, 'narrator', overrides);
  const voice = voiceFor(deps, segment.speaker, overrides);
  // An agent's voice that the account does not have speaks with the narrator's voice instead.
  const id = (await voiceId(deps, voice)) ?? (voice === narrator ? null : await voiceId(deps, narrator));
  if (!id) return fail(422, 'voice_not_found', `ElevenLabs has no voice "${voice}" in this account.`);

  // Named so a person can find a line in the bucket: run, step, style, voice, line number, then a short hash of
  // the model and text (a rewritten line gets a new file).
  const line = String(index + 1).padStart(2, '0');
  const pathFor = async (voiceId: string) => {
    const hash = (await sha256(canonical({ model: deps.ttsModel, voice: voiceId, text: segment.text }))).slice(0, 12);
    return `i2h/narration/${runId}/${script.stage_key}/${script.mode}/${voiceId}/${line}-${segment.speaker}-${hash}.mp3`;
  };
  const headers = (voiceId: string) => ({
    'Content-Type': 'audio/mpeg',
    'Cache-Control': 'private, max-age=86400',
    'X-Voice-Id': voiceId,
  });
  const cached = await deps.bucket.get(await pathFor(id));
  if (cached) return new Response(await cached.arrayBuffer(), { headers: headers(id) });

  const speak = (voiceId: string) =>
    deps
      .fetch(`https://api.elevenlabs.io/v1/text-to-speech/${voiceId}?output_format=mp3_44100_128`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'xi-api-key': deps.elevenLabsKey ?? '', Accept: 'audio/mpeg' },
        body: JSON.stringify({ text: segment.text, model_id: deps.ttsModel, language_code: 'vi' }),
      })
      .catch(() => null);
  let used = id;
  let response = await speak(id);
  // A preset agent voice ElevenLabs refuses (removed, not in this plan): try the narrator's once.
  if (response && [400, 404, 422].includes(response.status) && voice !== narrator) {
    const fallback = await voiceId(deps, narrator);
    if (fallback && fallback !== id) {
      const kept = await deps.bucket.get(await pathFor(fallback));
      if (kept) return new Response(await kept.arrayBuffer(), { headers: headers(fallback) });
      used = fallback;
      response = await speak(fallback);
    }
  }
  if (!response) return fail(502, 'tts_failed', 'ElevenLabs could not be reached.');
  if (!response.ok) {
    const status = response.status === 429 ? 429 : 502;
    return fail(status, 'tts_failed', `ElevenLabs answered ${response.status}.`);
  }
  const bytes = await response.arrayBuffer();
  await deps.bucket.put(await pathFor(used), bytes, {
    httpMetadata: { contentType: 'audio/mpeg' },
    customMetadata: { run: runId, stage: script.stage_key, mode: script.mode, speaker: segment.speaker, model: deps.ttsModel },
  });
  return new Response(bytes, { headers: headers(used) });
}

/** `rest` is what follows `/runs/:r/narration`. */
export async function narrationRoute(deps: NarrationDeps, runId: string, rest: string[], request: Request) {
  if (request.method !== 'POST') return fail(405, 'method_not_allowed', 'POST only');
  if (rest.length === 0) return writeScript(deps, runId, request);
  const [scriptKey, kind, index] = rest;
  if (rest.length === 3 && scriptKey && kind === 'audio' && index !== undefined && /^\d{1,2}$/.test(index))
    return audio(deps, runId, scriptKey, Number(index), request);
  return fail(404, 'not_found', 'not found');
}
