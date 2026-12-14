import {DeviceEventEmitter, NativeModules} from 'react-native';

import type {LlamaContext} from 'llama.rn';

import type {
  ApiCompletionParams,
  CompletionResult,
  CompletionStreamData,
} from '../utils/completionTypes';
import {ReasoningSplitter} from './liteRtStreamSplitter';

/**
 * Adapter that makes a LiteRT-LM model look like a llama.rn LlamaContext.
 *
 * Unlike the first cut, this one mirrors PocketPal's semantics instead of
 * bypassing them: the whole message array is forwarded on every turn (system
 * prompt, edited messages, regenerations — all of it). The native side keeps a
 * live LiteRT Conversation and decides whether the incoming history is an
 * extension of what it already saw; if not, it rebuilds the conversation with
 * the full history injected. Same observable behaviour as the llama.cpp path.
 */

type LiteRtInfo = {
  backend: string;
  visionBackend: string;
  maxNumTokens: number;
  vision: boolean;
};

type LiteRtTurn = {role: string; text: string; images: string[]};

type LiteRtRequest = {
  messages: LiteRtTurn[];
  system: string;
  sampler: {topK: number; topP: number; temperature: number; seed: number};
  maxTokens: number;
};

type LiteRtNativeModule = {
  load(path: string, options: object): Promise<LiteRtInfo>;
  generate(request: LiteRtRequest): Promise<boolean>;
  stop(): Promise<boolean>;
  reset(): Promise<boolean>;
  unload(): Promise<boolean>;
};

type EmitterSub = {remove: () => void};

const native: LiteRtNativeModule | undefined = NativeModules.LiteRtLm;

export function isLiteRtModelPath(path: string): boolean {
  return path.toLowerCase().endsWith('.litertlm');
}

/** Gemma 4 / any file that ships vision weights; NPU text + GPU vision. */
export function looksMultimodal(path: string): boolean {
  const name = path.split('/').pop() ?? path;
  return /(gemma-?4|e2b|e4b|vision|multimodal)/i.test(name);
}

/** Last backend that actually initialised: 'npu' | 'gpu' | 'cpu'. */
export let lastLiteRtBackend: string | null = null;
export let lastLiteRtInfo: LiteRtInfo | null = null;

type MsgPart = {type?: string; text?: string; image_url?: {url?: string}};

function partToText(item: unknown): string {
  if (typeof item === 'string') {
    return item;
  }
  const part = item as MsgPart;
  if (part?.type === 'text') {
    return part.text ?? '';
  }
  return '';
}

function stripFileScheme(path: string): string {
  return path.startsWith('file://') ? decodeURIComponent(path.slice(7)) : path;
}

function partToImage(item: unknown): string | null {
  const part = item as MsgPart;
  if (part?.type === 'image_url' && part.image_url?.url) {
    return stripFileScheme(part.image_url.url);
  }
  return null;
}

function toTurn(message: {
  role?: string;
  content?: unknown;
}): LiteRtTurn | null {
  const role = message?.role ?? 'user';
  const content = message?.content;

  if (typeof content === 'string') {
    return content.trim() ? {role, text: content, images: []} : null;
  }
  if (!Array.isArray(content)) {
    return null;
  }

  const text = content.map(partToText).join('').trim();
  const images = content
    .map(partToImage)
    .filter((p): p is string => typeof p === 'string' && p.length > 0);

  if (!text && images.length === 0) {
    return null;
  }
  return {role, text, images};
}

type Built = {system: string; messages: LiteRtTurn[]};

function buildTurns(params: ApiCompletionParams): Built {
  const anyParams = params as any;

  if (typeof anyParams.prompt === 'string' && anyParams.prompt.length > 0) {
    const system =
      typeof anyParams.system_prompt === 'string' ? anyParams.system_prompt : '';
    return {
      system,
      messages: [{role: 'user', text: anyParams.prompt, images: []}],
    };
  }

  const raw = (anyParams.messages ?? []) as Array<{
    role?: string;
    content?: unknown;
  }>;

  const systemParts: string[] = [];
  const messages: LiteRtTurn[] = [];

  for (const message of raw) {
    const turn = toTurn(message);
    if (!turn) {
      continue;
    }
    if (turn.role === 'system') {
      systemParts.push(turn.text);
      continue;
    }
    messages.push(turn);
  }

  return {system: systemParts.join('\n\n'), messages};
}

/** Rough token estimate — good enough to keep us under the window. */
function estimateTokens(turn: LiteRtTurn): number {
  return Math.ceil(turn.text.length / 3) + turn.images.length * 256;
}

/**
 * Keep the newest turns that fit. Same idea as PocketPal's own "last N turns"
 * window, just enforced against the LiteRT token budget.
 */
function fitContext(
  messages: LiteRtTurn[],
  maxTokens: number,
): {messages: LiteRtTurn[]; dropped: number} {
  const budget = Math.max(512, Math.floor(maxTokens * 0.85));
  let total = 0;
  let start = messages.length;

  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const cost = estimateTokens(messages[i]);
    if (total + cost > budget && start < messages.length) {
      break;
    }
    total += cost;
    start = i;
  }

  return {messages: messages.slice(start), dropped: start};
}

function stopWordsOf(params: ApiCompletionParams): string[] {
  const stop = (params as any).stop;
  return Array.isArray(stop)
    ? stop.filter((s: unknown) => typeof s === 'string' && s)
    : [];
}

export async function createLiteRtContext(
  modelPath: string,
  options: {maxNumTokens?: number; vision?: boolean} = {},
): Promise<LlamaContext> {
  if (!native) {
    throw new Error(
      'LiteRtLm native module missing — rebuild the Android app after patching Gradle.',
    );
  }

  const info = await native.load(modelPath, {
    maxNumTokens: options.maxNumTokens ?? 4096,
    vision: options.vision === true,
  });
  lastLiteRtBackend = info.backend;
  lastLiteRtInfo = info;
  // eslint-disable-next-line no-console
  console.log(
    `[LiteRt] ${modelPath} → backend=${info.backend} vision=${info.visionBackend} ctx=${info.maxNumTokens}`,
  );

  let released = false;

  const ensureAlive = () => {
    if (released) {
      throw new Error('LiteRT context already released');
    }
  };

  const context = {
    id: modelPath,
    model: {
      metadata: {} as Record<string, string>,
      desc: modelPath.split('/').pop() ?? modelPath,
      size: 0,
      nParams: 0,
    },

    __backend: info.backend,
    __vision: info.vision,

    async completion(
      params: ApiCompletionParams,
      callback?: (data: CompletionStreamData) => void,
    ): Promise<CompletionResult> {
      ensureAlive();

      const built = buildTurns(params);
      if (built.messages.length === 0) {
        throw new Error('LiteRT: nothing to send');
      }

      const fitted = fitContext(built.messages, info.maxNumTokens);
      if (fitted.dropped > 0) {
        // eslint-disable-next-line no-console
        console.log(
          `[LiteRt] context window trimmed ${fitted.dropped} old turn(s)`,
        );
      }

      const stops = stopWordsOf(params);
      const anyParams = params as any;
      const request: LiteRtRequest = {
        system: built.system,
        messages: fitted.messages,
        sampler: {
          temperature:
            typeof anyParams.temperature === 'number'
              ? anyParams.temperature
              : 0.8,
          topK: typeof anyParams.top_k === 'number' ? anyParams.top_k : 40,
          topP: typeof anyParams.top_p === 'number' ? anyParams.top_p : 0.95,
          seed: typeof anyParams.seed === 'number' ? anyParams.seed : 0,
        },
        maxTokens:
          typeof anyParams.n_predict === 'number' && anyParams.n_predict > 0
            ? anyParams.n_predict
            : -1,
      };

      return await new Promise<CompletionResult>((resolve, reject) => {
        const subs: EmitterSub[] = [];
        const splitter = new ReasoningSplitter();
        let text = '';
        let reasoning = '';
        let chunks = 0;
        let hitStop: string | undefined;
        let settled = false;
        let firstTokenMs = 0;
        let createMs = 0;
        const startedAt = Date.now();

        const cleanup = () => {
          subs.forEach(sub => {
            try {
              sub.remove();
            } catch {}
          });
          subs.length = 0;
        };

        const finish = (stopped: boolean) => {
          if (settled) {
            return;
          }
          settled = true;
          cleanup();
          const wall = Math.max(1, Date.now() - startedAt);
          const promptChars = fitted.messages.reduce(
            (sum, turn) => sum + turn.text.length,
            0,
          );
          const promptTokens = Math.ceil(promptChars / 3);
          // free the wall clock between first token and the end: that is the
          // only part that really belongs to decoding
          const decodeMs = Math.max(1, wall - firstTokenMs);
          resolve({
            text,
            content: text,
            reasoning_content: reasoning || undefined,
            timings: {
              predicted_n: chunks,
              predicted_ms: decodeMs,
              predicted_per_token_ms: chunks > 0 ? decodeMs / chunks : 0,
              predicted_per_second: (chunks * 1000) / decodeMs,
              prompt_n: promptTokens,
              prompt_ms: createMs + firstTokenMs,
            },
            tokens_predicted: chunks,
            tokens_evaluated: promptTokens,
            stopped_eos: !stopped,
            stopped_word: hitStop,
            truncated: fitted.dropped > 0,
          });
        };

        const applyChunks = (parts: Array<{content?: string; reasoning?: string}>) => {
          for (const part of parts) {
            if (hitStop) {
              return;
            }
            if (part.reasoning) {
              reasoning += part.reasoning;
              callback?.({
                token: '',
                content: '',
                reasoning_content: part.reasoning,
                accumulated_text: text,
              } as CompletionStreamData);
              continue;
            }
            if (!part.content) {
              continue;
            }
            chunks += 1;
            text += part.content;

            for (const word of stops) {
              const at = text.indexOf(word);
              if (at >= 0) {
                text = text.slice(0, at);
                hitStop = word;
                void native!.stop();
                break;
              }
            }

            if (!hitStop) {
              callback?.({
                token: part.content,
                content: part.content,
                accumulated_text: text,
              } as CompletionStreamData);
            }
          }
        };

        subs.push(
          DeviceEventEmitter.addListener('LiteRtToken', (event: any) => {
            const piece: string = event?.payload ?? '';
            if (!piece) {
              return;
            }
            applyChunks(splitter.push(piece));
          }),
        );

        subs.push(
          DeviceEventEmitter.addListener('LiteRtTiming', (event: any) => {
            firstTokenMs = Number(event?.firstTokenMs) || 0;
            createMs = Number(event?.createMs) || 0;
          }),
        );

        subs.push(
          DeviceEventEmitter.addListener('LiteRtDone', () => {
            applyChunks(splitter.flush());
            finish(hitStop !== undefined);
          }),
        );

        subs.push(
          DeviceEventEmitter.addListener('LiteRtError', (event: any) => {
            if (settled) {
              return;
            }
            settled = true;
            cleanup();
            reject(new Error(event?.payload ?? 'LiteRT generation failed'));
          }),
        );

        native!.generate(request).catch((error: unknown) => {
          if (settled) {
            return;
          }
          settled = true;
          cleanup();
          reject(error);
        });
      });
    },

    async stopCompletion(): Promise<void> {
      await native!.stop();
    },

    async detokenize(): Promise<string> {
      // LiteRT streams decoded text; nothing to detokenize here.
      return '';
    },

    /**
     * llama.rn exposes the Jinja-rendered prompt here. LiteRT renders its own
     * template natively, so this is only used by the app for trigger-marker
     * detection and prompt inspection — a readable transcript is enough.
     */
    async getFormattedChat(messages: Array<{role?: string; content?: unknown}>) {
      const transcript = (messages ?? [])
        .map(message => {
          const turn = toTurn(message);
          if (!turn) {
            return '';
          }
          const label =
            turn.role === 'assistant'
              ? 'assistant'
              : turn.role === 'system'
              ? 'system'
              : 'user';
          const media = turn.images.length > 0 ? `[${turn.images.length} image]` : '';
          return `${label}: ${turn.text}${media}`;
        })
        .filter(Boolean)
        .join('\n');

      return {
        chat_format: 'litertlm',
        prompt: transcript,
        grammar_triggers: [] as string[],
      };
    },

    /**
     * Benchmark screen entry point. llama.rn's bench() times pp/tg with its own
     * kernels; here the closest honest equivalent is: flush the conversation,
     * feed a synthetic prompt of ~pp tokens, and time the first token (prefill)
     * against the rest of the decode.
     */
    async bench(pp = 256, tg = 64, pl = 0, nr = 1) {
      const words = Math.max(8, Math.ceil(pp / 0.75));
      const filler = new Array(words).fill('token').join(' ');
      await native!.reset();

      const run = async () => {
        const started = Date.now();
        let first = 0;
        return await new Promise<{pp: number; tg: number}>((resolve, reject) => {
          const subs: EmitterSub[] = [];
          const cleanup = () => subs.forEach(s => s.remove());
          let tokens = 0;

          subs.push(
            DeviceEventEmitter.addListener('LiteRtToken', () => {
              tokens += 1;
              if (tokens === 1) {
                first = Date.now() - started;
              }
            }),
          );
          subs.push(
            DeviceEventEmitter.addListener('LiteRtTiming', (event: any) => {
              first = Number(event?.firstTokenMs) || first;
              const total = Number(event?.totalMs) || Date.now() - started;
              cleanup();
              const decodeMs = Math.max(1, total - first);
              resolve({
                pp: first > 0 ? (pp * 1000) / first : 0,
                tg: tokens > 0 ? (tokens * 1000) / decodeMs : 0,
              });
            }),
          );
          subs.push(
            DeviceEventEmitter.addListener('LiteRtError', (event: any) => {
              cleanup();
              reject(new Error(event?.payload ?? 'bench failed'));
            }),
          );

          native!
            .generate({
              system: '',
              messages: [{role: 'user', text: filler, images: []}],
              sampler: {topK: 1, topP: 1, temperature: 0, seed: 0},
              maxTokens: tg,
            })
            .catch((error: unknown) => {
              cleanup();
              reject(error);
            });
        });
      };

      const runs: Array<{pp: number; tg: number}> = [];
      for (let i = 0; i < Math.max(1, nr); i += 1) {
        runs.push(await run());
        await native!.reset();
      }

      const avg = (pick: (r: {pp: number; tg: number}) => number) =>
        runs.reduce((sum, r) => sum + pick(r), 0) / runs.length;

      return {
        pp,
        tg,
        pl,
        nr,
        speedPp: avg(r => r.pp),
        speedTg: avg(r => r.tg),
        speedPpStd: 0,
        speedTgStd: 0,
      };
    },

    async isMultimodalEnabled(): Promise<boolean> {
      return info.vision;
    },

    async initMultimodal(): Promise<boolean> {
      // Vision weights live inside the .litertlm file, so there is nothing to
      // load here. Report what the engine actually came up with.
      return info.vision;
    },

    async releaseMultimodal(): Promise<void> {
      return;
    },

    async release(): Promise<void> {
      if (released) {
        return;
      }
      released = true;
      await native!.unload();
    },
  };

  return context as unknown as LlamaContext;
}