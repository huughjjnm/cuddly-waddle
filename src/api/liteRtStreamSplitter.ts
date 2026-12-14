/**
 * Splits a LiteRT-LM text stream into "visible answer" and "thinking".
 *
 * Gemma 3/4 with thinking on emit a thought channel:
 *
 *   <|channel>thought
 *   ...private reasoning...
 *   <channel|>...real answer...
 *
 * llama.rn normally does this inside llama.cpp (`reasoning_format: 'auto'`).
 * On the LiteRT path we are the ones holding the stream, so we do it here.
 *
 * The splitter is chunk-safe: markers can arrive split across deltas, so a
 * small tail is held back until it can be proven not to be a marker prefix.
 */

const THINK_OPEN = '<|channel>thought';
const THINK_CLOSE = '<channel|>';

const MARKERS = [THINK_OPEN, THINK_CLOSE];

/** Longest suffix of `text` that could still become a marker. */
function pendingMarkerSuffix(text: string): string {
  const max = Math.min(THINK_OPEN.length - 1, text.length);
  for (let size = max; size > 0; size -= 1) {
    const tail = text.slice(text.length - size);
    if (MARKERS.some(marker => marker.startsWith(tail))) {
      return tail;
    }
  }
  return '';
}

export type SplitChunk = {content?: string; reasoning?: string};

export class ReasoningSplitter {
  private state: 'answer' | 'reasoning' = 'answer';
  private held = '';
  private reasoningStarted = false;

  /** Feed a raw delta, get back what should be shown where. */
  push(delta: string): SplitChunk[] {
    const chunks: SplitChunk[] = [];
    let buffer = this.held + delta;
    this.held = '';

    while (buffer.length > 0) {
      if (this.state === 'answer') {
        const at = buffer.indexOf(THINK_OPEN);
        if (at === 0) {
          this.state = 'reasoning';
          buffer = buffer.slice(THINK_OPEN.length);
          // swallow the newline that follows the opening marker
          if (buffer.startsWith('\n')) {
            buffer = buffer.slice(1);
          }
          continue;
        }
        if (at > 0) {
          chunks.push({content: buffer.slice(0, at)});
          buffer = buffer.slice(at);
          continue;
        }
        const keep = pendingMarkerSuffix(buffer);
        const emit = keep ? buffer.slice(0, buffer.length - keep.length) : buffer;
        if (emit) {
          chunks.push({content: emit});
        }
        this.held = keep;
        buffer = '';
        continue;
      }

      // state === 'reasoning'
      if (!this.reasoningStarted && buffer.startsWith('\n')) {
        buffer = buffer.slice(1);
        if (!buffer) {
          break;
        }
      }
      const at = buffer.indexOf(THINK_CLOSE);
      if (at === 0) {
        this.state = 'answer';
        buffer = buffer.slice(THINK_CLOSE.length);
        continue;
      }
      if (at > 0) {
        chunks.push({reasoning: buffer.slice(0, at)});
        this.reasoningStarted = true;
        buffer = buffer.slice(at);
        continue;
      }
      const keep = pendingMarkerSuffix(buffer);
      const emit = keep ? buffer.slice(0, buffer.length - keep.length) : buffer;
      if (emit) {
        this.reasoningStarted = true;
        chunks.push({reasoning: emit});
      }
      this.held = keep;
      buffer = '';
    }

    return chunks.filter(chunk => {
      const value = chunk.reasoning ?? chunk.content ?? '';
      return value.length > 0;
    });
  }

  /** Flush whatever is still held back (end of generation). */
  flush(): SplitChunk[] {
    const rest = this.held;
    this.held = '';
    if (!rest) {
      return [];
    }
    return [this.state === 'reasoning' ? {reasoning: rest} : {content: rest}];
  }

  get isReasoning(): boolean {
    return this.state === 'reasoning';
  }
}