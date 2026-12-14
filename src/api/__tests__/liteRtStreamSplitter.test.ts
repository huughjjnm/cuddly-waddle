import {ReasoningSplitter} from '../liteRtStreamSplitter';

const SAMPLE =
  '<|channel>thought\n先看用户问的是天气。\n需要简短回答<channel|>今天晴，25 度。';

function collect(pieces: string[]) {
  const splitter = new ReasoningSplitter();
  let content = '';
  let reasoning = '';
  const feed = (chunks: Array<{content?: string; reasoning?: string}>) => {
    for (const chunk of chunks) {
      content += chunk.content ?? '';
      reasoning += chunk.reasoning ?? '';
    }
  };
  for (const piece of pieces) {
    feed(splitter.push(piece));
  }
  feed(splitter.flush());
  return {content, reasoning};
}

describe('ReasoningSplitter', () => {
  it('separates the thought channel from the answer', () => {
    const {content, reasoning} = collect([SAMPLE]);
    expect(content).toBe('今天晴，25 度。');
    expect(reasoning).toBe('先看用户问的是天气。\n需要简短回答');
  });

  it('is chunk safe down to single characters', () => {
    const {content, reasoning} = collect(SAMPLE.split(''));
    expect(content).toBe('今天晴，25 度。');
    expect(reasoning).toBe('先看用户问的是天气。\n需要简短回答');
  });

  it('passes plain answers through untouched', () => {
    const {content, reasoning} = collect(['没有思考，直接回答。']);
    expect(content).toBe('没有思考，直接回答。');
    expect(reasoning).toBe('');
  });

  it('does not swallow stray angle brackets', () => {
    const {content} = collect(['a<b<channelx']);
    expect(content).toBe('a<b<channelx');
  });
});