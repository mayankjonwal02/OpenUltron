import { describe, expect, it } from 'vitest';
import { bargesIn, classifyHeard } from './heard';

const free = { wakeWord: false, awake: false };
const asleep = { wakeWord: true, awake: false };
const awake = { wakeWord: true, awake: true };

describe('classifyHeard', () => {
  it('ignores Whisper filler on near-silence', () => {
    expect(classifyHeard('you.', free)).toEqual({ kind: 'ignore', why: 'sounded like noise' });
  });

  it('ignores speech without the wake word when asleep', () => {
    expect(classifyHeard('play the next video', asleep).kind).toBe('ignore');
  });

  it('treats a stop word as stop, even without the wake word', () => {
    expect(classifyHeard('stop', asleep)).toEqual({ kind: 'stop' });
    expect(classifyHeard('ultron wait', free)).toEqual({ kind: 'stop' });
  });

  it('strips the wake word and marks the wake-up', () => {
    expect(classifyHeard('ultron open notepad', asleep)).toEqual({ kind: 'command', said: 'open notepad', woke: true });
  });

  it('hears follow-ups without the wake word while awake', () => {
    expect(classifyHeard('and the weather', awake)).toEqual({ kind: 'command', said: 'and the weather', woke: false });
  });

  it('answers a bare wake word with a prompt', () => {
    expect(classifyHeard('Ultron.', asleep)).toEqual({ kind: 'command', said: 'Yes?', woke: true });
  });
});

describe('bargesIn (live partial speech while Ultron thinks or talks)', () => {
  it('lets background speech without the wake word go on', () => {
    expect(bargesIn('and now the weather in', asleep)).toBe(false);
  });

  it('stops on a stop word or a wake-word command', () => {
    expect(bargesIn('stop', asleep)).toBe(true);
    expect(bargesIn('ultron open', asleep)).toBe(true);
  });

  it('keeps the two-word rule when talking freely', () => {
    expect(bargesIn('turn it', free)).toBe(true);
    expect(bargesIn('hey', free)).toBe(false);
  });
});
