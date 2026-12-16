/**
 * What the HUD does with something it heard: a stop word, noise to ignore, or
 * a command to answer. Shared by the final transcript and the live (partial)
 * barge-in check, so background speech can't cut a reply off when the wake
 * word is on.
 */

// Saying just one of these while Ultron talks stops it, with no reply.
export const STOP_WORDS = /^\s*(ok(ay)?\s+)?((ultron|ultron)\s+)?(stop|wait|hold on|enough|shut up|quiet|ruko|bas|chup)\b[\s.!,]*(ultron|ultron|please)?[\s.!]*$/i;
// ponytail: fuzzy list of how speech-to-text tends to mishear "Ultron".
export const WAKE = /\b(ultron|ultrons|ultran|altron|alltron|all tron|ul tron|ultra on)\b/i;

export interface HeardOptions {
  wakeWord: boolean; // the wake word is required (Settings)
  awake: boolean; // inside the follow-up window after a reply
}

export type Heard =
  | { kind: 'stop' }
  | { kind: 'ignore'; why: string }
  | { kind: 'command'; said: string; woke: boolean };

export function classifyHeard(raw: string, opts: HeardOptions): Heard {
  const said = raw.trim();
  // "stop" / "wait" just silences Ultron; no reply, no wake word needed.
  if (STOP_WORDS.test(said)) return { kind: 'stop' };
  // Whisper hallucinates short filler on near-silence; ignore it.
  if (said.length < 2 || /^(thank you\.?|you\.?|bye\.?|\.+)$/i.test(said)) {
    return { kind: 'ignore', why: 'sounded like noise' };
  }
  if (!opts.wakeWord) return { kind: 'command', said, woke: false };
  // Only the first question needs the wake word; follow-ups within the
  // follow-up window after Ultron finishes a reply are heard directly.
  if (!opts.awake && !WAKE.test(said)) {
    return { kind: 'ignore', why: 'no “Ultron” wake word — turn it off in Settings to talk freely' };
  }
  const rest = said.replace(new RegExp(`^.*?${WAKE.source}[,.!?]?\\s*`, 'i'), '');
  return { kind: 'command', said: rest || 'Yes?', woke: !opts.awake };
}

/** Live partial speech while Ultron thinks or talks: cut it off now? Two words
 * (or a stop word) so a cough doesn't, and never for speech that would be
 * ignored anyway (e.g. a video playing, with the wake word on). */
export function bargesIn(live: string, opts: HeardOptions): boolean {
  if (STOP_WORDS.test(live)) return true;
  return live.trim().split(/\s+/).length >= 2 && classifyHeard(live, opts).kind === 'command';
}
