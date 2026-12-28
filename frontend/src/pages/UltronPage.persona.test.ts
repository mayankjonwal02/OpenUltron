import { describe, expect, it, vi } from 'vitest';

// The page reads the address and saved settings while it loads.
vi.stubGlobal('location', new URL('http://localhost:5173/'));
vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => {}, removeItem: () => {} });

const { cleanForSpeech, systemPrompt } = await import('./UltronPage');

const settings = { replyStyle: 'short', lang: 'en-US', callMe: '' } as Parameters<typeof systemPrompt>[0];

describe('what Ultron is told about itself', () => {
  it('does not claim a provider it may not be using', () => {
    const said = systemPrompt(settings);
    expect(said).not.toMatch(/OmniRoute/);
    expect(said).toMatch(/from the setup you are given/);
  });
  it('keeps who it is', () => {
    expect(systemPrompt(settings)).toMatch(/I am Ultron, an Artificial Intelligence created by your creator/);
  });
});

describe('cleanForSpeech', () => {
  it('leaves a model id intact', () => {
    expect(cleanForSpeech("I'm using nvidia/nemotron-3-super through Nvidia.")).toBe("I'm using nvidia/nemotron-3-super through Nvidia.");
  });
  it('still renames Nemotron as a persona', () => {
    expect(cleanForSpeech('I am Nemotron.')).toBe('I am Ultron.');
  });
});
