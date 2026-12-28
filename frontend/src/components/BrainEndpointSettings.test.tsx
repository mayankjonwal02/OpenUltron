import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { BrainEndpointSettings, putEndpoint, type EndpointConfig } from './BrainEndpointSettings';

const saved: EndpointConfig = { enabled: true, base_url: 'http://localhost:1234/v1', model: 'mine', has_key: true, problem: null };
const render = (c: EndpointConfig | null) => renderToStaticMarkup(<BrainEndpointSettings config={c} onSaved={() => undefined} />);

afterEach(() => vi.unstubAllGlobals());

describe('BrainEndpointSettings', () => {
  it('starts empty, with nothing to fetch or save yet', () => {
    const html = render(null);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Fetch models/);
    expect(html).toMatch(/<button[^>]*disabled=""[^>]*>Save and use/);
    expect(html).not.toContain('Remove key');
  });

  it('shows the saved endpoint and that a key exists', () => {
    const html = render(saved);
    expect(html).toContain('value="http://localhost:1234/v1"');
    expect(html).toContain('value="mine"');
    expect(html).toContain('Remove key');
    expect(html).toMatch(/<input[^>]*type="password"[^>]*value=""/);
    expect(html).not.toMatch(/<button[^>]*disabled=""/);
  });

  it("passes on the server's own error message", async () => {
    vi.stubGlobal('localStorage', { getItem: () => null });
    vi.stubGlobal('fetch', async () => new Response('{"detail":"Choose a model first."}', { status: 400 }));
    await expect(putEndpoint({ enabled: true })).rejects.toThrow('Choose a model first.');
  });
});
