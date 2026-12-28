import { useState } from 'react';
import { authHeaders } from '../lib/api';
import { hub } from '../lib/phone';

/** The saved custom endpoint, as the server reports it (never the key itself). */
export type EndpointConfig = {
  enabled: boolean;
  base_url: string;
  model: string;
  has_key: boolean;
  problem: string | null; // set while the endpoint is failing and Ollama answers
};

async function call<T>(path: string, method = 'GET', body?: object): Promise<T> {
  const r = await fetch(hub() + path, {
    method,
    headers: authHeaders(body ? { 'Content-Type': 'application/json' } : {}),
    body: body && JSON.stringify(body),
  });
  const data = await r.json().catch(() => null);
  if (!r.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `Ultron's server answered ${r.status}.`);
  return data as T;
}

export const getEndpoint = () => call<EndpointConfig>('/v1/ultron/endpoint');
export const putEndpoint = (patch: object) => call<EndpointConfig>('/v1/ultron/endpoint', 'PUT', patch);

/** URL, optional key, "Fetch models" and the model choice. Nothing changes until "Save and use". */
export function BrainEndpointSettings({ config, onSaved }: { config: EndpointConfig | null; onSaved: (c: EndpointConfig, use: boolean) => void }) {
  const [url, setUrl] = useState(config?.base_url ?? '');
  const [key, setKey] = useState('');
  const [model, setModel] = useState(config?.model ?? '');
  const [models, setModels] = useState<string[]>([]);
  const [busy, setBusy] = useState<'fetch' | 'save' | null>(null);
  const [note, setNote] = useState<{ text: string; bad?: boolean } | null>(null);

  const keySaved = !!config?.has_key && url.trim() === config.base_url;
  // Left out when blank: the server then keeps the saved key, for its own URL only.
  const typedKey = key.trim() ? { api_key: key.trim() } : {};

  const run = async (what: 'fetch' | 'save', job: () => Promise<string>) => {
    setBusy(what);
    setNote(null);
    try {
      setNote({ text: await job() });
    } catch (e) {
      setNote({ text: (e as Error).message, bad: true });
    } finally {
      setBusy(null);
    }
  };

  const changeUrl = (v: string) => {
    setUrl(v);
    setModels([]); // they belonged to the old address
  };

  const fetchModels = () =>
    run('fetch', async () => {
      setModels([]);
      const d = await call<{ base_url: string; models: string[] }>('/v1/ultron/endpoint/models', 'POST', { base_url: url, ...typedKey });
      setUrl(d.base_url);
      setModels(d.models);
      setModel((m) => (d.models.includes(m) ? m : ''));
      return `${d.models.length} model${d.models.length === 1 ? '' : 's'} found. Choose one below.`;
    });

  const store = (patch: { enabled?: true; [k: string]: unknown }, done: string) =>
    run('save', async () => {
      const c = await putEndpoint(patch);
      setUrl(c.base_url);
      setKey('');
      onSaved(c, !!patch.enabled); // removing the key alone must not switch brains
      return done;
    });

  return (
    <fieldset className="jv-endpoint" disabled={busy !== null}>
      <legend>Custom endpoint</legend>
      <label>
        Endpoint URL
        <input type="url" value={url} onChange={(e) => changeUrl(e.target.value)} placeholder="http://localhost:1234/v1" autoComplete="off" spellCheck={false} />
      </label>
      <label>
        API key (optional)
        <input type="password" value={key} onChange={(e) => setKey(e.target.value)} placeholder={keySaved ? 'Saved. Type to replace it' : 'Only if the endpoint needs one'} autoComplete="new-password" />
      </label>
      {keySaved && (
        <button type="button" className="jv-reset" onClick={() => store({ api_key: '' }, 'Key removed.')}>
          Remove key
        </button>
      )}
      <button type="button" className="jv-reset" onClick={fetchModels} disabled={!url.trim()}>
        {busy === 'fetch' ? 'Fetching…' : 'Fetch models'}
      </button>
      <label>
        Model
        {models.length > 0 ? (
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            <option value="" disabled>Choose a model</option>
            {models.map((m) => <option key={m} value={m}>{m}</option>)}
          </select>
        ) : (
          <input type="text" value={model} onChange={(e) => setModel(e.target.value)} placeholder="Fetch models, or type a name" autoComplete="off" spellCheck={false} />
        )}
      </label>
      <button
        type="button"
        className="jv-reset jv-primary"
        disabled={!url.trim() || !model.trim()}
        onClick={() => store({ enabled: true, base_url: url, model, ...typedKey }, `Saved on this PC. Ultron now uses ${model.trim()}.`)}
      >
        {busy === 'save' ? 'Saving…' : 'Save and use'}
      </button>
      <p className={`jv-hint ${note?.bad ? 'jv-bad' : ''}`} role={note?.bad ? 'alert' : 'status'}>
        {note?.text ?? 'Your messages, and any email or web results they need, go to this endpoint. If it fails, Ultron tells you and uses local Ollama.'}
      </p>
    </fieldset>
  );
}
