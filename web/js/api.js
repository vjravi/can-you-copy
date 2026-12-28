export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(method, path, body) {
  const options = { method, headers: {} };
  if (body instanceof FormData) options.body = body;
  else if (body !== undefined) {
    options.headers['Content-Type'] = 'application/json';
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError('Cannot reach the app. Check that it is still running.', 0);
  }
  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof data?.detail === 'string' ? data.detail : `The app returned an error (${response.status}).`;
    throw new ApiError(detail, response.status);
  }
  return data;
}

const q = encodeURIComponent;

export const api = {
  system: () => request('GET', '/api/system'),
  characters: () => request('GET', '/api/characters'),
  createCharacter: (body) => request('POST', '/api/characters', body),
  updateCharacter: (id, body) => request('PATCH', `/api/characters/${q(id)}`, body),
  deleteCharacter: (id) => request('DELETE', `/api/characters/${q(id)}`),
  prompts: (language, characterId, shown = []) => request('GET', `/api/prompts?language=${q(language)}&character_id=${q(characterId)}${shown.map((x) => `&shown=${q(x)}`).join('')}`),
  sets: (characterId) => request('GET', `/api/sets?character_id=${q(characterId)}`),
  set: (id) => request('GET', `/api/sets/${q(id)}`),
  createSet: (body) => request('POST', '/api/sets', body),
  deleteSet: (id) => request('DELETE', `/api/sets/${q(id)}`),
  addClip: (setId, audio, filename, transcript, position) => {
    const form = new FormData();
    form.append('audio', audio, filename);
    form.append('transcript', transcript);
    form.append('position', String(position));
    return request('POST', `/api/sets/${q(setId)}/clips`, form);
  },
  updateClip: (id, transcript) => request('PATCH', `/api/clips/${q(id)}`, { transcript }),
  clipPeaks: (id, n) => request('GET', `/api/clips/${q(id)}/peaks?n=${n}`),
  clipAudio: (id) => `/api/clips/${q(id)}/audio`,
  models: (language) => request('GET', `/api/models?language=${q(language)}`),
  refreshInfo: () => request('GET', '/api/models/refresh'),
  refresh: (sort, limit) => request('POST', '/api/models/refresh', { sort, limit }),
  addModel: (id, task) => request('POST', '/api/models', { id, task }),
  removeModel: (id) => request('DELETE', `/api/models?id=${q(id)}`),
  createRun: (body) => request('POST', '/api/runs', body),
  runs: () => request('GET', '/api/runs'),
  run: (id) => request('GET', `/api/runs/${q(id)}`),
  deleteRun: (id) => request('DELETE', `/api/runs/${q(id)}`),
  cancelRun: (id) => request('POST', `/api/runs/${q(id)}/cancel`),
  clones: (runId) => request('GET', `/api/runs/${q(runId)}/clones`),
  rate: (cloneId, rating) => request('PUT', `/api/clones/${q(cloneId)}/rating`, rating),
  reveal: (runId) => request('POST', `/api/runs/${q(runId)}/reveal`),
  clonePeaks: (id, n) => request('GET', `/api/clones/${q(id)}/peaks?n=${n}`),
  exportUrl: (runId, kind) => `/api/runs/${q(runId)}/export.${kind}`,
};
