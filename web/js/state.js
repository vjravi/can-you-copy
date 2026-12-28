import { api } from './api.js';

function load(key, fallback) {
  try {
    return JSON.parse(localStorage.getItem(`cyc.${key}`)) ?? fallback;
  } catch {
    return fallback;
  }
}

export function save(key, value) {
  try {
    localStorage.setItem(`cyc.${key}`, JSON.stringify(value));
  } catch {
    // Storage can be blocked. The app still works, it just forgets on reload.
  }
}

export const state = {
  system: null,
  characters: [],
  characterId: load('character', null),
  language: load('language', 'en'),
  tab: load('tab', 'record'),
  drafts: load('drafts', {}), // "character:language" -> id of the set being recorded
  picks: load('picks', {}), // "character:language" -> {set, sentences} to read for that draft
  setId: null, // the set chosen for the next run
  setOrigin: null, // "record" or "upload"
  selection: {}, // language -> Set of model ids
  detect: false,
  latest: null, // {id, asr, tts} of the run that the Results menu points to
};

export const character = () => state.characters.find((c) => c.id === state.characterId) || null;

export const languageName = (code) => state.system?.languages.find((l) => l.code === code)?.name || code;

export function choose(key, value) {
  state[key] = value;
  save(key === 'characterId' ? 'character' : key, value);
}

export async function loadCharacters() {
  state.characters = await api.characters();
  if (!character()) choose('characterId', state.characters[0]?.id ?? null);
}

export function setDraft(key, setId) {
  if (setId) state.drafts[key] = setId;
  else delete state.drafts[key];
  save('drafts', state.drafts);
}

/** Sentences without a recording yet are forgotten on reload, so a new visit shows new ones. */
export function setPick(key, pick) {
  if (pick) state.picks[key] = pick;
  else delete state.picks[key];
  save('picks', Object.fromEntries(Object.entries(state.picks).filter(([, p]) => p.set)));
}

export function noteRun(run) {
  state.latest = {
    id: run.id,
    asr: run.jobs.some((j) => j.task === 'asr'),
    tts: run.clone_count > 0,
    active: isActive(run.status),
  };
}

export const isActive = (status) => status === 'queued' || status === 'running';
