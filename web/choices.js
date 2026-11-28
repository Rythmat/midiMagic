// Plain-language labels for the button groups (pure data + helpers; shared by app.js and the tests).

// "Parts to write": one choice per box. The musician's term is in parentheses.
export const PART_GROUPS = [
  { id: "melody", name: "Melody", what: "The tune you would hum", roles: [
    ["lead_melody", "Lead melody", "The main tune"],
    ["counterline", "Counter-melody (counterline)", "A second tune that answers the main one"],
  ] },
  { id: "chords", name: "Chords", what: "The harmony behind the tune", roles: [
    ["chord_bed", "Block chords (chord bed)", "Chords played together on the beat"],
    ["arpeggio", "Arpeggio", "Chords played one note at a time"],
    ["pad", "Pad", "Long, soft chords in the background"],
    ["harmony", "Harmony voice", "A second voice that follows the tune"],
  ] },
  { id: "bass", name: "Bass", what: "The low notes that hold it together", roles: [
    ["bass_line", "Bass line", "Steady bass notes on the chords"],
    ["walking_bass", "Walking bass", "A moving bass line, jazz style"],
  ] },
  { id: "drums", name: "Drums", what: "The beat", roles: [
    ["drums", "Drum kit", "Kick, snare and hi-hats"],
  ] },
  { id: "extras", name: "Extras", what: "Optional colour on top", roles: [
    ["high_texture", "High sparkle (high texture)", "Light, high notes for shine"],
    ["low_texture", "Low rumble (low texture)", "Deep held notes for weight"],
    ["octave_doubles", "Octave double (octave doubles)", "The tune copied an octave up or down"],
  ] },
];

// What "full composition" means in the grouped picker.
export const FULL_COMPOSITION = ["lead_melody", "chord_bed", "bass_line", "drums"];

export const groupOfRole = (role) => (PART_GROUPS.find((g) => g.roles.some(([r]) => r === role)) || {}).id || null;

export const partName = (role) => {
  for (const g of PART_GROUPS) for (const [r, name] of g.roles) if (r === role) return name;
  return role.replace(/_/g, " ");
};

// At most one role per group, in group order; "full_composition" expands to the four core parts.
export function normalizeRoles(roles) {
  const list = (roles || []).includes("full_composition")
    ? [...FULL_COMPOSITION, ...roles.filter((r) => r !== "full_composition")] : [...(roles || [])];
  const picked = {};
  for (const r of list) {
    const g = groupOfRole(r);
    if (g && !(g in picked)) picked[g] = r;
  }
  return PART_GROUPS.map((g) => picked[g.id]).filter(Boolean);
}

// Replace whatever this group had with `role` (null = skip the group).
export function setGroupRole(roles, groupId, role) {
  const group = PART_GROUPS.find((g) => g.id === groupId);
  if (!group) return normalizeRoles(roles);
  const inGroup = new Set(group.roles.map(([r]) => r));
  const rest = normalizeRoles(roles).filter((r) => !inGroup.has(r));
  return normalizeRoles(role && inGroup.has(role) ? [...rest, role] : rest);
}

// "Your file is the …" (MIDI tab).
export const INPUT_ROLE_LABELS = {
  lead: "Melody (lead)", bass: "Bass line", chordal: "Chords (chordal)", highs: "High part (highs)",
  lows: "Low part (lows)", full_mix: "Full song (full mix)",
};

// Hover tooltips for the song forms.
export const FORM_TIPS = {
  "auto": "Let the app pick a form that suits the genre.",
  "verse-chorus": "Verses alternate with a repeated chorus, as in most pop songs.",
  "AABA": "One section played three times with a contrasting bridge (B) before the last; the classic jazz-standard form.",
  "ABA": "A section, a contrasting middle, then the first section again (ternary form).",
  "AABB": "Two sections, each played twice (binary form), common in folk dances.",
  "rondo": "A main theme that keeps coming back between different episodes (ABACA).",
  "strophic": "The same music repeated for every verse, like a hymn or folk song.",
  "through-composed": "New music all the way through, with no repeated sections.",
  "12-bar-blues": "The 12-bar blues chord pattern, played round and round.",
  "head-solo-head": "Jazz form: play the tune (the head), solos over its chords, then the tune again.",
  "build-drop": "Dance-music form: the energy builds up, then the full beat drops in.",
};

// ------------------------------------------------------------------ prompt highlighting
// Finds the words in a prompt that the planner turned into settings, so the UI can colour them.
// Best effort: mood words are only found when the prompt uses the emotion's own name ("sad", "sadness").
const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
// Letter of the flat spelling of a sharp key: A# = Bb.
const FLAT_OF = { C: "D", D: "E", F: "G", G: "A", A: "B" };
// A number in digits or words ("128", "one hundred twenty eight", "thirty-two").
const NUM_WORD = "(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|"
  + "sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\\b";
const NUM = `(?:\\d{1,3}|${NUM_WORD}(?:[\\s-]+(?:and[\\s-]+)?${NUM_WORD})*)`;

// "A#" -> "A#/B♭", so a prompt that said "B flat" still recognises its key. Naturals are unchanged.
export const keyLabel = (key) => (key && key[1] === "#" ? `${key}/${FLAT_OF[key[0]]}♭` : key);

// "~66 BPM (slow: 60–80)" when the tempo came from a word and the user has not changed it; else "66 BPM".
export const tempoLabel = (tempo, planned, range) => (range && Number(tempo) === Number(planned)
  ? `~${tempo} BPM (${range.word}: ${range.low}–${range.high})` : `${tempo} BPM`);

export function promptHighlights(prompt, settings = {}, explanation = []) {
  const found = [];
  const add = (re, cat, keep = () => true) => {
    for (const m of prompt.matchAll(re)) if (m[0].trim() && keep(m)) found.push({ start: m.index, end: m.index + m[0].length, cat });
  };
  if (settings.genre) {
    const src = explanation.map((e) => /^genre .* from "(.+?)"/.exec(e)).find(Boolean);
    add(new RegExp(`\\b${esc(src ? src[1] : settings.genre)}\\b`, "gi"), "genre");
  }
  if (settings.emotion) add(new RegExp(`\\b${esc(settings.emotion)}\\w*`, "gi"), "mood");
  if (settings.key) {
    // The planner names sharps ("A#"), but the prompt may spell the same key as a flat ("Bb", "B flat").
    const letters = [settings.key[0]];
    if (settings.key[1] === "#") letters.push(FLAT_OF[settings.key[0]]);
    // A key letter counts only with an accidental or a mode after it, or after "in" / "key of" (so "A sad…" is not a key).
    const re = new RegExp(`\\b[${letters.join("")}](?:#|♯|♭|b(?![a-ln-z])|[\\s-]?(?:[Ss]harp|[Ff]lat))?(?:\\s+(?:[Mm]ajor|[Mm]inor)|m)?(?![\\w#])`, "g");
    add(re, "key", (m) => m[0].length > 1 || /\b(in|key of)\s+$/i.test(prompt.slice(0, m.index)));
  }
  if (settings.tempo) {
    add(new RegExp(`\\b${NUM}\\s*(?:bpm|beats per minute)\\b`, "gi"), "tempo");
    const word = explanation.map((e) => /^tempo ~\d+ BPM from "(.+?)"/.exec(e)).find(Boolean);  // "slow", "allegro"
    if (word) add(new RegExp(`\\b${esc(word[1])}\\w*`, "gi"), "tempo");                 // "slow" in "slowly"
  }
  if (settings.bars) add(new RegExp(`\\b${NUM}\\s*-?\\s*(?:bars?|measures?)\\b(?!\\s*blues)`, "gi"), "length");  // "12 bar blues" is a form
  if (settings.form) add(new RegExp(`\\b${esc(settings.form)}\\b`, "gi"), "form");
  for (const inst of String(settings.instrumentation || "").split(/\s*,\s*/).filter(Boolean)) {
    add(new RegExp(`\\b${esc(inst)}\\w*`, "gi"), "instruments");
  }
  found.sort((a, b) => a.start - b.start || b.end - a.end);
  const out = [];
  for (const h of found) if (!out.length || h.start >= out[out.length - 1].end) out.push(h);
  return out;
}

// The prompt split into plain and highlighted pieces, in order.
export function promptSegments(prompt, highlights) {
  const segs = [];
  let at = 0;
  for (const h of highlights) {
    if (h.start > at) segs.push({ text: prompt.slice(at, h.start), cat: null });
    segs.push({ text: prompt.slice(h.start, h.end), cat: h.cat });
    at = h.end;
  }
  if (at < prompt.length) segs.push({ text: prompt.slice(at), cat: null });
  return segs;
}
