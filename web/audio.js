// In-browser playback of a candidate with real General MIDI instrument samples.
//
// Pitched tracks use the FluidR3 GM soundfont (fetched by soundfont-player, loaded from a CDN in index.html), so each
// track sounds like the instrument its MIDI program names. Drums are synthesized (that soundfont has no drum kit).
// If the samples can't be loaded (offline, CDN blocked) playback falls back to a simple oscillator synth.
//
// Timing: every note's start time is fixed up front from its beat and the piece's single tempo, then a lookahead
// scheduler hands the notes to the audio clock a second or so at a time. Building the whole piece's audio graph at
// once took longer than the start-up delay, and the notes that missed their time were played late, all bunched
// together. A note that is late anyway (the page froze for a moment) joins mid-note on the beat, or is skipped.
//
// Level: each track's notes are scaled by its polyphony and the mix by the track count, then everything goes through
// a limiter and a soft clipper, so a dense passage gets slightly quieter instead of clipping.

// General MIDI program number -> soundfont instrument name (MIDI.js naming).
export const GM_INSTRUMENTS = [
  "acoustic_grand_piano", "bright_acoustic_piano", "electric_grand_piano", "honkytonk_piano", "electric_piano_1",
  "electric_piano_2", "harpsichord", "clavinet", "celesta", "glockenspiel", "music_box", "vibraphone", "marimba",
  "xylophone", "tubular_bells", "dulcimer", "drawbar_organ", "percussive_organ", "rock_organ", "church_organ",
  "reed_organ", "accordion", "harmonica", "tango_accordion", "acoustic_guitar_nylon", "acoustic_guitar_steel",
  "electric_guitar_jazz", "electric_guitar_clean", "electric_guitar_muted", "overdriven_guitar", "distortion_guitar",
  "guitar_harmonics", "acoustic_bass", "electric_bass_finger", "electric_bass_pick", "fretless_bass", "slap_bass_1",
  "slap_bass_2", "synth_bass_1", "synth_bass_2", "violin", "viola", "cello", "contrabass", "tremolo_strings",
  "pizzicato_strings", "orchestral_harp", "timpani", "string_ensemble_1", "string_ensemble_2", "synth_strings_1",
  "synth_strings_2", "choir_aahs", "voice_oohs", "synth_choir", "orchestra_hit", "trumpet", "trombone", "tuba",
  "muted_trumpet", "french_horn", "brass_section", "synth_brass_1", "synth_brass_2", "soprano_sax", "alto_sax",
  "tenor_sax", "baritone_sax", "oboe", "english_horn", "bassoon", "clarinet", "piccolo", "flute", "recorder",
  "pan_flute", "blown_bottle", "shakuhachi", "whistle", "ocarina", "lead_1_square", "lead_2_sawtooth",
  "lead_3_calliope", "lead_4_chiff", "lead_5_charang", "lead_6_voice", "lead_7_fifths", "lead_8_bass__lead",
  "pad_1_new_age", "pad_2_warm", "pad_3_polysynth", "pad_4_choir", "pad_5_bowed", "pad_6_metallic", "pad_7_halo",
  "pad_8_sweep", "fx_1_rain", "fx_2_soundtrack", "fx_3_crystal", "fx_4_atmosphere", "fx_5_brightness",
  "fx_6_goblins", "fx_7_echoes", "fx_8_scifi", "sitar", "banjo", "shamisen", "koto", "kalimba", "bagpipe", "fiddle",
  "shanai", "tinkle_bell", "agogo", "steel_drums", "woodblock", "taiko_drum", "melodic_tom", "synth_drum",
  "reverse_cymbal", "guitar_fret_noise", "breath_noise", "seashore", "bird_tweet", "telephone_ring", "helicopter",
  "applause", "gunshot",
];
const SOUNDFONT = "FluidR3_GM";

// Scheduling (seconds unless noted).
const START_DELAY = 0.2;           // from pressing Play to the first note
const LOOKAHEAD = 1.5;             // music handed to the audio clock ahead of time
const LOOKAHEAD_HIDDEN = 6;        // background tabs run timers about once a second, so look further ahead there
const TICK_MS = 100;               // how often the scheduler tops up
const LATE_OK = 0.025;             // a note at most this late just starts now; a later one joins mid-note
const MIN_NOTE = 0.05;
const MAX_NOTE = 8;
const ATTACK = 0.004;              // only to avoid a click; the samples have their own attack
const RELEASE = 0.2;               // fade after note-off
const FADE_OUT = 0.04;             // fade when playback is stopped

// Levels (linear gain).
const MIX_LEVEL = 1.1;             // the mix level for a single track; n tracks get MIX_LEVEL / sqrt(n)
const DRUM_LEVEL = 0.8;            // synthesized drums relative to sampled notes
const SYNTH_LEVEL = 0.3;           // fallback triangle synth relative to sampled notes

let ctx = null;
let master = null;                 // every playback feeds this; it goes through a limiter and a soft clipper
let noise = null;                  // shared white-noise buffer for drums
const banks = new Map();           // instrument name -> Promise<{keys, buffers}>
let current = null;                // the playback in progress: {ac, bus, voices, timer, endTimer}

function audio() {
  if (!ctx) {
    const AC = window.AudioContext || window.webkitAudioContext;
    // "playback" asks for a larger output buffer: no live input to keep up with, and fewer dropouts (crackles).
    try { ctx = new AC({ latencyHint: "playback" }); } catch (_) { ctx = new AC(); }
    master = ctx.createGain();
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -6;
    limiter.knee.value = 0;
    limiter.ratio.value = 20;
    limiter.attack.value = 0.002;
    limiter.release.value = 0.25;
    const clipper = ctx.createWaveShaper();
    clipper.curve = softClipCurve();
    master.connect(limiter);
    limiter.connect(clipper);
    clipper.connect(ctx.destination);
  }
  if (ctx.state === "suspended") ctx.resume();
  return ctx;
}

// Identity up to 0.8, then a smooth bend that never reaches full scale: a peak the limiter lets through is rounded
// off instead of hitting the hard 0 dBFS wall.
export function softClipCurve(n = 4097) {
  const curve = new Float32Array(n);
  const knee = 0.8;
  const room = 0.98 - knee;
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    const a = Math.abs(x);
    curve[i] = a <= knee ? x : Math.sign(x) * (knee + room * Math.tanh((a - knee) / room));
  }
  return curve;
}

export const velocityGain = (v) => 0.15 + 0.85 * Math.pow(Math.min(127, Math.max(0, v)) / 127, 1.5);

// Average number of a track's notes sounding when each of its notes starts: 1 for a melody, 3-4 for block chords.
export function meanPolyphony(notes) {
  if (!notes.length) return 1;
  const starts = notes.map((n) => n[0]).sort((a, b) => a - b);
  const ends = notes.map((n) => n[0] + Math.max(0, n[1])).sort((a, b) => a - b);
  let total = 0;
  let begun = 0;
  let ended = 0;
  for (const s of starts) {
    while (begun < starts.length && starts[begun] <= s) begun += 1;
    while (ended < ends.length && ends[ended] <= s) ended += 1;
    total += begun - ended;
  }
  return Math.max(1, total / notes.length);
}

/**
 * The notes of a candidate as one time-sorted list, at a single constant tempo (no audio, so it is unit-tested).
 * Each event: {time, dur} in seconds from the first beat, pitch, gain, drum, program.
 */
export function planPlayback(candidate, bpm, mutedIds = new Set()) {
  const tempo = Number(bpm) > 0 && Number.isFinite(Number(bpm)) ? Number(bpm) : 120;
  const spb = 60 / tempo;
  const tracks = (candidate.tracks || []).filter((t) => !mutedIds.has(t.track_id) && t.notes && t.notes.length);
  const events = [];
  let end = 0;
  for (const t of tracks) {
    const level = t.is_drum ? DRUM_LEVEL : 1 / Math.sqrt(meanPolyphony(t.notes));
    for (const [s, d, p, v] of t.notes) {
      const time = s * spb;
      const dur = Math.min(MAX_NOTE, Math.max(MIN_NOTE, d * spb));
      events.push({ time, dur, pitch: p, gain: velocityGain(v) * level, drum: !!t.is_drum, program: t.program });
      end = Math.max(end, time + dur);
    }
  }
  events.sort((a, b) => a.time - b.time);
  const programs = [...new Set(tracks.filter((t) => !t.is_drum).map((t) => t.program))];
  return { tempo, spb, events, end, programs, mix: MIX_LEVEL / Math.sqrt(Math.max(1, tracks.length)) };
}

const samplesAvailable = () => typeof window !== "undefined" && !!window.Soundfont;

// The decoded samples of one instrument. soundfont-player (pinned to 0.12.0 in index.html) keys them by MIDI number.
// Notes are played straight from these buffers: two audio nodes per note instead of the ~10 of its own player.
function loadBank(program) {
  const name = GM_INSTRUMENTS[program] || GM_INSTRUMENTS[0];
  if (!banks.has(name)) {
    const p = window.Soundfont.instrument(audio(), name, { soundfont: SOUNDFONT, format: "mp3", destination: master })
      .then((inst) => {
        const buffers = inst.buffers || {};
        const keys = Object.keys(buffers).map(Number).filter((k) => Number.isFinite(k) && buffers[k])
          .sort((a, b) => a - b);
        if (!keys.length) throw new Error(`no samples for ${name}`);
        return { keys, buffers };
      });
    p.catch(() => banks.delete(name));                 // let a later play retry
    banks.set(name, p);
  }
  return banks.get(name);
}

function sampleFor(bank, pitch) {
  let key = pitch;
  if (!bank.buffers[key]) {
    key = bank.keys.reduce((best, k) => (Math.abs(k - pitch) < Math.abs(best - pitch) ? k : best), bank.keys[0]);
  }
  return { buffer: bank.buffers[key], rate: Math.pow(2, (pitch - key) / 12) };
}

export function stopPlayback() {
  const s = current;
  current = null;
  if (!s) return;
  clearTimeout(s.timer);
  clearTimeout(s.endTimer);
  if (!s.bus) return;                                  // stopped while its samples were still loading
  const now = s.ac.currentTime;
  const g = s.bus.gain;
  g.cancelScheduledValues(now);
  g.setValueAtTime(g.value, now);
  g.linearRampToValueAtTime(0, now + FADE_OUT);        // fade rather than cut mid-waveform, which clicks
  for (const v of s.voices) { try { v.stop(now + FADE_OUT); } catch (_) { /* already stopped */ } }
  setTimeout(() => s.bus.disconnect(), (FADE_OUT + 0.25) * 1000);
}

/**
 * Play a candidate ({tracks: [{program, is_drum, notes: [[startBeat, durBeats, pitch, velocity]]}]}) at one tempo.
 * onStatus(text) reports loading/playing/finished; resolves once playback has started.
 */
export async function play(candidate, bpm, { mutedIds = new Set(), onStatus = () => {} } = {}) {
  stopPlayback();
  const ac = audio();                                  // created/resumed inside the click, as autoplay rules require
  const s = { ac, bus: null, voices: new Set(), timer: null, endTimer: null };
  current = s;
  const plan = planPlayback(candidate, bpm, mutedIds);
  const byProgram = new Map();
  let sampled = false;
  if (samplesAvailable()) {
    onStatus("Loading instrument sounds…");
    try {
      const loaded = await Promise.all(plan.programs.map(loadBank));
      plan.programs.forEach((p, i) => byProgram.set(p, loaded[i]));
      sampled = true;
    } catch (_) {
      onStatus("Couldn't load instrument sounds, using the simple synth.");
    }
  }
  if (current !== s) return;                           // stopped (or restarted) while samples were loading

  s.bus = ac.createGain();
  s.bus.gain.value = plan.mix;
  s.bus.connect(master);
  const t0 = ac.currentTime + START_DELAY;
  let next = 0;
  const pump = () => {
    if (current !== s) return;
    const now = ac.currentTime;
    const hidden = typeof document !== "undefined" && document.hidden;
    const horizon = now + (hidden ? LOOKAHEAD_HIDDEN : LOOKAHEAD);
    while (next < plan.events.length && t0 + plan.events[next].time < horizon) {
      const e = plan.events[next++];
      scheduleNote(s, e, t0 + e.time, now, sampled ? byProgram.get(e.program) : null);
    }
    if (next < plan.events.length) {
      s.timer = setTimeout(pump, TICK_MS);
    } else {
      s.endTimer = setTimeout(() => {
        if (current !== s) return;
        current = null;
        s.bus.disconnect();
        onStatus("");
      }, (t0 + plan.end + RELEASE + 0.3 - ac.currentTime) * 1000);
    }
  };
  onStatus(sampled ? "Playing (sampled instruments)" : "Playing (simple synth)");
  pump();
}

// Start one note at `when` (its exact place in the tempo grid). If that has already passed by more than LATE_OK,
// a pitched note joins mid-note so it still ends on time and a drum hit is dropped; nothing is ever shifted later.
function scheduleNote(s, e, when, now, bank) {
  let start = when;
  let offset = 0;
  if (when < now) {
    const late = now - when;
    if (late > LATE_OK) {
      if (e.drum || e.dur - late < MIN_NOTE) return;
      offset = late;
    }
    start = now;
  }
  const dur = e.dur - offset;
  if (e.drum) drumHit(s, e.pitch, e.gain, start);
  else if (bank) sampleNote(s, bank, e, start, offset, dur);
  else synthNote(s, e, start, dur);
}

function track(s, src, ...nodes) {
  s.voices.add(src);
  src.onended = () => {
    s.voices.delete(src);
    src.disconnect();
    for (const n of nodes) n.disconnect();
  };
}

function sampleNote(s, bank, e, start, offset, dur) {
  const { ac } = s;
  const { buffer, rate } = sampleFor(bank, e.pitch);
  const src = ac.createBufferSource();
  src.buffer = buffer;
  src.playbackRate.value = rate;
  const amp = ac.createGain();
  const off = start + dur;
  amp.gain.value = 0;
  amp.gain.setValueAtTime(0, start);
  amp.gain.linearRampToValueAtTime(e.gain, start + ATTACK);
  amp.gain.setValueAtTime(e.gain, off);
  amp.gain.linearRampToValueAtTime(0, off + RELEASE);
  src.connect(amp);
  amp.connect(s.bus);
  src.start(start, offset * rate);
  src.stop(off + RELEASE);
  track(s, src, amp);
}

function envelope(s, start, peak, decay) {
  const g = s.ac.createGain();
  g.gain.value = 0;
  g.gain.setValueAtTime(0, start);
  g.gain.linearRampToValueAtTime(peak, start + 0.005);
  g.gain.exponentialRampToValueAtTime(0.0008, start + decay);
  g.connect(s.bus);
  return g;
}

function synthNote(s, e, start, dur) {
  const osc = s.ac.createOscillator();
  osc.type = "triangle";
  osc.frequency.value = 440 * Math.pow(2, (e.pitch - 69) / 12);
  const env = envelope(s, start, e.gain * SYNTH_LEVEL, dur);
  osc.connect(env);
  osc.start(start);
  osc.stop(start + dur + 0.05);
  track(s, osc, env);
}

function noiseSource(ac) {
  if (!noise) {
    noise = ac.createBuffer(1, ac.sampleRate, ac.sampleRate);
    const data = noise.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
  }
  const src = ac.createBufferSource();
  src.buffer = noise;
  return src;
}

// General MIDI drum map, roughly: kicks, snares/claps, hats and cymbals, everything else as toms/percussion.
function drumHit(s, note, amp, start) {
  const { ac } = s;
  if (note === 35 || note === 36) {                                  // kick: falling sine
    const osc = ac.createOscillator();
    osc.frequency.setValueAtTime(140, start);
    osc.frequency.exponentialRampToValueAtTime(42, start + 0.12);
    const env = envelope(s, start, amp * 0.9, 0.25);
    osc.connect(env);
    osc.start(start); osc.stop(start + 0.3);
    track(s, osc, env);
    return;
  }
  const hat = [42, 44, 46].includes(note);
  const cymbal = [49, 51, 52, 53, 55, 57, 59].includes(note);
  const snare = [37, 38, 39, 40].includes(note);
  if (hat || cymbal || snare) {                                      // filtered noise
    const src = noiseSource(ac);
    const filt = ac.createBiquadFilter();
    filt.type = "highpass";
    filt.frequency.value = snare ? 1200 : 7000;
    const decay = note === 42 || note === 44 ? 0.05 : snare ? 0.16 : 0.45;
    const env = envelope(s, start, amp * (snare ? 0.6 : 0.25), decay);
    src.connect(filt);
    filt.connect(env);
    src.start(start); src.stop(start + decay + 0.05);
    track(s, src, filt, env);
    if (snare) {                                                     // body of the snare
      const body = ac.createOscillator();
      body.frequency.value = 190;
      const benv = envelope(s, start, amp * 0.3, 0.08);
      body.connect(benv);
      body.start(start); body.stop(start + 0.1);
      track(s, body, benv);
    }
    return;
  }
  const osc = ac.createOscillator();                                // toms and other percussion
  const f = 80 + (note - 41) * 18;
  osc.frequency.setValueAtTime(Math.max(60, f), start);
  osc.frequency.exponentialRampToValueAtTime(Math.max(40, f * 0.6), start + 0.18);
  const env = envelope(s, start, amp * 0.5, 0.22);
  osc.connect(env);
  osc.start(start); osc.stop(start + 0.25);
  track(s, osc, env);
}
