"""The 'agentic' layer around the generator: text planner, emotion reader and critic.

Each agent has a deterministic baseline here (keywords, the trained classifier, music rules), so the app works with
no LLM and no API key. The LLM versions (Llama planner/critic, see the proposal) should plug in behind the same
functions and return the same JSON shapes, so the API and the UI don't change:

    plan_from_text(text, genres, emotions)  -> PLAN       (POST /plan-from-text)
    read_emotion(score, root, classifier)   -> EMOTION    (included in POST /analyze-midi as analysis["style"])
    critique(result, candidate_index)       -> CRITIQUE   (GET /generation/{job_id}/critique)

PLAN     {"source", "prompt", "settings": {genre, emotion, key, scale_mode, tempo, bars, form, instrumentation,
          density, generated_roles}, "emotion_scores": [{label, score}], "explanation": [str], "unmatched": [str],
          "tempo_range": null | {"word", "low", "high"}}   (set when the tempo came from a word like "slow")
          Every setting may be null (= leave the form as it is / automatic).
EMOTION  {"source", "emotion": [{label, score}] (top 3), "genre": [{label, score}] (top 3), "reliable", "note"}
          reliable=false means "show it, but do not use it to drive generation"
CRITIQUE {"source", "summary", "notes": [{kind, severity, message, action}]}
          kind: instrumentation | arrangement | transition | progression | emotion | validation
          severity: info | suggestion | warning
          action: null | {"type": "regenerate_track", "track_id", "label"}
                       | {"type": "regenerate_section", "section_index", "label"}
"""
from __future__ import annotations

import re

import numpy as np

from .features import score_features
from .midi_io import Score
from .root import RootAnalysis
from .styles import EMOTION_KEYWORDS, EMOTIONS, GENRE_KEYWORDS, GENRES, INSTRUMENT_WORDS, PRESETS
from .theory import FLAT_NAMES, PITCH_NAMES

# ----------------------------------------------------------------------------- text planner

_EXTRA_EMOTION_WORDS = {
    "happy": ["happy", "joy", "cheer", "sunny", "bright", "uplift", "glad", "summer"],
    "sad": ["sad", "melanch", "gloom", "heartbreak", "lonely", "cry", "tears", "grief", "rain", "blue mood",
            "died", "funeral", "mourn", "loss", "miss you", "goodbye"],   # not "death": death metal isn't sad
    "exciting": ["excit", "upbeat", "energetic", "hype", "party", "intense", "driving", "adrenaline"],
    "angry": ["angry", "aggress", "rage", "fury", "furious", "heavy"],
    "fear": ["fear", "scary", "dark", "tense", "anxious", "horror", "creepy", "eerie", "suspense"],
    "quiet": ["quiet", "calm", "peace", "still", "soft", "meditat", "sleep", "hush", "lullaby", "whisper"],
    "lazy": ["lazy", "relax", "chill", "laid back", "sunday", "slow afternoon", "lofi", "lo-fi", "sluggish",
             "sleepy", "hammock", "lounging", "unhurried", "cant be bothered", "can't be bothered"],
    "warm": ["warm", "cozy", "gentle", "nostalg", "home"],
    "romantic": ["romantic", "love", "tender", "wedding", "date", "intimate"],
    "funny": ["funny", "playful", "humor", "silly", "quirky", "cartoon"],
    "magnificent": ["magnificent", "epic", "grand", "heroic", "majestic", "triumph", "cinematic", "victory"],
}
# Tempo words name a range, not one number (ranges follow the classical tempo markings). Where the tempo falls
# inside the range depends on the mood's energy and the genre, so "slow" rock is faster than a "slow" lullaby.
_TEMPO_WORDS = [("very slow", 40, 60), ("largo", 40, 60), ("slow", 60, 80), ("adagio", 66, 76),
                ("relaxed", 76, 96), ("andante", 76, 108), ("moderate", 96, 116), ("medium", 96, 116),
                ("moderato", 108, 120), ("allegretto", 112, 124), ("upbeat", 116, 132), ("allegro", 120, 156),
                ("fast", 132, 168), ("quick", 132, 168), ("vivace", 156, 176), ("very fast", 168, 200),
                ("presto", 168, 200)]
_DENSITY_WORDS = [("minimal", 0.2), ("sparse", 0.25), ("simple", 0.35), ("busy", 0.75), ("dense", 0.8),
                  ("complex", 0.75), ("rich", 0.65)]
_FORM_WORDS = [("12 bar blues", "12-bar-blues"), ("12-bar", "12-bar-blues"), ("aaba", "AABA"), ("aabb", "AABB"),
               ("aba", "ABA"), ("verse", "verse-chorus"), ("chorus", "verse-chorus"), ("rondo", "rondo"),
               ("drop", "build-drop"), ("head", "head-solo-head"), ("strophic", "strophic"),
               ("through-composed", "through-composed")]
# "b" is a flat unless another letter follows it, except "m" ("Bbm", "Ebmaj"); "Abbey" is not A flat.
_ACCIDENTAL = r"(#|b(?![a-ln-z])|♯|♭|\s*-?\s*(?i:sharp|flat)\b)?"
_MODES = r"major|minor|maj|min|m|dorian|mixolydian|lydian|phrygian|locrian|harmonic minor"
# "in D minor", "key of Bb", "in B flat": a key after "in" / "key of".
_KEY_RE = re.compile(r"\b(?:in|key of)\s+([A-Ga-g])" + _ACCIDENTAL + r"(?:\s*-?\s*(" + _MODES + r"))?\b",
                     re.IGNORECASE)
# "Eb major", "B flat minor": no "in", so a capital letter and a mode name are both required ("a minor" stays text).
_BARE_KEY_RE = re.compile(r"\b([A-G])" + _ACCIDENTAL + r"\s*-?\s*((?i:major|minor|dorian|mixolydian|lydian|phrygian|"
                          r"locrian|harmonic minor))\b")
_MODE_NAMES = {"maj": "major", "major": "major", "min": "minor", "minor": "minor", "m": "minor",
               "harmonic minor": "harmonic_minor"}

_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_NUMBER_WORDS.update({w: 10 * (i + 2) for i, w in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split())})
_NUM_WORD = r"(?:" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r"|hundred)\b"
# A number in digits or words: "128", "one hundred and twenty", "thirty-two" (never a lone "and").
_NUM = r"\b(\d{1,3}|" + _NUM_WORD + r"(?:[\s-]+(?:and[\s-]+)?" + _NUM_WORD + r")*)"


def _to_int(text: str) -> int | None:
    """'128' -> 128, 'one hundred twenty eight' -> 128, 'thirty-two' -> 32."""
    text = text.strip()
    if text.isdigit():
        return int(text)
    total = 0
    for w in re.split(r"[\s-]+", text):
        if w in _NUMBER_WORDS:
            total += _NUMBER_WORDS[w]
        elif w == "hundred":
            total = max(total, 1) * 100
        elif w and w != "and":
            return None
    return total or None


def _tempo_in_range(low: int, high: int, genre: str | None, emotion: str | None) -> int:
    """A tempo inside [low, high]: the middle, moved up by energetic moods and fast genres, down by calm ones."""
    pos = 0.5
    if emotion in EMOTIONS:
        pos += 0.4 * EMOTIONS[emotion].arousal
    if genre in GENRES:                         # the genre's typical tempo on a 60-180 BPM scale
        g_lo, g_hi = GENRES[genre].tempo_range
        pos += 0.4 * (min(max(((g_lo + g_hi) / 2 - 60) / 120, 0.0), 1.0) - 0.5)
    return round(low + min(max(pos, 0.0), 1.0) * (high - low))


def _find_key(text: str) -> re.Match | None:
    """The first key named in the prompt, skipping look-alikes in ordinary English."""
    for m in _KEY_RE.finditer(text):
        # After "in", a lowercase letter needs an accidental or a mode ("in a hurry" is not A); "key of c" is clear.
        if m.group(1).isupper() or m.group(2) or m.group(3) or m.group(0).lower().startswith("key"):
            return m
    for m in _BARE_KEY_RE.finditer(text):
        # "A major motion picture": a sentence-initial "A" is the article, not the key of A.
        before = text[:m.start()].rstrip()
        if not (m.group(1) == "A" and not m.group(2) and (not before or before[-1] in ".!?")):
            return m
    return None


def _accidental(raw: str | None) -> str:
    raw = (raw or "").strip(" -").lower()
    return "#" if raw in ("#", "♯", "sharp") else "b" if raw in ("b", "♭", "flat") else ""


def _has(text: str, word: str) -> bool:
    return re.search(r"(?<![a-z])" + re.escape(word), text) is not None


def _emotion_scores(text: str, emotions: list[str]) -> list[dict]:
    hits: dict[str, float] = {}
    for label in emotions:
        words = set(_EXTRA_EMOTION_WORDS.get(label, [label]))
        words |= {k for k, v in EMOTION_KEYWORDS.items() if v == label}
        n = sum(1 for w in words if _has(text, w))
        if n:
            hits[label] = float(n)
    total = sum(hits.values())
    return [{"label": k, "score": round(v / total, 3)} for k, v in sorted(hits.items(), key=lambda kv: -kv[1])]


def _genre(text: str, genres: list[str]) -> tuple[str | None, str | None]:
    for g in genres:
        if _has(text, g.replace("_", " ")) or _has(text, g):
            return g, g
    for kw, target in GENRE_KEYWORDS.items():
        if _has(text, kw.replace("_", " ")) and target in genres:
            return target, kw
    return None, None


def plan_from_text(text: str, genres: list[str], emotions: list[str]) -> dict:
    """Keyword baseline for the text planner: maps a free-text prompt onto the generator's settings."""
    t = " " + text.lower().strip() + " "
    explain: list[str] = []
    s: dict = {k: None for k in ("genre", "emotion", "key", "scale_mode", "tempo", "bars", "form",
                                 "instrumentation", "density")}
    s["generated_roles"] = ["full_composition"]

    s["genre"], why = _genre(t, genres)
    if s["genre"]:
        explain.append(f"genre '{s['genre']}' from \"{why}\"")
    emo = [e for e in _emotion_scores(t, emotions)]
    if emo:
        s["emotion"] = emo[0]["label"]
        explain.append(f"emotion '{s['emotion']}' from the mood words")

    m = _find_key(text)
    if m:
        name = m.group(1).upper() + _accidental(m.group(2))
        pc = (PITCH_NAMES.index(name) if name in PITCH_NAMES else FLAT_NAMES.index(name)
              if name in FLAT_NAMES else None)
        if pc is not None:
            s["key"] = PITCH_NAMES[pc]
            if m.group(3):
                mode = m.group(3).lower()
                s["scale_mode"] = _MODE_NAMES.get(mode, mode)
            explain.append(f"key {s['key']}" + (f" {s['scale_mode']}" if s["scale_mode"] else ""))
    if s["scale_mode"] is None:                 # otherwise auto: the planner derives the mode from the emotion
        for mode in ("minor", "major"):
            if _has(t, mode):
                s["scale_mode"] = mode
                explain.append(f"{mode} mode")
                break

    tempo_range = None
    bpm = re.search(_NUM + r"\s*(?:bpm|beats per minute)", t)
    bpm_value = _to_int(bpm.group(1)) if bpm else None
    if bpm_value and 20 <= bpm_value <= 300:
        s["tempo"] = bpm_value
        explain.append(f"tempo {s['tempo']} BPM")
    else:
        for word, low, high in sorted(_TEMPO_WORDS, key=lambda w: -len(w[0])):
            if _has(t, word):
                s["tempo"] = _tempo_in_range(low, high, s["genre"], s["emotion"])
                tempo_range = {"word": word, "low": low, "high": high}
                explain.append(f"tempo ~{s['tempo']} BPM from \"{word}\" ({low}-{high})")
                break
    bars = re.search(_NUM + r"\s*-?\s*(?:bars?|measures?)\b(?!\s*blues)", t)   # "12 bar blues" is a form
    bars_value = _to_int(bars.group(1)) if bars else None
    if bars_value and 1 <= bars_value <= 256:
        s["bars"] = bars_value
        explain.append(f"{s['bars']} bars")
    for word, form in _FORM_WORDS:
        if _has(t, word):
            s["form"] = form
            explain.append(f"form {form}")
            break
    for word, value in _DENSITY_WORDS:
        if _has(t, word):
            s["density"] = value
            explain.append(f"density {value} from \"{word}\"")
            break

    preset = next((p for p in sorted(PRESETS, key=len, reverse=True) if _has(t, p)), None)
    if preset:
        s["instrumentation"] = preset
    else:
        found = []
        for word in sorted(INSTRUMENT_WORDS, key=len, reverse=True):
            if _has(t, word) and not any(word in f for f in found):
                found.append(word)
        if found:
            s["instrumentation"] = ", ".join(reversed(found))
    if s["instrumentation"]:
        explain.append(f"instruments: {s['instrumentation']}")
    if re.search(r"\b(no|without)\s+drums?\b", t):
        s["instrumentation"] = ", ".join(filter(None, [s["instrumentation"], "no drums"]))
        explain.append("no drums")

    unmatched = [k for k in ("genre", "emotion") if s[k] is None]
    return {"source": "keywords", "prompt": text, "settings": s, "emotion_scores": emo[:3],
            "explanation": explain, "unmatched": unmatched, "tempo_range": tempo_range}


# ----------------------------------------------------------------------------- emotion reader

def _nearest_emotions(valence: float, arousal: float, emotions: list[str]) -> list[dict]:
    d = {e: np.hypot(EMOTIONS[e].valence - valence, EMOTIONS[e].arousal - arousal) for e in emotions if e in EMOTIONS}
    w = {e: float(np.exp(-3 * x)) for e, x in d.items()}
    total = sum(w.values()) or 1.0
    return [{"label": e, "score": round(v / total, 3)} for e, v in sorted(w.items(), key=lambda kv: -kv[1])[:3]]


CLASSIFIER_MIN_CONFIDENCE = 0.4      # below this top probability the classifier's reading is shown but not applied
HEURISTIC_MIN_ROOT_CONFIDENCE = 0.6  # the mode/energy reading depends on major vs minor being clear


def read_emotion(score: Score, root: RootAnalysis, classifier, emotions: list[str]) -> dict:
    """Emotion (and genre) of a MIDI file.

    The classifier was trained on full multi-track XMIDI songs. On a single part (a bare melody or a chord track) it
    is out of distribution: in the evaluation it read every test melody and progression as fear/sad/quiet, happy
    tunes included. So single-part inputs use the mode/energy reading (major/minor -> valence; tempo, loudness and
    note density -> arousal), and full arrangements use the classifier.

    `reliable` says whether the reading is confident enough to drive generation; the UI applies it only then.
    """
    pitched = [t for t in score.tracks if not t.is_drum and t.notes]
    notes = [n for t in score.tracks for n in t.notes]
    if not notes:
        return {"source": "none", "emotion": [], "genre": [], "reliable": False, "note": "No notes to read."}
    if classifier is not None and root.root_pitch_class is not None and len(pitched) >= 2:
        probs = classifier.predict(score_features(score, root))
        top = lambda d: [{"label": k, "score": round(v, 3)} for k, v in sorted(d.items(), key=lambda kv: -kv[1])[:3]]
        emo = top(probs["emotion"])
        ok = emo[0]["score"] >= CLASSIFIER_MIN_CONFIDENCE
        return {"source": "classifier", "emotion": emo, "genre": top(probs["genre"]), "reliable": ok,
                "note": "Read by the emotion classifier." if ok else
                        f"The classifier is unsure (top {emo[0]['score']:.0%}), so this was not applied."}
    valence = 0.5 if root.mode_family == "major" else -0.5
    vel = float(np.mean([n.velocity for n in notes]))
    beats = max(1.0, score.end_beat)
    onsets_per_beat = len({round(n.start, 2) for n in notes}) / beats
    arousal = float(np.clip((score.initial_bpm - 100) / 60 + (vel - 75) / 60 + (onsets_per_beat - 1.5) / 3, -1, 1))
    ok = root.root_pitch_class is not None and root.root_confidence >= HEURISTIC_MIN_ROOT_CONFIDENCE
    why = "a single part" if len(pitched) < 2 else "no classifier available"
    return {"source": "mode/energy", "emotion": _nearest_emotions(valence, arousal, emotions), "genre": [],
            "reliable": ok,
            "note": (f"Read from {'major' if valence > 0 else 'minor'} mode, tempo, loudness and note density "
                     f"({why}).") if ok else
                    "The key is ambiguous, so the major/minor mood can't be read reliably; not applied."}


# ----------------------------------------------------------------------------- critic

def _bar_beats(meter: str) -> float:
    num, den = (int(x) for x in meter.split("/"))
    return num * 4.0 / den


def _notes_in(track: dict, start: float, end: float) -> list:
    return [n for n in track["notes"] if start <= n[0] < end]


def critique(result: dict, candidate_index: int = 0) -> dict:
    """Rule-based critic over the API's result view: instrumentation, arrangement, transitions, progression."""
    cand = result["candidates"][candidate_index]
    plan = result["plan"]
    tracks = [t for t in cand["tracks"] if t["n_notes"]]
    sections = plan.get("sections") or []
    bb = _bar_beats(result.get("meter") or plan.get("meter") or "4/4")
    regen_ok = {t["track_id"] for t in tracks if t["source"] == "generated" and not t["locked"]}
    notes: list[dict] = []

    def track_action(t):
        if t["track_id"] not in regen_ok:
            return None
        return {"type": "regenerate_track", "track_id": t["track_id"], "label": f"Regenerate {t['name']}"}

    def section_action(i):
        if not regen_ok or i >= len(sections):
            return None
        return {"type": "regenerate_section", "section_index": i,
                "label": f"Regenerate {sections[i]['name']} (bars {sections[i]['start_bar'] + 1}-{sections[i]['end_bar']})"}

    def add(kind, severity, message, action=None):
        notes.append({"kind": kind, "severity": severity, "message": message, "action": action})

    # Instrumentation: duplicate timbres and crowded registers among pitched tracks.
    pitched = [t for t in tracks if not t["is_drum"]]
    by_program: dict[int, list] = {}
    for t in pitched:
        by_program.setdefault(t["program"], []).append(t)
    for prog, ts in by_program.items():
        if len(ts) > 1:
            # No action button: regenerating keeps the plan's instrument, so the fix is a new Instrumentation setting.
            names = ", ".join(t["name"] for t in ts)
            add("instrumentation", "suggestion",
                f"{names} {'both' if len(ts) == 2 else 'all'} use {ts[0]['instrument']}; giving one of them a "
                f"different instrument would separate the parts more clearly (set it in Instrumentation).")
    medians = {t["track_id"]: float(np.median([n[2] for n in t["notes"]])) for t in pitched}
    for i, a in enumerate(pitched):
        for b in pitched[i + 1:]:
            if abs(medians[a["track_id"]] - medians[b["track_id"]]) <= 2 and a["program"] != b["program"]:
                add("instrumentation", "suggestion",
                    f"{a['name']} and {b['name']} sit in the same register (around MIDI note "
                    f"{int(medians[a['track_id']])}), so they may mask each other. Lower the density or drop one "
                    "of them (lock the others and regenerate), or pick instruments with different ranges.")
    roles = {t["role"] for t in tracks}
    if pitched and not roles & {"bass", "bass_line", "walking_bass", "low_texture", "lows"}:
        add("instrumentation", "suggestion", "There is no bass part, so the low end may feel thin. Try adding a "
            "bass line with Build on this.")
    has_drums = any(t["is_drum"] for t in tracks)
    if not has_drums and plan.get("drum_style") not in (None, "none", "orchestral"):
        add("instrumentation", "suggestion", f"{plan.get('genre', 'This style')} usually has drums, but this "
            "arrangement has none. Add a drum part with Build on this, unless you want it unplugged.")
    if pitched and not roles & {"lead", "lead_melody", "highs", "counterline"}:
        add("arrangement", "info", "There is no lead melody; this works as a backing track. Add a lead melody with "
            "Build on this if you want a tune on top.")

    # Arrangement and transitions between sections.
    for i, sec in enumerate(sections):
        start, end = sec["start_bar"] * bb, sec["end_bar"] * bb
        silent = [t for t in tracks if t["track_id"] in regen_ok and len(_notes_in(t, 0, 1e9)) >= 8
                  and not _notes_in(t, start, end) and t["role"] in (sec.get("active_roles") or [t["role"]])]
        for t in silent:
            add("arrangement", "suggestion", f"{t['name']} is silent in the {sec['name']} (bars {sec['start_bar'] + 1}"
                f"-{sec['end_bar']}) although it plays elsewhere.", section_action(i))
    for i in range(1, len(sections)):
        prev, cur = sections[i - 1], sections[i]
        de = (cur.get("energy") or 0) - (prev.get("energy") or 0)
        if prev.get("name") != cur.get("name") and abs(de) < 0.05 and prev.get("progression") == cur.get("progression"):
            add("transition", "suggestion", f"The move from {prev['name']} to {cur['name']} (bar {cur['start_bar'] + 1}) "
                "has the same chords and energy, so the new section may not feel new.", section_action(i))
        elif de > 0.35:
            add("transition", "info", f"Big energy jump into the {cur['name']} at bar {cur['start_bar'] + 1} "
                f"({prev.get('energy', 0):.2f} → {cur.get('energy', 0):.2f}). A fill or build at the end of the "
                f"{prev['name']} would smooth it.", section_action(i - 1))
    names = [(s.get("name") or "").lower() for s in sections]
    letters = [s.get("letter") for s in sections]
    contrast = "B" in letters or any(w in n for n in names for w in ("bridge", "solo", "break", "drop"))
    if len(sections) >= 4 and not contrast and ("chorus" in names or len(set(letters)) <= 2):
        add("progression", "info", "The form has no bridge or contrasting section. A bridge before the last chorus "
            "would add contrast (choose a form such as AABA, or one with a solo or bridge).")
    if len(sections) >= 2:
        peak = max(range(len(sections)), key=lambda i: sections[i].get("energy") or 0)
        shape = " → ".join(f"{s['name']} {s.get('energy', 0):.2f}" for s in sections)
        add("progression", "info", f"Energy shape: {shape}. The peak is the {sections[peak]['name']} at bar "
            f"{sections[peak]['start_bar'] + 1}.")

    # Emotion / genre fit and validation.
    sc = cand["scores"]
    if sc.get("emotion", 1) < 0.5:
        heard = (sc.get("classifier_top") or {}).get("emotion") or {}
        heard_txt = f" The emotion model hears it as {', '.join(heard)}." if heard else ""
        lead = next((t for t in tracks if t["role"] in ("lead_melody", "lead") and t["track_id"] in regen_ok), None)
        add("emotion", "warning", f"This candidate only weakly matches '{plan.get('emotion')}' "
            f"(emotion fit {sc['emotion']:.2f}).{heard_txt} Try another candidate or regenerate the melody.",
            track_action(lead) if lead else None)
    elif sc.get("emotion") is not None:
        how = "well" if sc["emotion"] >= 0.7 else "partly"
        add("emotion", "info", f"Matches the requested '{plan.get('emotion')}' mood {how} "
            f"(emotion fit {sc['emotion']:.2f}).")
    issues = [i for i in (cand.get("validation") or {}).get("issues", []) if i.get("severity") in ("error", "warning")]
    if issues:
        add("validation", "warning", f"{len(issues)} validation issue(s), e.g. {issues[0].get('message')}")

    order = {"warning": 0, "suggestion": 1, "info": 2}
    notes.sort(key=lambda n: order[n["severity"]])
    n_sugg = sum(n["severity"] != "info" for n in notes)
    summary = (f"{n_sugg} suggestion(s) for candidate #{candidate_index + 1}." if n_sugg
               else f"No problems found in candidate #{candidate_index + 1}.")
    return {"source": "rules", "summary": summary, "notes": notes}
