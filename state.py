"""Parse the timeline JSON the browser UI writes into the node's `timeline` widget. Pure python.

The shape is the one the earlier H3TimelineRefMod node saved, so its timelines still parse:

  {"world": str, "soundscape": str, "music": str,
   "cast":   [{"name": str, "outfit": str, "appearance": str, "mod": str}],   # one entry per detected RefMod;
                                                                  # entries with the same name are one character
   "scenes": [{"length": s, "words": str, "cast": [1-based cast indexes used in the scene],
               "dialogue": [{"cast": 1-based or 0, "text": str, "lang": str}],
               "picture": input-folder name or None, "fit": "cut"|"fit", "x": 0..1, "y": 0..1,
               "cut": bool, "keep": bool, "off": bool}],
   "window": seconds (0 = auto), "preroll": 0..2, "keep_blend": 0..3 chunks, "orient": "portrait"|"landscape"}

`mod` (new) is the RefMod file name a cast entry belongs to, so a name survives the loader's slots being reordered.
"""
from __future__ import annotations

import json

from .grid import MAX_SCENES, SCENE_DEFAULT_S, SCENE_MAX_S, SCENE_MIN_S, to_num, to_unit

MAX_WORDS = 4000
MAX_NAME = 512
MAX_CAST = 16
FITS = ("cut", "fit")
# what a scene's picture is for: "swap" = the picture is the basis of the scene and the ticked RefMods take over its
# subject(s); "i2v" = plain image to video, the picture is kept as it is and RefMods are not used in the scene
PICMODES = ("swap", "head", "i2v")      # "head": the RefMods replace only the head, all else of the picture stays


def _text(v, limit=MAX_WORDS):
    return str(v or "").strip()[:limit]


def _dialogue(raw, ncast):
    out = []
    for d in (raw if isinstance(raw, list) else [])[:24]:
        if isinstance(d, str):
            d = {"cast": 0, "text": d}
        if not isinstance(d, dict):
            continue
        text = _text(d.get("text") or d.get("line"), 600)
        if not text:
            continue
        who = int(to_num(d.get("cast"), 0))
        out.append({"cast": who if 1 <= who <= ncast else 0, "text": text,
                    "lang": _text(d.get("lang"), 40) or "English"})
    return out


def parse_state(raw):
    """-> dict with every field clean. Always at least one scene; scenes keep their original order and the
    `off` ones are dropped by active_scenes()."""
    try:
        data = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else {})
    except (ValueError, TypeError):
        data = {}
    d = data if isinstance(data, dict) else {}
    cast = []
    for c in (d.get("cast") if isinstance(d.get("cast"), list) else [])[:MAX_CAST]:
        if isinstance(c, str):
            c = {"name": c}
        if not isinstance(c, dict):
            continue
        cast.append({"name": _text(c.get("name"), 80), "outfit": _text(c.get("outfit"), 600),
                     "appearance": _text(c.get("appearance"), 600), "mod": _text(c.get("mod"), MAX_NAME)})
    scenes = []
    for sc in (d.get("scenes") if isinstance(d.get("scenes"), list) else [])[:MAX_SCENES]:
        if not isinstance(sc, dict):
            continue
        pic = sc.get("picture")
        pic = pic.strip()[:MAX_NAME] if isinstance(pic, str) and pic.strip() else None
        used = []
        for i in (sc.get("cast") if isinstance(sc.get("cast"), list) else []):
            i = int(to_num(i, 0))
            if 1 <= i <= len(cast) and i not in used:
                used.append(i)
        scenes.append({
            "length": min(SCENE_MAX_S, max(SCENE_MIN_S, to_num(sc.get("length"), SCENE_DEFAULT_S))),
            "words": _text(sc.get("words")),
            "cast": sorted(used),
            "dialogue": _dialogue(sc.get("dialogue"), len(cast)),
            "picture": pic,
            "fit": sc.get("fit") if sc.get("fit") in FITS else "cut",
            "picmode": sc.get("picmode") if sc.get("picmode") in PICMODES else "swap",
            "x": to_unit(sc.get("x")), "y": to_unit(sc.get("y")),
            "cut": sc.get("cut") is True,
            "keep": sc.get("keep") is True,
            "off": sc.get("off") is True,
        })
    if not scenes:
        scenes = [{"length": SCENE_DEFAULT_S, "words": "", "cast": [], "dialogue": [], "picture": None, "fit": "cut",
                   "picmode": "swap", "x": 0.5, "y": 0.5, "cut": False, "keep": False, "off": False}]
    return {
        # a global prompt is used only while its button is on (older timelines: on when they have text)
        **{k: (_text(d.get(k)) if d.get(k + "_on", bool(_text(d.get(k)))) is True else "")
           for k in ("world", "soundscape", "music")},
        "style": _text(d.get("style"), 40) or "live_action",
        "refmods_off": d.get("refmods_off") is True,       # master switch: ignore every RefMod
        "custom_w": max(0, min(4096, int(to_num(d.get("custom_w"), 0)))),
        "custom_h": max(0, min(4096, int(to_num(d.get("custom_h"), 0)))),
        "cast": cast, "scenes": scenes,
        "window": max(0.0, min(15.0, to_num(d.get("window"), 0.0))),
        "preroll": max(0, min(2, int(to_num(d.get("preroll"), 0)))),
        # Keep: chunks (about 0.7 s each) of a kept scene blended into a neighbour that is made new, 0 = hard join
        "keep_blend": max(0, min(3, int(to_num(d.get("keep_blend"), 1)))),
        # how strongly RefMods count in a scene that has a picture (the picture leads, RefMods only help the face)
        "picmod": max(0.0, min(1.0, to_num(d.get("picmod"), 0.5))),
    }


def active_scenes(state):
    """The scenes that are switched on (`off` = left out of the video). The first one never starts with a cut."""
    out = [dict(s) for s in state["scenes"] if not s["off"]]
    if out:
        out[0]["cut"] = False
    return out
