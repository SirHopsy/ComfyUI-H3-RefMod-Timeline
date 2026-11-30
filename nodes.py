"""H3 RefMod Timeline: one long MiniMax H3 clip told as scenes, with RefMod characters.

Adapted from ComfyUI-Pixaroma's `H3 Timeline Pixaroma` (MIT) to take RefMods. Same inputs, outputs and timeline
JSON as the earlier `H3TimelineRefMod` node, so a workflow saved with that node loads once its node type is changed
to `H3RefModTimeline` in the workflow file.

  * Every scene has its own length, words, dialogue, optional picture and its own set of ticked RefMod characters.
  * No picture and no RefMod = plain text to video. A picture on a scene is respected as that scene's reference.
  * Each scene's prompt is written in the official MiniMax H3 prompt format (prompts.py).
  * The scenes are sampled in windows that follow them (windows.py), each window reading its own scene's prompt,
    pictures and RefMods.

Wiring: model, clip, vae, [mods from "Load H3 RefMods"] -> model, positive, latent -> sampler. Do NOT also run the
mods through "Apply H3 RefMod" or "H3 RefMod Text Encode": this node already attaches them.
"""
from __future__ import annotations

import json
import math

from .grid import FPS, clip_frames, describe_scenes, window_chunks
from .prompts import STYLES, SceneInfo, build_prompt
from .refs import (SceneEncoder, frame_picture, group_mods, load_picture, match_cast, pictures_stamp, plan_scene)
from .state import active_scenes, parse_state
from . import keep
from .windows import WRAPPER_KEY, SceneWindows, diffusion_model_kind

ASPECTS = {
    "9:16 (Portrait)": (9, 16), "3:4 (Portrait)": (3, 4), "2:3 (Portrait)": (2, 3), "1:1 (Square)": (1, 1),
    "4:3 (Landscape)": (4, 3), "3:2 (Landscape)": (3, 2), "16:9 (Landscape)": (16, 9), "21:9 (Ultrawide)": (21, 9),
}
DEFAULT_ASPECT = "9:16 (Portrait)"
DEFAULT_TIMELINE = json.dumps({
    "world": "", "soundscape": "", "music": "", "cast": [],
    "scenes": [{"length": 5, "words": "", "cast": [], "dialogue": [], "cut": False, "keep": False, "off": False}],
    "window": 0, "preroll": 0, "orient": "portrait"})


CUSTOM = "Custom"       # the editor's width x height boxes: the size comes from the timeline JSON


def cast_name(entry, group):
    """A character's name: what the user typed, else the RefMod's file name."""
    return entry["name"] or group.key.rsplit("/", 1)[-1]


def frame_size(aspect_ratio, megapixels, custom=None):
    """Aspect + megapixels -> (width, height), both multiples of 32 (H3's grid). `Custom` uses the typed size."""
    if aspect_ratio == CUSTOM and custom and custom[0] and custom[1]:
        return (max(128, int(round(custom[0] / 32.0)) * 32), max(128, int(round(custom[1] / 32.0)) * 32))
    aw, ah = ASPECTS.get(aspect_ratio, ASPECTS[DEFAULT_ASPECT])
    area = max(0.05, float(megapixels)) * 1_000_000.0
    ratio = aw / ah
    w = math.sqrt(area * ratio)
    h = w / ratio
    snap = lambda v: max(128, int(round(v / 32.0)) * 32)
    return snap(w), snap(h)


class H3RefModTimeline:
    DESCRIPTION = (
        "Tell one long MiniMax H3 video as scenes, with RefMod characters. Each scene has its own length, words, "
        "dialogue, optional picture and its own ticked characters.\n\n"
        "Load RefMods with 'Load H3 RefMods' and connect them to `mods`: they appear on the node, where you name "
        "each one and tick, per scene, who is in it. With no picture and no RefMods it is plain text to video; a "
        "picture added to a scene is respected as that scene's reference.\n\n"
        "Prompts are written in MiniMax's official H3 prompt format. Wire model, positive and latent to the "
        "sampler (negative through Conditioning Zero Out). Do not also use Apply H3 RefMod / H3 RefMod Text "
        "Encode: this node already attaches the mods.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Your MiniMax H3 model (after its LoRAs)."}),
                "clip": ("CLIP", {"tooltip": "The MiniMax H3 text encoder (reads the prompt and the references)."}),
                "vae": ("VAE", {"tooltip": "The MiniMax H3 video VAE."}),
                "aspect_ratio": (list(ASPECTS) + [CUSTOM], {"default": DEFAULT_ASPECT}),
                "megapixels": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 4.0, "step": 0.05,
                                         "tooltip": "Video size in megapixels; the sides snap to multiples of 32."}),
                "timeline": ("STRING", {"multiline": True, "default": DEFAULT_TIMELINE,
                                        "tooltip": "Written by the timeline editor on the node.",
                                        # the editor's Video style list, so it is defined once (prompts.STYLES)
                                        "h3_styles": [[key, label] for key, label, _ in STYLES]}),
            },
            "optional": {
                "mods": ("H3_REF_MODS", {"tooltip": "RefMods from 'Load H3 RefMods'. Every loaded RefMod appears on "
                                                    "the node as a character you can name and tick per scene."}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "LATENT", "FLOAT", "STRING", "INT", "INT")
    RETURN_NAMES = ("model", "positive", "latent", "seconds", "prompts", "width", "height")
    OUTPUT_TOOLTIPS = (
        "The model, set to make the video scene by scene.",
        "Scene 1's conditioning (the node swaps in the other scenes while it samples).",
        "The empty video + sound latent for the whole length.",
        "The video length in seconds.",
        "Every scene's final H3 prompt, for checking.",
        "Video width.", "Video height.")
    FUNCTION = "run"
    HAS_INTERMEDIATE_OUTPUT = True
    CATEGORY = "MiniMax-H3/timeline"

    @classmethod
    def IS_CHANGED(cls, timeline=None, unique_id=None, **kwargs):
        scenes = parse_state(timeline)["scenes"]          # never raises
        stamp = pictures_stamp(scenes)
        # a kept scene that could not be held yet (no earlier Run) is worth running again once a Run has finished
        key = str(unique_id)
        if any(sc["keep"] and not sc["off"] for sc in scenes) and not keep.is_holding(key):
            return "{}|keep{}".format(stamp, keep.run_count(key))
        return stamp

    def run(self, model, clip, vae, aspect_ratio, megapixels, timeline, mods=None, unique_id=None):
        try:
            from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
        except Exception as e:
            raise RuntimeError("H3 RefMod Timeline needs a ComfyUI with MiniMax H3 support (core 0.42 or newer)."
                               ) from e
        state = parse_state(timeline)
        scenes = active_scenes(state)
        if not scenes:
            raise ValueError("H3 RefMod Timeline: every scene is switched off.")
        w, h = frame_size(aspect_ratio, megapixels, (state["custom_w"], state["custom_h"]))
        lengths = [s["length"] for s in scenes]
        frames = clip_frames(lengths)
        seconds = frames / float(FPS)
        max_chunks = window_chunks(state["window"])
        cuts = {i for i, sc in enumerate(scenes) if i > 0 and sc["cut"]}
        preroll = state["preroll"] if cuts else 0

        groups = [] if state["refmods_off"] else group_mods(mods)      # the editor's master RefMods switch
        cast = state["cast"]
        cast_groups = match_cast(cast, groups)
        encoder = SceneEncoder(clip, vae)
        loaded, framed = {}, {}

        def picture(name, scene_no):
            if name not in loaded:
                loaded[name] = load_picture(name, scene_no)
            return loaded[name]

        latent = EmptyMiniMaxH3LatentAV.execute(width=w, height=h, length=frames)[0]
        positive = None
        scene_conds, prompts, info_lines = [], [], []
        look = None                       # the picture that sets the look, carried into later scenes
        for i, sc in enumerate(scenes):
            if sc["picture"]:
                look = (sc["picture"], sc["fit"], sc["x"], sc["y"], i + 1, sc.get("picmode", "swap"))
            elif i in cuts:
                look = None               # a clean cut is a new shot: it does not open on an earlier scene's picture
            # RefMods given the same name are ONE character (stacking several files of one person, or a body-shape
            # RefMod named after them): one <Subject N> carrying all their references
            selected, dlg_index, by_name = [], {}, {}
            pure_i2v = look is not None and look[5] == "i2v"      # plain image to video: the picture's own subject stays
            for ci in ([] if pure_i2v else sc["cast"]):
                group = cast_groups[ci - 1]
                if group is None:
                    continue
                c = cast[ci - 1]
                name = cast_name(c, group)
                k = name.strip().lower()
                if k in by_name:
                    j = by_name[k]
                    n0, o0, g0, a0 = selected[j]
                    selected[j] = (n0, o0 or c["outfit"], g0 + [group], a0 or c["appearance"])
                else:
                    j = by_name[k] = len(selected)
                    selected.append((name, c["outfit"], [group], c["appearance"]))
                dlg_index[ci] = j
            for ci, c in enumerate(cast, 1):           # a line given to another file of a ticked character
                if ci not in dlg_index and cast_groups[ci - 1] is not None:
                    k = cast_name(c, cast_groups[ci - 1]).strip().lower()
                    if k in by_name:
                        dlg_index[ci] = by_name[k]
            # the picture is the basis of the scene and the RefMods take over its subject: they keep full strength and
            # the picture is a setting / composition reference rather than the first frame to keep
            head = look is not None and look[5] == "head" and bool(selected)
            swap = look is not None and look[5] == "swap" and bool(selected)
            if look is not None and look[5] in ("swap", "head") and not selected:
                print("[H3 RefMod Timeline] scene {}: the picture is set to '{}' but no RefMod is ticked (or loaded) "
                      "for this scene, so it runs as plain image to video and nothing is replaced.".format(
                          i + 1, "replace head only" if look[5] == "head" else "replace character"))
            plan = plan_scene(selected, look is not None, 1.0 if (swap or head) else state["picmod"])
            info = SceneInfo(
                words=sc["words"], seconds=sc["length"], later=i > 0 and i not in cuts,
                # the picture sets the setting in the swap modes; a written description of it would only compete
                world="" if (swap or head) else state["world"],
                soundscape=state["soundscape"], music=state["music"], style=state["style"], picture_tag=plan.picture_tag,
                picture_is_start=(i == 0 or i in cuts) and not swap, replace_subject=swap, head_only=head, subjects=plan.subjects,
                dialogue=[{"cast": dlg_index.get(d["cast"], -1), "text": d["text"], "lang": d["lang"]}
                          for d in sc["dialogue"]])
            prompt = build_prompt(info)
            prompts.append(prompt)
            pic = None
            if look:
                if look[:4] not in framed:       # framed (and encoded) once, however many scenes it carries into
                    framed[look[:4]] = frame_picture(picture(look[0], look[4]), w, h, look[1], look[2], look[3])
                pic = framed[look[:4]]
            cond = encoder.encode(prompt, plan, pic)
            if i == 0:
                positive = cond
                scene_conds.append(None)
            else:
                scene_conds.append((cond[0][0], cond[0][1]))
            line = "scene {}: {} character(s){}".format(i + 1, len(plan.subjects), ", picture" if look else "")
            unticked = [] if pure_i2v else sorted({d["cast"] for d in sc["dialogue"]
                               if d["cast"] and d["cast"] not in dlg_index and cast_groups[d["cast"] - 1] is not None})
            if unticked:
                names = ", ".join(dict.fromkeys(cast_name(cast[c - 1], cast_groups[c - 1]) for c in unticked))
                line += " (dialogue from {}, who is not ticked: spoken by an unnamed speaker)".format(names)
                print("[H3 RefMod Timeline] scene {}: {} has dialogue but is not ticked in the scene, so the line "
                      "is given to an unnamed speaker.".format(i + 1, names))
            info_lines.append(line)

        if type(getattr(model, "model", None)).__name__ != "MiniMaxH3":
            print("[H3 RefMod Timeline] this model is not MiniMax H3, the scenes will not work.")
        m = model.clone()
        kind = diffusion_model_kind()
        m.remove_wrappers_with_key(kind, WRAPPER_KEY)
        m.add_wrapper_with_key(kind, WRAPPER_KEY, SceneWindows(lengths, scene_conds, cuts, max_chunks, preroll))

        import comfy.patcher_extension
        key = str(unique_id)
        outer = comfy.patcher_extension.WrappersMP.OUTER_SAMPLE
        m.remove_wrappers_with_key(outer, keep.KEEP_KEY)
        m.add_wrapper_with_key(outer, keep.KEEP_KEY, keep.KeepLast(key, keep.scene_sig(scenes)))
        keeps = {i for i, sc in enumerate(scenes) if sc["keep"]}
        latent, _, keep_note = keep.apply_keep(latent, key, scenes, keeps, release_tokens=5 * state["keep_blend"])
        if keep_note:
            print("[H3 RefMod Timeline] " + keep_note.replace("\n", "\n    "))

        spans = describe_scenes(lengths, frames)
        text = "\n\n".join("=== Scene {} ({:g} s) ===\n{}".format(i + 1, scenes[i]["length"], p)
                           for i, p in enumerate(prompts))
        print("[H3 RefMod Timeline] {}x{}, {:.2f} s, {} scene(s), {} RefMod(s) loaded\n{}".format(
            w, h, seconds, len(scenes), len(groups), text))
        ui = {"h3_refmod_timeline": [{
            "seconds": round(seconds, 2), "width": w, "height": h, "keep": keep_note,
            "scenes": [[a, b] for a, b in spans], "info": info_lines}]}
        return {"ui": ui, "result": (m, positive, latent, seconds, text, w, h)}


NODE_CLASS_MAPPINGS = {"H3RefModTimeline": H3RefModTimeline}
NODE_DISPLAY_NAME_MAPPINGS = {"H3RefModTimeline": "H3 RefMod Timeline"}
