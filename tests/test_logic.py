"""Pure-logic tests (no GPU, no models): python tests/test_logic.py

Loads the package under an importable alias, so it also works from the hyphenated folder name.
"""
import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def load():
    spec = importlib.util.spec_from_file_location("h3tr", os.path.join(ROOT, "__init__.py"),
                                                  submodule_search_locations=[ROOT])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["h3tr"] = mod
    return mod, spec


# nodes.py / windows.py import torch / comfy lazily inside functions, so the package imports without ComfyUI.
pkg, spec = load()
spec.loader.exec_module(pkg)
from h3tr import grid, prompts, refs, state  # noqa: E402
from h3tr.nodes import H3RefModTimeline, frame_size  # noqa: E402


class FakeMod:
    def __init__(self, name, kind="video"):
        self.name, self.kind, self.path = name, kind, "models/refmods/" + name


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    print("ok  -", msg)


# ---- state: the old node's saved JSON loads unchanged
old = ('{"world":"","soundscape":"","music":"","cast":[{"name":"Jovana_BlackSkirtNaked","outfit":""}],"scenes":'
       '[{"length":5,"words":"","cast":[1],"dialogue":[],"cut":false,"keep":false,"off":false}],"window":0,'
       '"preroll":0,"orient":"portrait"}')
st = state.parse_state(old)
check(st["cast"][0]["name"] == "Jovana_BlackSkirtNaked" and st["scenes"][0]["cast"] == [1], "old timeline JSON parses")
check(state.parse_state("garbage")["scenes"][0]["length"] == 5.0, "garbage JSON gives one default scene")
st2 = state.parse_state(json.dumps({"cast": [{"name": "A"}], "scenes": [
    {"length": 5, "cast": [1, 7, 1], "off": True}, {"length": 99999, "cast": [1], "cut": True}]}))
check(state.active_scenes(st2)[0]["cut"] is False and len(state.active_scenes(st2)) == 1, "off scenes dropped, first never cuts")
check(st2["scenes"][0]["cast"] == [1] and st2["scenes"][1]["length"] == 120.0, "cast indexes validated, length clamped")

# ---- mod groups / cast matching
bundle = [(FakeMod("Jo"), 0.9), (FakeMod("Jo"), 0.9), (FakeMod("sub/Mika"), 0.7), (FakeMod("Zed"), 0.0)]
groups = refs.group_mods(bundle)
check([g.key for g in groups] == ["Jo", "sub/Mika"] and len(groups[0].entries) == 2, "copies grouped, strength 0 skipped")
m = refs.match_cast([{"name": "Mika!", "mod": "sub/Mika"}, {"name": "Jo!", "mod": "Jo"}], groups)
check([g.key for g in m] == ["sub/Mika", "Jo"], "cast matched by RefMod name, any order")
m = refs.match_cast([{"name": "x", "mod": ""}, {"name": "y", "mod": ""}], groups)
check([g.key for g in m] == ["Jo", "sub/Mika"], "old workflows: matched by position")
m = refs.match_cast([{"name": "x", "mod": "Gone"}], groups)
check(m == [None], "a RefMod that is not loaded matches nothing")

# ---- tag planning: pictures first, then videos, then audios; copies get their own tag
aud = FakeMod("Jo", "audio")
g = refs.group_mods([(FakeMod("Jo"), 1.0), (FakeMod("Jo"), 1.0), (aud, 1.0), (FakeMod("Mika", "image"), 0.7)])
plan = refs.plan_scene([("Jo", "red top", g[0]), ("Mika", "", g[1])], has_picture=True)
check(plan.picture_tag == "<Picture 1>", "scene picture is <Picture 1>")
check(plan.subjects[0].tags == ["<Video 1>", "<Video 2>"] and plan.subjects[0].audio_tags == ["<Audio 1>"], "Jo: two video copies + voice")
check(plan.subjects[1].tags == ["<Picture 2>"], "image RefMod is <Picture 2> after the scene picture")
check([e.kind for e in plan.entries] == ["image", "image", "video", "video", "audio"], "entries ordered image, video, audio")

# ---- prompts follow the skill's three formats
def info(**kw):
    base = dict(words="", seconds=5.0)
    base.update(kw)
    return prompts.SceneInfo(**base)

t2v = prompts.build_prompt(info(words="A baker opens the shutters at dawn.", world="a small street bakery"))
check(t2v.startswith("integrated_multimodal_description: [Shot 1] Live-action, cinematic."), "no refs -> T2VA")
check(t2v.index("overall_soundscape:") < t2v.index("non_diegetic_music:"), "T2VA field order")
check("The camera holds a static shot." in t2v, "default camera added when none written")

i2v = prompts.build_prompt(info(words="She smiles.", picture_tag="<Picture 1>", picture_is_start=True))
check(i2v.startswith("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\nintegrated"), "picture only -> I2VA instruction first")

s1 = prompts.Subject("Jo", "a red dress", ["<Video 1>"], [], 0.9)
s2 = prompts.Subject("Mika", "", ["<Video 2>"], ["<Audio 1>"], 0.7)
ref = prompts.build_prompt(info(words="Jo hugs Mika and then waves at the camera.", subjects=[s1, s2],
                                dialogue=[{"cast": 1, "text": "Hello there", "lang": "English"}, {"cast": 0, "text": "Hi!", "lang": "English"}],
                                world="a sunlit cafe", picture_tag="<Picture 1>", picture_is_start=True))
order = ["subject_definitions:", "summary:", "retention_analysis:", "detailed_description:", "overall_soundscape:", "non_diegetic_music:"]
check([ref.index(o) for o in order] == sorted(ref.index(o) for o in order), "Ref2VA six sections in order")
check("<Subject 1> is Jo, the person shown in <Picture 1>, keeping their body, pose and surroundings exactly as in <Picture 1>, but wearing a red dress; <Video 1> supplies only their face" in ref, "start picture leads, RefMod supplies only the face")
check("<Subject 2> is Mika, the person shown in <Picture 1>" in ref, "every RefMod character is face-only under a start picture")
check("<Picture 1> is the first frame of [Shot 1]" in ref and "[keyframe completion + reference generation + audio reference]" in ref, "picture start + summary task types")
check("<Subject 1> (appears in [Shot 1]): fully_preserved - the body, pose, and surroundings" in ref, "picture-led retention line"
)
check("<Subject 1>, wearing a red dress, hugs <Subject 2>" in ref, "outfit stated at the first mention in the action")
check("<Subject 2> (S1) says in the voice timbre of <Audio 1>: <d>[English] Hello there</d>" in ref, "dialogue: stable speaker id outside <d>")
check("<Subject 1> (S2) says: <d>" in ref or "<Subject 1> (S2) says" in ref, "second speaker gets (S2)")
check("hugs <Subject 2> and then waves" in ref, "names in the scene words become <Subject N>")
check("Jo " not in ref.split("detailed_description:")[1], "no raw names left in detailed_description")

later = prompts.build_prompt(info(words="Mika waves.", subjects=[prompts.Subject("Mika", "", ["<Video 1>"], [], 1.0)],
                                  later=True, picture_tag="<Picture 1>", picture_is_start=False))
check("is the setting and composition shown in <Picture 1>" in later and "later moment of the same unbroken shot" in later, "later scene: picture is a look reference, shot continues")
check("<Picture 1> is the first frame" not in later, "later scene picture is not a first frame")

own = prompts.build_prompt(info(words="[Shot 1] Wide shot. [Shot 2] At 00:03.000, the camera cuts to a close-up."))
check("[Shot 2] At 00:03.000" in own and "static shot" not in own, "user's own shot layout kept, no default camera")

# ---- sizes and clip length
w, h = frame_size("9:16 (Portrait)", 0.6)
check(w % 32 == 0 and h % 32 == 0 and w < h and abs(w * h - 600000) < 60000, "size snaps to 32: %dx%d" % (w, h))
check(grid.clip_frames([5, 5]) % 17 == 5, "clip length on the 17n+5 grid")
wins = grid.scene_windows(5 * ((grid.clip_frames([5, 5, 8]) - 5) // 17) + 2, 100, [5, 5, 8])
check(wins is not None and {x[4] for x in wins} == {0, 1, 2}, "scene windows cover all scenes")

claym = prompts.build_prompt(info(words="x", style="claymation"))
check("[Shot 1] Claymation, stop-motion." in claym and "Live-action" not in claym, "video style replaces the baked-in live-action wording")
anime = prompts.build_prompt(info(words="Jo runs.", style="anime", subjects=[prompts.Subject("Jo", "", ["<Video 1>"], [], 1.0)]))
check("The target video is 2D-animated, anime style." in anime, "Ref2VA style line follows the style")
check(state.parse_state('{"style":"anime"}')["style"] == "anime" and state.parse_state("")["style"] == "live_action", "style saved / default")
check(frame_size("Custom", 0.6, (700, 1000)) == (704, 992), "Custom size is used and snapped to 32")
check(frame_size("Custom", 0.6, (0, 0)) == frame_size("9:16 (Portrait)", 0.6), "Custom without a size does not crash")
check(H3RefModTimeline.INPUT_TYPES()["required"]["aspect_ratio"][0][0] == "9:16 (Portrait)", "node input types build")

# ---- stacking: several RefMod files of one person are one character
gs = refs.group_mods([(FakeMod("billie3"), 1.0), (FakeMod("billie4"), 1.0), (FakeMod("billie5"), 0.8)])
plan = refs.plan_scene([("Billie", "", gs, "jet-black hair with parted bangs, pale blue-green eyes")], has_picture=False)
check(len(plan.subjects) == 1 and plan.subjects[0].tags == ["<Video 1>", "<Video 2>", "<Video 3>"],
      "stacked RefMods: one subject with three tags")
check(plan.subjects[0].strength == 1.0, "a stacked character's retention follows its strongest RefMod")
ref = prompts.build_prompt(info(words="Billie waves.", subjects=plan.subjects))
check("<Subject 1> is Billie, jet-black hair with parted bangs, pale blue-green eyes, the character shown in "
      "<Video 1>, <Video 2> and <Video 3>" in ref and "<Subject 2>" not in ref,
      "appearance goes into subject_definitions, and a stack is not a second subject")
check(state.parse_state('{"cast":[{"name":"A","appearance":"red hair"}]}')["cast"][0]["appearance"] == "red hair",
      "appearance is saved")
print("\nALL OK")
