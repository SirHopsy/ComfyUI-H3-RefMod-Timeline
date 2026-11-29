"""Runs H3RefModTimeline.run() end to end with mock clip / vae / model / RefMods, inside ComfyUI's own Python:

  <ComfyUI python> -I tests/test_run_mock.py <path to ComfyUI folder containing main.py>

No models and no GPU: it checks the wiring (tags, per-scene references, latent size, outputs, wrappers), not the video.
"""
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, sys.argv[1])

import torch  # noqa: E402

spec = importlib.util.spec_from_file_location("h3tr", os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT])
pkg = importlib.util.module_from_spec(spec)
sys.modules["h3tr"] = pkg
spec.loader.exec_module(pkg)
from h3tr.nodes import H3RefModTimeline  # noqa: E402


class Mod:
    def __init__(self, name, kind):
        self.name, self.kind, self.path = name, kind, name
        self.latent = torch.zeros(1, 24, 1 if kind == "image" else 2, 4, 4)

    def ref_block(self, strength):
        return {"kind": self.kind, "latent": self.latent, "latent_h": 4, "latent_w": 4, "latent_t": self.latent.shape[2],
                "strength": strength}


class Clip:
    def __init__(self):
        self.calls = []

    def tokenize(self, prompt, minimax_ref_items=None):
        self.calls.append((prompt, [i["type"] for i in minimax_ref_items]))
        return prompt

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 8), {"minimax_token_tags": ["t"]}]]


class Vae:
    def decode(self, z):
        return torch.zeros(1, 3, 64, 64, 3)

    def encode(self, px):
        return torch.zeros(1, 24, 1, px.shape[1] // 16, px.shape[2] // 16)


class Model:
    def __init__(self):
        self.wrappers = []

    def clone(self):
        return self

    def remove_wrappers_with_key(self, *a):
        pass

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.append((key, fn))


timeline = json.dumps({
    "world": "a sunlit cafe", "soundscape": "", "music": "",
    "cast": [{"name": "Jo", "outfit": "a red top", "mod": "Jo"}, {"name": "Mika", "outfit": "", "mod": "Mika"}],
    "scenes": [
        {"length": 5, "words": "Jo sips coffee.", "cast": [1], "dialogue": [], "cut": False, "keep": False, "off": False},
        {"length": 5, "words": "Mika walks in and says hi.", "cast": [2], "dialogue": [{"cast": 2, "text": "Hi Jo!", "lang": "English"}],
         "cut": False, "keep": False, "off": False},
        {"length": 5, "words": "Empty room.", "cast": [], "dialogue": [], "cut": True, "keep": False, "off": False},
        {"length": 5, "words": "skipped", "cast": [], "dialogue": [], "cut": False, "keep": False, "off": True},
    ],
    "window": 0, "preroll": 0})

mods = [(Mod("Jo", "video"), 0.9), (Mod("Mika", "image"), 0.7)]
clip, model = Clip(), Model()
out = H3RefModTimeline().run(model, clip, Vae(), "9:16 (Portrait)", 0.6, timeline, mods=mods, unique_id="1")
m, positive, latent, seconds, prompts, w, h = out["result"]

assert len(clip.calls) == 3, "one encode per active scene (the off scene is skipped): %d" % len(clip.calls)
assert clip.calls[0][1] == ["video"] and clip.calls[1][1] == ["image"] and clip.calls[2][1] == [], clip.calls
assert "minimax_refs" in positive[0][1] and len(positive[0][1]["minimax_refs"]) == 1
assert "<Video 1>" in prompts and "<Picture 1>" in prompts and "skipped" not in prompts
assert "[keyframe completion" not in prompts, "no picture used"
assert "integrated_multimodal_description:" in prompts.split("=== Scene 3")[1], "scene with nobody ticked is plain T2VA"
assert latent["samples"].is_nested
assert w % 32 == 0 and h % 32 == 0 and abs(seconds - 15.04) < 0.2, (w, h, seconds)
conds = model.wrappers[0][1].scene_conds
assert conds[0] is None and conds[1][1]["minimax_refs"][0]["kind"] == "image" and "minimax_refs" not in conds[2][1]
assert out["ui"]["h3_refmod_timeline"][0]["seconds"] == round(seconds, 2)
# master switch: RefMods off -> the same timeline is made without any reference
off_tl = json.dumps({**json.loads(timeline), "refmods_off": True})
clip2 = Clip()
out2 = H3RefModTimeline().run(Model(), clip2, Vae(), "9:16 (Portrait)", 0.6, off_tl, mods=mods, unique_id="2")
assert all(c[1] == [] for c in clip2.calls), clip2.calls
assert "<Video" not in out2["result"][4] and "<Picture" not in out2["result"][4]
assert "minimax_refs" not in out2["result"][1][0][1]
# Keep: scene 1 made alone, then a scene is added after it and scene 1 is kept -> only scene 2 is redone
from h3tr import keep  # noqa: E402
one = json.dumps({"cast": [], "scenes": [{"length": 5, "words": "a", "cast": [], "dialogue": [], "keep": True}]})
r1 = H3RefModTimeline().run(Model(), Clip(), Vae(), "9:16 (Portrait)", 0.6, one, unique_id="k")
v1, a1 = r1["result"][2]["samples"].unbind()[:2]
keep.remember("k", torch.ones_like(v1), torch.ones_like(a1), keep.scene_sig(
    [{"length": 5, "picture": None, "cast": [], "cut": False}]))
two = json.dumps({"cast": [], "keep_blend": 2,
                  "scenes": [{"length": 5, "words": "a", "cast": [], "dialogue": [], "keep": True},
                             {"length": 5, "words": "b", "cast": [], "dialogue": []}]})
r2 = H3RefModTimeline().run(Model(), Clip(), Vae(), "9:16 (Portrait)", 0.6, two, unique_id="k")
lat2 = r2["result"][2]
assert "noise_mask" in lat2, "scene 1 is kept after a scene was added"
vm = lat2["noise_mask"].unbind()[0]
assert float(vm[:, :, :20].max()) == 0.0 and float(vm[:, :, -5:].min()) == 1.0, "kept part held, new scene free"
border = 5 * 7                       # scene 1 ends on chunk 7
ramp = [float(vm[0, 0, 0, 0, 0]) for _ in (0,)] + [float(vm[0, 0, k, 0, 0]) for k in range(border - 10, border)]
assert ramp[1] < 0.2 and ramp[-1] > 0.8 and ramp[1:] == sorted(ramp[1:]), "kept scene is released on a ramp at the join: %s" % ramp
assert float(lat2["samples"].unbind()[0][:, :, :5].mean()) == 1.0, "kept frames copied from the last Run"
note = r2["ui"]["h3_refmod_timeline"][0]["keep"]
assert "scene 1 held exactly 0.00-" in note and "blended" in note and "into scene 2" in note, note
assert "Sampling still runs over the whole clip" in note, note


def keep_after_adding(first_len, blend):
    """Run one scene of first_len s, then add a 5 s scene after it with scene 1 kept -> (latent, note, old tokens)."""
    uid = "k%g_%d" % (first_len, blend)
    sc1 = {"length": first_len, "words": "a", "cast": [], "dialogue": [], "keep": True}
    r = H3RefModTimeline().run(Model(), Clip(), Vae(), "9:16 (Portrait)", 0.6,
                               json.dumps({"cast": [], "scenes": [sc1]}), unique_id=uid)
    v, a = r["result"][2]["samples"].unbind()[:2]
    keep.remember(uid, torch.ones_like(v), torch.ones_like(a), keep.scene_sig(
        [{"length": first_len, "picture": None, "cast": [], "cut": False}]))
    r = H3RefModTimeline().run(Model(), Clip(), Vae(), "9:16 (Portrait)", 0.6, json.dumps(
        {"cast": [], "keep_blend": blend, "scenes": [sc1, {"length": 5, "words": "b", "cast": [], "dialogue": []}]}),
        unique_id=uid)
    return r["result"][2], r["ui"]["h3_refmod_timeline"][0]["keep"], v.shape[2]


# Keep across the clip-end rounding: these lengths end one chunk later as a border than as the clip's end
for L in (5.5, 7.5, 9, 11, 14):
    lat, note, old_t = keep_after_adding(L, 1)
    assert "noise_mask" in lat, "scene 1 (%g s) is kept after a scene was added: %s" % (L, note)
    vm = lat["noise_mask"].unbind()[0]
    assert float(vm[:, :, :old_t - 5].max()) == 0.0, "the part both Runs share is held (%g s)" % L
    assert float(vm[:, :, old_t:old_t + 3].min()) == 1.0, "the sliver past the old clip end is made new (%g s)" % L
    assert "made new (the clip end moved)" in note, note
# keep blend off: a hard join, the whole kept scene held
lat, note, old_t = keep_after_adding(5, 0)
vm = lat["noise_mask"].unbind()[0]
assert float(vm[:, :, :35].max()) == 0.0 and float(vm[:, :, 35:].min()) == 1.0, "no blend with keep blend off"
assert "blended" not in note, note
# default blend is 1 chunk = 5 tokens
lat, note, old_t = keep_after_adding(5, 1)
vm = lat["noise_mask"].unbind()[0]
assert float(vm[:, :, :30].max()) == 0.0 and 0.0 < float(vm[0, 0, 32, 0, 0]) < 1.0, "0.7 s blend by default"
# no earlier Run: the note says why
r = H3RefModTimeline().run(Model(), Clip(), Vae(), "9:16 (Portrait)", 0.6, one, unique_id="fresh")
assert "no earlier Run" in r["ui"]["h3_refmod_timeline"][0]["keep"]

# A picture carries into a blending scene but not across a clean cut
from h3tr import nodes as h3nodes  # noqa: E402
h3nodes.load_picture = lambda name, scene_no: torch.zeros(1, 64, 64, 3)
h3nodes.frame_picture = lambda img, w, h, fit, x, y: torch.zeros(1, h, w, 3)
pic_tl = json.dumps({"cast": [], "scenes": [
    {"length": 5, "words": "a", "cast": [], "dialogue": [], "picture": "start.png"},
    {"length": 5, "words": "b", "cast": [], "dialogue": []},
    {"length": 5, "words": "c", "cast": [], "dialogue": [], "cut": True}]})
clip3 = Clip()
r = H3RefModTimeline().run(Model(), clip3, Vae(), "9:16 (Portrait)", 0.6, pic_tl, unique_id="p")
assert [c[1] for c in clip3.calls] == [["image"], ["image"], []], clip3.calls
assert "integrated_multimodal_description:" in r["result"][4].split("=== Scene 3")[1], "a cut starts without the picture"

# Dialogue from a character who is not ticked is flagged
dlg_tl = json.dumps({"cast": [{"name": "Jo", "outfit": "", "mod": "Jo"}], "scenes": [
    {"length": 5, "words": "a", "cast": [], "dialogue": [{"cast": 1, "text": "Hi", "lang": "English"}]}]})
r = H3RefModTimeline().run(Model(), Clip(), Vae(), "9:16 (Portrait)", 0.6, dlg_tl, mods=mods, unique_id="d")
assert "dialogue from Jo, who is not ticked" in r["ui"]["h3_refmod_timeline"][0]["info"][0], r["ui"]
# Stacking: three RefMod files named "Billie" are one character; Mika is the second
stack_mods = [(Mod("billie3", "video"), 1.0), (Mod("billie4", "video"), 1.0), (Mod("billie5", "video"), 0.8),
              (Mod("mika", "image"), 1.0)]
stack_tl = json.dumps({"cast": [
    {"name": "Billie", "outfit": "a dark hoodie", "appearance": "jet-black hair with parted bangs", "mod": "billie3"},
    {"name": "Billie", "outfit": "", "mod": "billie4"}, {"name": "billie", "outfit": "", "mod": "billie5"},
    {"name": "Mika", "outfit": "", "appearance": "wavy blonde hair", "mod": "mika"}],
    "scenes": [{"length": 5, "words": "Billie sits on the screen left, Mika on the screen right.", "cast": [1, 2, 3, 4],
                "dialogue": [{"cast": 3, "text": "Hi!", "lang": "English"}]}]})
clip4 = Clip()
r = H3RefModTimeline().run(Model(), clip4, Vae(), "9:16 (Portrait)", 0.6, stack_tl, mods=stack_mods, unique_id="s")
sp = r["result"][4]
assert clip4.calls[0][1] == ["image", "video", "video", "video"], clip4.calls
assert ("<Subject 1> is Billie, jet-black hair with parted bangs, the character shown in <Video 1>, <Video 2> and "
        "<Video 3>") in sp and "wearing a dark hoodie" in sp, sp
assert "<Subject 2> is Mika, wavy blonde hair, the character shown in <Picture 1>" in sp and "<Subject 3>" not in sp, sp
assert "<Subject 1> (S1) says" in sp, "a line given to any of Billie's files is Billie's"
assert r["ui"]["h3_refmod_timeline"][0]["info"][0].startswith("scene 1: 2 character(s)"), r["ui"]
print(prompts)
print("\nRUN OK:", w, h, seconds)
