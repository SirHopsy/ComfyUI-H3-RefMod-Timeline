"""References for one scene: which RefMods the scene ticks, the <Picture N> / <Video N> / <Audio N> tags they get, the
scene picture, and the encoding of all of it (text encoder presentation + the DiT reference blocks).

The encoding follows `H3 RefMod Text Encode` (ComfyUI-MiniMaxH3Mod) for the RefMods and core's
`MiniMax H3 Reference to Video` for the picture, in ONE call, so the tags the prompt uses are exactly the ones the
text encoder shows to H3. Reference order, as in core: pictures (the scene picture first, then picture-kind
RefMods), then videos, then audios; ordinals are 1-based per kind.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .grid import cut_box, fit_box
from .prompts import Subject

KIND_ORDER = {"image": 0, "video": 1, "audio": 2}
KIND_LABEL = {"image": "Picture", "video": "Video", "audio": "Audio"}


# --------------------------------------------------------------------------------------------- RefMod groups

def _norm(name) -> str:
    n = str(name or "").replace("\\", "/").strip()
    return n[:-len(".safetensors")] if n.lower().endswith(".safetensors") else n


@dataclass
class ModGroup:
    """Every bundle entry that came from one RefMod file (copies and visual/audio components included)."""
    key: str
    entries: List[Tuple[object, float]] = field(default_factory=list)       # (H3RefMod, strength)

    def matches(self, name: str) -> bool:
        want = _norm(name).lower()
        if not want:
            return False
        have = {_norm(self.key).lower()}
        for mod, _ in self.entries:
            have.add(_norm(getattr(mod, "name", "")).lower())
            path = _norm(getattr(mod, "path", "")).lower()
            if path:
                have.add(path)
        return want in have or any(h.endswith("/" + want) for h in have)


def group_mods(mods) -> List[ModGroup]:
    """The loader's flat bundle [(mod, strength), ...] -> one group per RefMod file, in loading order. Strength 0
    rows are skipped like the loader and `H3 RefMod Text Encode` do."""
    groups: Dict[str, ModGroup] = {}
    for item in mods or []:
        try:
            mod, strength = item
            strength = float(strength)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(strength) or strength <= 0:
            continue
        key = _norm(getattr(mod, "name", "")) or "mod{}".format(len(groups) + 1)
        groups.setdefault(key, ModGroup(key)).entries.append((mod, strength))
    return list(groups.values())


def match_cast(cast: List[dict], groups: List[ModGroup]) -> List[Optional[ModGroup]]:
    """cast entry -> its ModGroup (or None: that RefMod is not loaded). By RefMod file name when the UI saved one,
    else (workflows from the earlier node) by position among the loaded RefMods: cast 1 = the first one loaded."""
    out: List[Optional[ModGroup]] = [None] * len(cast)
    taken = set()
    for i, c in enumerate(cast):
        if c.get("mod"):
            for g in groups:
                if id(g) not in taken and g.matches(c["mod"]):
                    out[i] = g
                    taken.add(id(g))
                    break
    free = [g for g in groups if id(g) not in taken]
    for i, c in enumerate(cast):
        if out[i] is None and not c.get("mod") and free:
            out[i] = free.pop(0)
    return out


# --------------------------------------------------------------------------------------------- tag planning

@dataclass
class Entry:
    kind: str
    mod: object            # H3RefMod, or None for the scene picture
    strength: float
    owner: int             # index into the scene's subject list, -1 for the picture
    tag: str = ""


@dataclass
class ScenePlan:
    entries: List[Entry]
    subjects: List[Subject]
    picture_tag: str


def plan_scene(selected: List[tuple], has_picture: bool, mod_scale: float = 1.0) -> ScenePlan:
    """selected = [(name, outfit, group or [groups], appearance="")] per character ticked in the scene -> the ordered
    reference entries and the prompt Subjects carrying their tags. Several groups = one character stacked from
    several RefMod files: one Subject, one tag per entry."""
    entries: List[Entry] = []
    if has_picture:
        entries.append(Entry("image", None, 1.0, -1))
    subjects: List[Subject] = []
    for si, item in enumerate(selected):
        name, outfit, groups = item[0], item[1], item[2]
        appearance = item[3] if len(item) > 3 else ""
        groups = groups if isinstance(groups, (list, tuple)) else [groups]
        subjects.append(Subject(name=name, outfit=outfit, appearance=appearance))
        for mod, strength in [e for g in groups for e in g.entries]:
            kind = getattr(mod, "kind", "image")
            # with a picture, visual RefMods are weakened so the picture leads (a voice RefMod is not)
            scaled = strength * mod_scale if has_picture and kind != "audio" else strength
            if scaled > 0:
                entries.append(Entry(kind, mod, scaled, si))
    entries.sort(key=lambda e: KIND_ORDER.get(e.kind, 0))      # stable: pictures, videos, audios
    count = {"image": 0, "video": 0, "audio": 0}
    picture_tag = ""
    for e in entries:
        count[e.kind] += 1
        e.tag = "<{} {}>".format(KIND_LABEL[e.kind], count[e.kind])
        if e.owner < 0:
            picture_tag = e.tag
        elif e.kind == "audio":
            subjects[e.owner].audio_tags.append(e.tag)
        else:
            s = subjects[e.owner]
            s.strength = e.strength if not s.tags else max(s.strength, e.strength)
            s.tags.append(e.tag)
    return ScenePlan(entries, subjects, picture_tag)


# --------------------------------------------------------------------------------------------- scene pictures

def resolve_picture(name):
    """An input-folder picture name -> its real path, or None. Never outside ComfyUI's input folder."""
    import folder_paths
    if not name or not isinstance(name, str):
        return None
    bare = name.split(" [")[0] if " [" in name else name
    if os.path.isabs(bare) or bare.startswith(("/", "\\")) or (len(bare) > 1 and bare[1] == ":") \
            or ".." in bare.replace("\\", "/").split("/"):
        return None
    try:
        path = os.path.realpath(folder_paths.get_annotated_filepath(name))
        root = os.path.realpath(folder_paths.get_input_directory())
    except Exception:
        return None
    try:
        inside = os.path.commonpath([path, root]) == root
    except ValueError:
        inside = False
    return path if inside and os.path.isfile(path) else None


def load_picture(name, scene_no):
    import numpy as np
    import torch
    import node_helpers
    from PIL import Image, ImageOps
    path = resolve_picture(name)
    if path is None:
        raise ValueError("H3 RefMod Timeline: scene {}'s picture \"{}\" is not in ComfyUI's input folder. Pick it "
                         "again on the node.".format(scene_no, name))
    img = node_helpers.pillow(Image.open, path)
    img = node_helpers.pillow(ImageOps.exif_transpose, img)
    if img.mode == "I":
        img = img.point(lambda i: i * (1 / 255))
    img = img.convert("RGB")
    return torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0)[None]


def pictures_stamp(scenes) -> str:
    """For IS_CHANGED: what each scene picture IS now (its bytes), so a picture replaced under the same name re-runs
    the node. Never raises."""
    import hashlib
    m = hashlib.sha256()
    try:
        seen = []
        for sc in scenes:
            name = sc.get("picture")
            if name and name not in seen:
                seen.append(name)
                m.update(name.encode("utf-8", "replace") + b"\0")
                path = resolve_picture(name)
                if path is None:
                    m.update(b"missing")
                    continue
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        m.update(chunk)
    except Exception as e:
        m.update(repr(e).encode("utf-8", "replace"))
    return m.hexdigest()


def frame_picture(img, w, h, fit, x, y):
    """A scene picture -> exactly the video frame's size: cut to fill at (x, y), or fitted inside with black bars."""
    import torch
    import comfy.utils
    src_h, src_w = int(img.shape[1]), int(img.shape[2])
    s = img.movedim(-1, 1)
    if fit == "fit":
        sw, sh, left, top = fit_box(src_w, src_h, w, h)
        out = torch.zeros((1, 3, h, w), dtype=s.dtype, device=s.device)
        out[:, :, top:top + sh, left:left + sw] = comfy.utils.common_upscale(s, sw, sh, "lanczos", "disabled")
    else:
        sw, sh, left, top = cut_box(src_w, src_h, w, h, x, y)
        out = comfy.utils.common_upscale(s, sw, sh, "lanczos", "disabled")[:, :, top:top + h, left:left + w]
    return out.movedim(1, -1).clamp(0.0, 1.0)


# --------------------------------------------------------------------------------------------- encoding

class SceneEncoder:
    """Encodes scene prompts with their references. RefMod blocks (and the VAE decode the text encoder needs for
    them) are built once per RefMod and strength and shared by every scene."""

    def __init__(self, clip, vae, reference_fps=24.0):
        self.clip, self.vae, self.fps = clip, vae, reference_fps
        self._mod_cache = {}
        self._pic_cache = {}        # id(picture) -> (picture, its VAE latent): a picture carried into later scenes

    def _mod_ref(self, mod, strength):
        key = (id(mod), round(float(strength), 6))
        if key in self._mod_cache:
            return self._mod_cache[key]
        block = mod.ref_block(float(strength))
        block["refmod"] = True
        kind = block["kind"]
        item = {"type": kind}
        if kind != "audio":
            if self.vae is None:
                raise ValueError("Connect the H3 video VAE to present visual RefMods to CLIP.")
            pixels = self.vae.decode(block["latent"])
            if pixels.ndim == 5 and pixels.shape[0] == 1:
                pixels = pixels[0]
            if pixels.ndim != 4 or pixels.shape[-1] != 3 or pixels.shape[0] < 1:
                raise ValueError("H3 video VAE must decode to [1, frames, height, width, 3]; got {}.".format(
                    tuple(pixels.shape)))
            if kind == "image":
                item["data"] = pixels[:1].cpu().clone()
            else:
                # Native H3 presents video at 2 fps; index by timestamps so odd frame rates do not drift.
                times = [i / 2 for i in range(math.ceil(pixels.shape[0] * 2 / self.fps))]
                idx = [min(round(t * self.fps), pixels.shape[0] - 1) for t in times]
                item["data"] = pixels[idx].cpu()
                item["timestamps"] = times
            del pixels
        self._mod_cache[key] = (item, block)
        return item, block

    def encode(self, prompt, plan: ScenePlan, picture=None):
        """-> the scene's CONDITIONING (text embedding + minimax_refs + minimax_token_tags)."""
        items, blocks = [], []
        for e in plan.entries:
            if e.mod is None:
                # frame_picture already made it the video's size, so it goes in as is (core's reference node
                # resizes to the same size here, which leaves it unchanged)
                h, w = int(picture.shape[1]), int(picture.shape[2])
                pic = picture[:1, ..., :3]
                items.append({"type": "image", "data": pic})
                if self.vae is not None:
                    cached = self._pic_cache.get(id(picture))
                    if cached is None or cached[0] is not picture:
                        cached = self._pic_cache[id(picture)] = (picture, self.vae.encode(pic))
                    blocks.append({"kind": "image", "latent_h": h // 16, "latent_w": w // 16, "latent": cached[1]})
            else:
                item, block = self._mod_ref(e.mod, e.strength)
                items.append(item)
                blocks.append(block)
        tokens = self.clip.tokenize(prompt, minimax_ref_items=items)
        cond = self.clip.encode_from_tokens_scheduled(tokens)
        out = []
        for embedding, meta in cond:
            if "minimax_token_tags" not in meta:
                raise ValueError("The CLIP encoder did not return H3 minimax_token_tags. Use the MiniMax H3 text "
                                 "encoder.")
            meta = dict(meta)
            if blocks:
                meta["minimax_refs"] = list(blocks)
            out.append([embedding, meta])
        return out
