"""Keep: hold scenes exactly as the last Run made them and redo only the others.

Adapted from ComfyUI-Pixaroma (MIT, (c) 2026 pixaroma): nodes/node_h3_timeline.py (_KeepLast, _keep_latent). See
LICENSE for the notice.

Memory is per node id, in RAM, the newest few nodes only (~190 MB each at 1088 x 1920 x 41 s), and lost when ComfyUI
restarts. The node uses the public functions below; the dictionaries are private.
"""
from __future__ import annotations

from .grid import FPS, audio_at, frames_of, keep_ranges

KEEP_KEY = "h3_refmod_timeline_keep"
_LAST = {}          # node id -> (video latent, audio latent, scene_sig) of its last finished Run
_LAST_MAX = 4
_RUNS = {}          # node id -> finished Runs, for IS_CHANGED
_HELD = {}          # node id -> whether its current Run holds kept scenes


def remember(key, video, audio, sig):
    """Store a finished Run for node `key` (newest last, oldest dropped)."""
    _LAST.pop(key, None)
    _LAST[key] = (video, audio, sig)
    while len(_LAST) > _LAST_MAX:
        _LAST.pop(next(iter(_LAST)))
    _RUNS[key] = _RUNS.get(key, 0) + 1


def run_count(key) -> int:
    return _RUNS.get(key, 0)


def is_holding(key) -> bool:
    return bool(_HELD.get(key))


def apply_keep(latent, key, scenes, keeps, release_tokens):
    """The node's empty latent -> (latent to sample, [scenes held], note for the readout). Without anything to hold the
    latent comes back unchanged."""
    out, held, note = _keep_latent(latent, _LAST.get(key), scenes, keeps, release_tokens) if keeps else (None, [], "")
    _HELD[key] = out is not None
    return (out if out is not None else latent), held, note


class KeepLast:
    """An OUTER_SAMPLE wrapper: remembers what the sampler made (video and sound latents, on the CPU) for the
    Timeline node with this id. Never changes the result; any problem only skips the remembering."""

    def __init__(self, key, sig):
        self.key = key
        self.sig = sig          # what each scene was in this Run (scene_sig): Keep holds only what still matches

    def __call__(self, executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                 disable_pbar=False, seed=None, latent_shapes=None):
        out = executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                       latent_shapes=latent_shapes)
        try:
            import comfy.utils
            parts = comfy.utils.unpack_latents(out, latent_shapes) if latent_shapes and len(latent_shapes) > 1 else [out]
            if len(parts) >= 2 and getattr(parts[0], "ndim", 0) == 5:
                remember(self.key, parts[0].detach().float().cpu(), parts[1].detach().float().cpu(), self.sig)
        except Exception as e:
            print("[H3 RefMod Timeline] could not remember this run for Keep ({}).".format(e))
        return out


def scene_sig(scenes):
    """Where each scene sits and what starts it: Keep may hold a scene only while these are the same as in the
    Run it keeps from (a changed length moves every border after it; a moved or new picture is another scene)."""
    return [(round(float(s["length"]), 3), s["picture"] or "", tuple(s["cast"]), bool(s["cut"]),
             s.get("picmode", "swap")) for s in scenes]


RELEASE_TOKENS = 5         # default blend: 1 chunk, about 0.7 s of a kept scene next to a scene that is made new


def _ramp(vm, am, t0, t1, rising):
    """Soft denoise mask over video tokens [t0, t1) (and the matching sound): 0 -> 1 when `rising`, else 1 -> 0."""
    t0 = max(0, t0)
    n = t1 - t0
    if n <= 0:
        return
    for k in range(n):
        w = (k + 0.5) / n
        vm[:, :, t0 + k] = w if rising else 1.0 - w
    a_lo, a_hi = audio_at(frames_of(t0)), audio_at(frames_of(t1))
    a_hi = min(a_hi, am.shape[-1])
    m = max(1, a_hi - a_lo)
    for k in range(a_lo, a_hi):
        w = (k - a_lo + 0.5) / m
        am[..., k] = w if rising else 1.0 - w


def _secs(tokens):
    return frames_of(tokens) / float(FPS)


def _keep_latent(latent, prev, scenes, keeps, release_tokens=RELEASE_TOKENS):
    """The node's empty AV latent -> (latent with the kept scenes filled from the last Run and held (noise_mask 0,
    video and sound), [the scenes held], note), or (None, [], note) when nothing can be kept. `note` says, per kept
    scene, what was held exactly, what was blended and what was made new, in seconds.

    A scene can be kept even when scenes were added or removed after it, as long as it is the same scene (length,
    picture, characters, cut) and starts on the same frame as in the last Run. Its end may move by the clip's
    rounding when it was, or now is, the last scene (the clip end and a scene border round to the 17-frame grid
    differently): then the part both Runs share is held and the rest of the scene is made new."""
    import torch
    import comfy.nested_tensor
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if prev is None or samples is None or not getattr(samples, "is_nested", False):
        return None, [], "Keep: no earlier Run of this node to keep from (it is lost when ComfyUI restarts), so every scene is made new"
    v, a = samples.unbind()[:2]
    pv, pa = prev[0], prev[1]
    if (tuple(pv.shape[:2]) + tuple(pv.shape[3:]) != tuple(v.shape[:2]) + tuple(v.shape[3:])
            or tuple(pa.shape[:-1]) != tuple(a.shape[:-1])):
        return None, [], "Keep: the last Run was another size, so every scene is made new"
    sig, old = scene_sig(scenes), prev[2]
    lengths = [s["length"] for s in scenes]
    new_r = dict(zip(range(len(sig)), keep_ranges(lengths, v.shape[2], a.shape[-1], range(len(sig)))))
    old_r = dict(zip(range(len(old)), keep_ranges([s[0] for s in old], pv.shape[2], pa.shape[-1], range(len(old)))))
    held, spans, why = [], {}, []
    for i in sorted(keeps):
        if i >= len(sig) or i >= len(old) or sig[i] != old[i]:
            why.append("scene {} changed (length, picture, characters or cut)".format(i + 1))
            continue
        (t0, t1, a0, a1), (o0, o1, oa0, oa1) = new_r[i], old_r[i]
        ends_free = i == len(sig) - 1 or i == len(old) - 1      # an end that is (or was) the clip's end
        if t0 != o0 or a0 != oa0 or (t1 != o1 and not ends_free):
            why.append("scene {} moved (a scene before it changed)".format(i + 1))
            continue
        h1, ha1 = min(t1, o1), min(a1, oa1)
        if h1 - t0 < 2 * max(1, release_tokens):
            why.append("scene {} has too little left in common with the last Run".format(i + 1))
            continue
        held.append(i)
        spans[i] = (t0, t1, a0, h1, ha1)
    if not held:
        if not why:
            return None, [], "Keep: nothing to keep"
        return None, [], "Keep: {}, so {} made new".format("; ".join(why), "it is" if len(why) == 1 else "they are")
    nv, na = v.clone(), a.clone()
    vm, am = torch.ones_like(v), torch.ones_like(a)
    lines = []
    for i in held:
        t0, t1, a0, h1, ha1 = spans[i]
        nv[:, :, t0:h1] = pv[:, :, t0:h1].to(nv)
        vm[:, :, t0:h1] = 0
        na[..., a0:ha1] = pa[..., a0:ha1].to(na)
        am[..., a0:ha1] = 0
        # Where a kept scene meets one that is made new (or its own new tail), give its last / first moments back to
        # the sampler on a ramp (0 = keep, 1 = redo), so the join is a blend and not a hard edge.
        r = release_tokens
        tail_new = h1 < t1 or (i + 1 < len(sig) and (i + 1) not in held and h1 < v.shape[2])
        head_new = i > 0 and (i - 1) not in held
        if r and tail_new:
            _ramp(vm, am, h1 - r, h1, rising=True)
        if r and head_new:
            _ramp(vm, am, t0, t0 + r, rising=False)
        e0 = t0 + (r if head_new else 0)
        e1 = h1 - (r if tail_new else 0)
        parts = ["scene {} held exactly {:.2f}-{:.2f} s".format(i + 1, _secs(e0), _secs(e1))]
        if r and head_new:
            parts.append("blended {:.2f}-{:.2f} s with scene {}".format(_secs(t0), _secs(e0), i))
        if r and tail_new:
            parts.append("blended {:.2f}-{:.2f} s into {}".format(
                _secs(e1), _secs(h1), "scene {}".format(i + 2) if h1 == t1 else "the newly made part"))
        if h1 < t1:
            parts.append("{:.2f}-{:.2f} s made new (the clip end moved)".format(_secs(h1), _secs(t1)))
        lines.append(", ".join(parts))
    note = "Keep: " + "; ".join(lines) + "."
    if why:
        note += "\nNot kept: " + "; ".join(why) + "."
    if len(held) < len(sig):
        note += ("\nSampling still runs over the whole clip (the windows next to a kept scene need the model), so a Run "
                 "takes about as long as without Keep.")
    out = dict(latent)
    out["samples"] = comfy.nested_tensor.NestedTensor((nv, na))
    out["noise_mask"] = comfy.nested_tensor.NestedTensor((vm, am))
    return out, held, note
