"""The model wrapper that samples the whole clip in windows that follow the scenes (Keep is in keep.py).

Adapted from ComfyUI-Pixaroma (MIT, (c) 2026 pixaroma): nodes/node_h3_long_video.py (_Windows) and
nodes/node_h3_timeline.py (_SceneWindows; its Keep half is in keep.py). See LICENSE for the notice.

ComfyUI still samples ONE latent for the whole clip. On every step the transformer runs on overlapping windows of it
(each with its matching slice of the sound) and the window outputs are blended across the overlaps. Here every window
belongs to one scene and reads THAT scene's text embedding, token tags and reference blocks (its RefMods and
picture), so a scene that uses a different set of RefMods really does show different people. Scene 1 is the
sampler's own conditioning.

Differences from Pixaroma's wrapper:
  * a scene's reference blocks REPLACE the sampler's (also when a scene has none), so scene 1's RefMods never leak
    into a scene that does not tick them;
  * no "added person" bookkeeping (RefMods take that role).
"""
from __future__ import annotations

from .grid import (MAX_WINDOW_CHUNKS, cut_borders, cut_weights, frames_of, guide_audio_slice, is_track_ref,
                   place_guide, ramp_weights, scene_windows)

WRAPPER_KEY = "h3_refmod_timeline_windows"


def diffusion_model_kind():
    import comfy.patcher_extension
    return comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL


class _Windows:
    """Blend weights and per-window payloads (Pixaroma's H3 Long Video wrapper, trimmed)."""

    def __init__(self):
        self._told = None
        self._weights = {}

    def _blend(self, wins, device):
        import torch
        key = (tuple(wins), str(device))
        if key not in self._weights:
            wv = ramp_weights([(l0, l1) for l0, l1, _, _ in wins])
            wa = ramp_weights([(a0, a1) for _, _, a0, a1 in wins])
            self._weights = {key: (
                [torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, -1, 1, 1) for w in wv],
                [torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, 1, -1) for w in wa])}
        return self._weights[key]

    def _window_payload(self, payload, l0, l1, a0, a1, audio_t):
        p = dict(payload)
        p.pop("layout", None)      # keyframes are not in its signature: force the rebuild for this window
        f0 = frames_of(l0)
        kfs = None
        if payload.get("keyframes") is not None:
            kfs = []
            for kf in payload["keyframes"]:
                lat, aud = kf.get("latent"), kf.get("audio_latent")
                tokens = (int(lat.shape[2]) if lat.ndim == 5 else 1) if lat is not None else 0
                spot = place_guide(int(kf["resolved_frame_index"]), tokens, l0, l1)
                if spot is None and lat is not None and aud is not None:
                    # its picture is not in this window, but its soundtrack can be: keep the sound alone
                    spot = place_guide(int(kf["resolved_frame_index"]), 0, l0, l1)
                    lat = None
                if spot is None:
                    continue
                t_from, t_to, new_idx = spot
                nk = dict(kf, resolved_frame_index=new_idx)
                if lat is None:
                    nk.pop("latent", None)
                elif (t_from, t_to) != (0, tokens):
                    nk["latent"] = lat[:, :, t_from:t_to]
                if aud is not None:
                    cut = guide_audio_slice(int(kf["resolved_frame_index"]), new_idx, f0, int(aud.shape[-1]), a1 - a0)
                    if cut is None:
                        nk.pop("audio_latent", None)
                    else:
                        nk["audio_latent"] = aud[..., cut[0]:cut[1]]
                if nk.get("latent") is None and nk.get("audio_latent") is None:
                    continue
                kfs.append(nk)
            p["keyframes"] = kfs
        refs = payload.get("refs")
        if refs is not None:
            cut_refs = []
            for r in refs:
                al = r.get("audio_latent")
                if r.get("kind") == "audio" and al is not None and is_track_ref(r.get("ref_audio_t"), audio_t):
                    al = al[..., a0:a1]
                    r = dict(r, audio_latent=al, ref_audio_t=int(al.shape[-1]))
                cut_refs.append(r)
            refs = cut_refs
            p["refs"] = refs
        # the same order model_base.MiniMaxH3.extra_conds uses: keyframes first, then references
        cv = [k["latent"] for k in (kfs or []) if k.get("latent") is not None]
        ca = [k["audio_latent"] for k in (kfs or []) if k.get("audio_latent") is not None]
        cv += [r["latent"] for r in (refs or []) if "latent" in r]
        ca += [r["audio_latent"] for r in (refs or []) if r.get("audio_latent") is not None]
        if "cond_video_latents" in payload or cv:
            p["cond_video_latents"] = cv
        if "cond_audio_latents" in payload or ca:
            p["cond_audio_latents"] = ca
        return p


class SceneWindows(_Windows):
    """The H3 Long Video wrapper with windows that follow the scenes, each window reading its scene's text,
    token tags and references. Scene 1 is the sampler's own conditioning, so its windows run unchanged."""

    def __init__(self, lengths, scene_conds, cuts=(), max_chunks=MAX_WINDOW_CHUNKS, preroll=0):
        super().__init__()
        self.lengths = list(lengths)
        self.cuts = frozenset(cuts or ())       # the scenes that start with a clean cut (scene_windows)
        self.max_chunks = max_chunks            # the longest window (window_chunks)
        self.preroll = preroll                  # chunks a cut scene starts before its border (scene_windows)
        self._priv = {}                         # per window: (noise level, x0, eps) of its own frames across a cut
        self._gones = None                      # (weights, per window: its zero-weight positions), _gone_of
        self.scene_conds = scene_conds          # [(cross_attn, extras) or None] per scene
        self._ctx = {}
        self._warned_batch = False

    def _blend_cut(self, spans, borders, device):
        """_Windows._blend with clean cuts: what two windows share at a cut is split at the border, no blend."""
        import torch
        hv, ha = borders
        key = (tuple(spans), tuple(hv), str(device))
        if key not in self._weights:
            wv = cut_weights([(l0, l1) for l0, l1, _, _ in spans], hv)
            wa = cut_weights([(a0, a1) for _, _, a0, a1 in spans], ha)
            self._weights = {key: (
                [torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, -1, 1, 1) for w in wv],
                [torch.tensor(w, dtype=torch.float32, device=device).view(1, 1, 1, -1) for w in wa])}
        return self._weights[key]

    def _gone_of(self, wv):
        """Per window: the positions it renders only to throw away (blend weight 0: across a clean cut), as an
        index on the weights' device, or None. Worked out once per weight set, so the window loop never waits for
        the GPU to say whether a window has any."""
        if self._gones is None or self._gones[0] is not wv:     # holding wv keeps its id from being reused
            out = []
            for w in wv:
                idx = (w.view(-1) <= 0).nonzero().view(-1)
                out.append(idx if idx.numel() else None)
            self._gones = (wv, out)
        return self._gones[1]

    def _context(self, dm, sc, cond, like):
        key = (sc, str(like.device), str(like.dtype))      # sc = a scene index, or ("later", scene)
        if key not in self._ctx:
            self._ctx[key] = dm.preprocess_text_embeds(cond.to(device=like.device, dtype=like.dtype))
        return self._ctx[key]

    def __call__(self, executor, x, timestep, context, transformer_options=None, **kwargs):
        if transformer_options is None:
            transformer_options = {}
        if not isinstance(x, (list, tuple)) or len(x) != 2 or getattr(x[0], "ndim", 0) != 5:
            return executor(x, timestep, context, transformer_options, **kwargs)
        video, audio = x[0], x[1]
        wins = scene_windows(video.shape[2], audio.shape[-1], self.lengths, self.max_chunks, self.cuts, self.preroll)
        if wins is None:
            return executor(x, timestep, context, transformer_options, **kwargs)
        import torch
        if self._told != video.shape[2]:
            self._told = video.shape[2]
            print("[H3 RefMod Timeline] {} scenes, {} windows{}".format(
                len(self.lengths), len(wins), ", {} clean cuts".format(len(self.cuts)) if self.cuts else ""))
        spans = [w[:4] for w in wins]
        if self.cuts:
            wv, wa = self._blend_cut(spans, cut_borders(video.shape[2], self.lengths, wins, self.cuts), video.device)
        else:
            wv, wa = self._blend(spans, video.device)
        payload = kwargs.get("minimax_payload") or {}
        batch = list(transformer_options.get("cond_or_uncond") or [0])
        own_text = batch == [0]
        if 0 in batch and len(batch) > 1 and not self._warned_batch:
            # positive and negative run as one batch (CFG above 1 with a negative identical in shape): this call
            # cannot swap one row's prompt, so every window would read scene 1. Say so instead of failing silently.
            self._warned_batch = True
            print("[H3 RefMod Timeline] WARNING: the positive and negative are sampled as one batch, so scenes 2 "
                  "and later use scene 1's prompt. Use BasicGuider (CFG 1), or a negative with its own text.")
        dm = getattr(executor, "class_obj", None)
        dm = getattr(dm, "diffusion_model", dm)
        mask_v, mask_a = kwargs.get("denoise_mask"), kwargs.get("audio_denoise_mask")
        # Keep: a window whose every blended position is held (denoise mask 0: a kept scene, Audio Sync's track) is
        # not run at all; the sampler puts the held latent there anyway, so a redo costs only its own windows
        held_v, held_a = _held(mask_v, 2), _held(mask_a, -1)
        sg = transformer_options.get("sigmas")
        sig = float(sg.max()) if torch.is_tensor(sg) and sg.numel() else None     # this step's noise level
        gones = self._gone_of(wv)
        out_v = torch.zeros(video.shape, dtype=torch.float32, device=video.device)
        out_a = torch.zeros(audio.shape, dtype=torch.float32, device=audio.device)
        for k, ((l0, l1, a0, a1, sc), w_v, w_a) in enumerate(zip(wins, wv, wa)):
            if (held_v is not None and held_a is not None
                    and bool(held_v[l0:l1][w_v.view(-1) > 0].all()) and bool(held_a[a0:a1][w_a.view(-1) > 0].all())):
                continue
            ctx, src = context, payload
            entry = self.scene_conds[sc] if own_text and sc < len(self.scene_conds) else None
            if entry is not None and dm is not None and hasattr(dm, "preprocess_text_embeds"):
                cond, extras = entry
                ctx = self._context(dm, sc, cond, context)
                src = dict(payload)
                # this scene's references REPLACE the sampler's (scene 1's), also when it has none
                if extras.get("minimax_refs"):
                    src["refs"] = extras["minimax_refs"]
                else:
                    src.pop("refs", None)
                if extras.get("minimax_token_tags") is not None:
                    src["text_token_tags"] = extras["minimax_token_tags"]
                else:
                    src.pop("text_token_tags", None)
            kw = dict(kwargs)
            kw["minimax_payload"] = self._window_payload(src, l0, l1, a0, a1, audio.shape[-1])
            # Across a clean cut this window renders some of the OTHER scene's frames only to throw them away (its 2
            # tail tokens, a pre-roll). Whatever is there leaks into this scene. MEASURED 10-23: with that scene KEPT
            # (held, mask 0, read by H3 as a finished picture to end on) the redone desk turned into the kept sofa
            # within 0.5 s; held but unmasked, its closer framing still made the desk zoom in; this window's own
            # nearest frame repeated there gave black streaks in the last frames before the cut (seed 111). So
            # there this window keeps its OWN continuation of its shot, stepped from its own predictions as if the
            # scene were made alone (as 4 separate renders were, clean), marked as ordinary frames (1).
            # MEASURED 10-23: a CLONE of each such window + GPU reads in this loop made Full HD (1088 x 1920, Window
            # 5 s) run out of memory on 24 GB, where the loop without them fit. So the model gets a slice of the
            # shared latent as before, those few positions are written IN PLACE and put back right after, and which
            # positions they are is worked out once (_gone_of), so the cut handling adds no waits for the GPU.
            xv = video[:, :, l0:l1]
            gone = gones[k]
            pk = (l0, l1, tuple(transformer_options.get("cond_or_uncond") or [0]))
            saved = None
            if gone is not None and sig is not None:
                saved = xv[:, :, gone].clone()
                prev = self._priv.get(pk)
                if prev is not None and prev[0] > sig:          # a later step of the same sampling
                    xv[:, :, gone] = ((1.0 - sig) * prev[1] + sig * prev[2]).to(xv.dtype)
                else:
                    # the first step: noise of its own, the same with or without Keep. A KEPT neighbour is CLEAN
                    # here even at the first step (core injects held frames at full strength:
                    # model_base.MiniMaxH3.scale_latent_inpaint), so the window's start would differ with Keep
                    seed = int((kw.get("minimax_payload") or {}).get("seed", 0) or 0)
                    g = torch.Generator().manual_seed((seed * 1000003 + l0) % (2 ** 62))
                    n = torch.randn(tuple(saved.shape), generator=g, dtype=torch.float32).to(xv.device)
                    xv[:, :, gone] = (sig * n + (1.0 - sig) * saved.float()).to(xv.dtype)
            if mask_v is not None:
                mv = mask_v[:, :, l0:l1]
                if gone is not None:
                    mv = mv.clone()
                    mv[:, :, gone.to(mv.device)] = 1.0
                kw["denoise_mask"] = mv
            if mask_a is not None:
                kw["audio_denoise_mask"] = mask_a[..., a0:a1]
            o = executor([xv, audio[..., a0:a1]], timestep, ctx, transformer_options.copy(), **kw)
            if saved is not None:
                # flow model: x = (1 - s) x0 + s eps and the output v = eps - x0, so x0 = x - s v, eps = x + (1 - s) v
                xin, vv = xv[:, :, gone].float(), o[0][:, :, gone].float()
                self._priv[pk] = (sig, xin - sig * vv, xin + (1.0 - sig) * vv)
                xv[:, :, gone] = saved                          # the shared latent back as the sampler gave it
            out_v[:, :, l0:l1] += o[0].float() * w_v
            out_a[..., a0:a1] += o[1].float() * w_a.to(audio.device)
            del o
        return [out_v.to(video.dtype), out_a.to(audio.dtype)]


def _held(mask, dim):
    """A denoise mask -> per position along `dim` (time), True where nothing is denoised (all 0), else None."""
    if mask is None or getattr(mask, "is_nested", False) or getattr(mask, "ndim", 0) < 2:
        return None
    try:
        m = mask.movedim(dim, 0)
        return (m.reshape(m.shape[0], -1).amax(dim=1) <= 0).to(mask.device)
    except Exception:
        return None
