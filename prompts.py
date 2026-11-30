"""Scene prompts written to the official MiniMax H3 prompt-writing skill
(https://github.com/MiniMax-AI/MiniMax-H3/tree/main/skills/h3-prompt-writing). Pure text, no torch.

Which of the skill's formats a scene gets:

  * nothing referenced (no RefMod, no picture)        -> T2VA   integrated_multimodal_description (base-en.txt)
  * only a picture that starts the scene              -> I2VA   first-frame instruction + the three core fields
  * any RefMod, or a picture that only sets the look  -> Ref2VA six sections: subject_definitions, summary,
                                                        retention_analysis, detailed_description,
                                                        overall_soundscape, non_diegetic_music (ref-en.txt)

Field names, section order, label rules (<Subject N> / <Picture N> / <Video N> / <Audio N>, same meaning in every
section), `[Shot 1]` without a timestamp, `<d>[Language] ...</d>` dialogue with stable (S1)/(S2) speaker ids and the
fixed retention markers all come from the skill's guides.

Every scene is encoded on its own and sampled over its own part of the clip, so each prompt describes ITS scene as a
one-scene video: `[Shot 1]` first. A scene after the first (without a clean cut) is worded as a later moment of the
same unbroken shot (measured in ComfyUI-Pixaroma: otherwise the people vanish at the border). A user who writes
their own `[Shot 2] At 00:03.000, ...` layout inside a scene keeps it exactly as written.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

# (key, label shown in the editor, phrase used in the prompt). Names follow the skill's style vocabulary (Cinematic,
# live-action, 2D-animated, 3D CG, claymation, watercolor, vintage film) plus the looks people ask for most.
STYLES = (
    ("live_action", "Live-action, cinematic", "live-action, cinematic"),
    ("documentary", "Documentary (natural, handheld)", "live-action documentary, natural light, handheld"),
    ("smartphone", "Smartphone / selfie vlog", "live-action, handheld smartphone footage, social-media vlog look"),
    ("commercial", "Commercial / product", "live-action, polished commercial, clean studio lighting"),
    ("music_video", "Music video", "live-action, stylized music video, dramatic lighting"),
    ("cyberpunk", "Neon cyberpunk", "live-action, cinematic, neon-lit cyberpunk"),
    ("film_noir", "Film noir (black & white)", "live-action, black-and-white film noir, high contrast"),
    ("vintage_film", "Vintage film (35mm)", "vintage film, 35mm grain, faded colors"),
    ("vhs", "Retro VHS camcorder", "vintage VHS camcorder footage, soft analog look"),
    ("anime", "Anime (2D)", "2D-animated, anime style"),
    ("cartoon", "Cartoon (2D)", "2D-animated, hand-drawn cartoon"),
    ("cg3d", "3D CG animation", "3D CG animation, stylized, polished render"),
    ("claymation", "Claymation / stop-motion", "claymation, stop-motion"),
    ("watercolor", "Watercolor painting", "watercolor"),
)
DEFAULT_STYLE = "live_action"


def style_phrase(key) -> str:
    for k, _, phrase in STYLES:
        if k == key:
            return phrase
    return STYLES[0][2]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


DEFAULT_SOUNDSCAPE = "A very faint, soft background tone continues throughout, gentle and unobtrusive."
DEFAULT_MUSIC = "N/A"
DEFAULT_CAMERA = "The camera holds a static shot."

_CAMERA_WORDS = re.compile(r"\b(camera|zoom|push|pull|pan|truck|tilt|pedestal|arc shot|tracking|static shot|pov|"
                           r"roll|shake)\w*", re.I)
_SHOT_MARK = re.compile(r"\[Shot\s*\d+\]", re.I)
_STYLE_START = re.compile(r"(the target video|live-action|cinematic|2d|3d|claymation|watercolor|vintage|animated)",
                          re.I)

RETENTION_LEVELS = ((0.85, "fully_preserved"), (0.55, "partially_preserved"), (0.3, "attribute_transfer"))


def retention_marker(strength: float) -> str:
    """The skill's relationship marker for a RefMod strength (Apply H3 RefMod's own guide: 1.0 fully_preserved,
    0.7 partially_preserved, 0.4 attribute_transfer, 0.15 weak_reference)."""
    for floor, name in RETENTION_LEVELS:
        if strength >= floor:
            return name
    return "weak_reference"


@dataclass
class Subject:
    """One RefMod character used in a scene."""
    name: str                       # what the user called it
    outfit: str = ""
    tags: List[str] = field(default_factory=list)        # e.g. ["<Video 1>"] (one per copy) in reference order
    audio_tags: List[str] = field(default_factory=list)  # <Audio n> of a voice component
    strength: float = 1.0
    label: str = ""                 # "<Subject k>", set by build_prompt
    face_only: bool = False         # a start picture leads: the RefMod only supports the face
    appearance: str = ""            # traits that tell this character apart (hair, eyes, face, marks), optional


@dataclass
class SceneInfo:
    words: str
    seconds: float
    later: bool = False             # a later moment of the same shot (not scene 1, not after a clean cut)
    world: str = ""
    soundscape: str = ""
    music: str = ""
    style: str = DEFAULT_STYLE      # key into STYLES
    picture_tag: str = ""           # "<Picture 1>" when the scene has a look picture, else ""
    picture_is_start: bool = True   # the picture opens this scene (else it only sets the look)
    replace_subject: bool = False   # the picture is only the basis of the scene: its people are replaced by the Subjects
    head_only: bool = False         # the Subjects replace only the head of the person in the picture, all else stays
    subjects: List[Subject] = field(default_factory=list)
    dialogue: list = field(default_factory=list)   # [{"cast": 0-based index into subjects or -1, "text", "lang"}]


def _tidy(s) -> str:
    return " ".join(str(s or "").split())


def _sentence(s) -> str:
    s = _tidy(s)
    if s:
        s = s[0].upper() + s[1:]
    if s and s[-1] not in ".!?:\"'":
        s += "."
    return s


def _join(tags: List[str]) -> str:
    if len(tags) <= 1:
        return tags[0] if tags else ""
    return ", ".join(tags[:-1]) + " and " + tags[-1]


def _name_pattern(name: str):
    name = (name or "").strip()
    return re.compile(r"(?<![\w<])" + re.escape(name) + r"(?![\w>])", re.I) if name else None


def _scene_text(info: SceneInfo, subjects: List[Subject]) -> str:
    """The user's words with RefMod names swapped for their <Subject N> labels (the skill: labels sit where the
    subject appears). A scene whose words name nobody still has to say who does it."""
    w = _tidy(info.words)
    if not w:
        if not subjects:
            return ""
        names = _join([s.label for s in subjects])
        return names + (" move" if len(subjects) > 1 else " moves") + " lightly and naturally in place."
    named = False
    for s in subjects:
        pat = _name_pattern(s.name)
        if pat and pat.search(w):
            w = pat.sub(s.label, w)
            named = True
    if subjects and not named:
        first = w.split(" ", 1)[0]
        lead = first.strip(",.;:!?").lower()
        if len(subjects) == 1 and lead in ("she", "he", "they"):
            w = subjects[0].label + w[len(first):]
        elif len(subjects) == 1 and w[0] not in "<[":
            w = subjects[0].label + " " + w[0].lower() + w[1:]
        elif len(subjects) > 1:
            w = _sentence(w) + " " + _join([s.label for s in subjects]) + " are in the frame."
    return _sentence(w)


def _dialogue_text(info: SceneInfo, subjects: List[Subject]) -> str:
    """Speakers get stable ids in the order of their first vocal event; the id sits outside <d>, the words inside,
    verbatim."""
    out, ids = [], {}
    for d in info.dialogue:
        text = _tidy(d.get("text"))
        if not text:
            continue
        who = d.get("cast", -1)
        key = who if isinstance(who, int) and 0 <= who < len(subjects) else -1
        ids.setdefault(key, len(ids) + 1)
        sid = "(S{})".format(ids[key])
        lang = _tidy(d.get("lang")) or "English"
        if key >= 0:
            s = subjects[key]
            voice = " in the voice timbre of " + _join(s.audio_tags) if s.audio_tags else ""
            out.append("{} {} says{}: <d>[{}] {}</d>".format(s.label, sid, voice, lang, text))
        else:
            out.append("A speaker {} says: <d>[{}] {}</d>".format(sid, lang, text))
    return " ".join(out)


def _body(info: SceneInfo, subjects: List[Subject], ref_mode: bool) -> str:
    """`[Shot 1] ...` (or the user's own [Shot n] layout, kept as written)."""
    text = _scene_text(info, subjects)
    dialogue = _dialogue_text(info, subjects)
    own_shots = bool(_SHOT_MARK.search(text))
    parts = []
    if ref_mode:
        # the outfit field is stated where the character first appears in the action
        for s in subjects:
            if s.outfit and s.label in text:
                text = text.replace(s.label, "{}, wearing {},".format(s.label, _tidy(s.outfit).rstrip(".,")), 1)
                text = text.replace(",, ", ", ").replace(",.", ".")
        for s in subjects:
            if s.label not in text and s.label not in dialogue:
                parts.append("{} is in the frame{}.".format(
                    s.label, ", wearing " + _tidy(s.outfit).rstrip(".") if s.outfit else ""))
    elif info.world:
        parts.append(_sentence(info.world))
    if info.later:
        parts.append("This is a later moment of the same unbroken shot: it picks up exactly where the moment before "
                     "left off, with the same setting, framing, lighting and positions.")
    if text:
        parts.append(text)
    if dialogue:
        parts.append(dialogue)
    if not own_shots and not _CAMERA_WORDS.search(text + " " + dialogue):
        parts.append(DEFAULT_CAMERA)
    body = " ".join(p for p in parts if p)
    if own_shots and body.lstrip().startswith("[Shot"):
        return body
    return "[Shot 1] " + body


def _soundscape(info: SceneInfo) -> str:
    return _tidy(info.soundscape) or DEFAULT_SOUNDSCAPE


def _music(info: SceneInfo) -> str:
    return _tidy(info.music) or DEFAULT_MUSIC


def _style_line(info: SceneInfo) -> str:
    """Ref2VA: the style opening, one or two sentences BEFORE [Shot 1]."""
    world = _tidy(info.world)
    base = "The target video is {}.".format(style_phrase(info.style))
    return base + " " + _sentence(world) if world else base


def build_t2va(info: SceneInfo) -> str:
    body = _body(info, [], False)
    if not re.match(r"\[Shot 1\]\s*" + _STYLE_START.pattern, body, re.I):
        body = body.replace("[Shot 1] ", "[Shot 1] {}. ".format(_cap(style_phrase(info.style))), 1)
    return ("integrated_multimodal_description: {}\n\noverall_soundscape: {}\n\nnon_diegetic_music: {}"
            ).format(body, _soundscape(info), _music(info))


def build_i2va(info: SceneInfo) -> str:
    pic = info.picture_tag
    body = _body(info, [], False).replace(
        "[Shot 1] ", "[Shot 1] {}, the scene shown in {} continues as supplied, preserving its subjects, "
        "appearance, clothing, composition and layout. ".format(_cap(style_phrase(info.style)), pic), 1)
    return ("For the target video, at 0.00 seconds into the target video, {} (from [Shot 1]) is fully referenced.\n\n"
            "integrated_multimodal_description: {}\n\noverall_soundscape: {}\n\nnon_diegetic_music: {}"
            ).format(pic, body, _soundscape(info), _music(info))


def _who(s: Subject, fallback: str) -> str:
    """The subject's name for subject_definitions, with its appearance traits when given (the distinguishing
    features the skill asks for, so two similar characters do not blend)."""
    look = _tidy(s.appearance).rstrip(".,;")
    return (s.name or fallback) + (", " + look if look else "")


def build_ref2va(info: SceneInfo) -> str:
    subjects = info.subjects
    for n, s in enumerate(subjects, 1):
        s.label = "<Subject {}>".format(n)
    # head swap: the picture is NOT presented as a first frame to keep (the model would keep its face too); it is the
    # body / setting reference, and the head comes only from the RefMod
    head = bool(info.head_only and info.picture_tag and subjects)
    start = bool(info.picture_tag) and info.picture_is_start and not head
    env = "<Subject {}>".format(len(subjects) + 1) if info.picture_tag and not info.picture_is_start and not head else ""
    voiced = any(s.audio_tags for s in subjects)

    defs, ret = [], []
    if head:
        look = _tidy(info.world).rstrip(".")
        defs.append("{} is the body, pose, clothing, setting and composition reference for [Shot 1]{}. The face and "
                    "head of the person shown in {} are not used: they are replaced.".format(
                        info.picture_tag, ", showing " + look if look else "", info.picture_tag))
    if start:
        look = _tidy(info.world).rstrip(".")
        defs.append("{} is the first frame of [Shot 1]{}.".format(
            info.picture_tag,
            ", showing " + look if look else ", defining the composition, setting and lighting of the opening"))
    for s in subjects:
        s.face_only = (start or head) and bool(s.tags)
    for s in subjects:
        dress = ", wearing " + _tidy(s.outfit).rstrip(".") if s.outfit else ""
        if s.tags and head:
            keep = "body, pose, hands" + ("" if s.outfit else ", clothing") + ", setting, lighting and framing"
            defs.append("{} is {}: {}'s face, hair and head are exactly those of {}, never those of the person shown "
                        "in {}. {} has the {} of {}{}.".format(
                            s.label, _who(s, s.label), s.name or "the character", _join(s.tags), info.picture_tag,
                            s.name or "The character", keep, info.picture_tag,
                            ", except for wearing " + _tidy(s.outfit).rstrip(".") if s.outfit else ""))
        elif s.tags and s.face_only:
            keep = "body, pose and surroundings" if s.outfit else "body, pose, clothing and surroundings"
            defs.append("{} is {}, the person shown in {}, keeping their {} exactly as in {}{}; {} supplies only "
                        "their face and identity.".format(
                            s.label, _who(s, s.label), info.picture_tag, keep, info.picture_tag,
                            ", but wearing " + _tidy(s.outfit).rstrip(".") if s.outfit else "", _join(s.tags)))
        elif s.tags:
            defs.append("{} is {}, the character shown in {}, following the reference's face, hair, body and "
                        "proportions{}.".format(s.label, _who(s, s.label), _join(s.tags), dress))
        else:
            defs.append("{} is {}{}.".format(s.label, _who(s, "a character"), dress))
        for a in s.audio_tags:
            defs.append("{} is the voice-timbre reference for {}.".format(a, s.label))
    if env and info.replace_subject and subjects:
        defs.append("{} is the setting and composition shown in {}, with its framing, surroundings, lighting and "
                    "colors. Anyone shown in {} is not in the video: {} {} their place, with their own faces, "
                    "hair and bodies.".format(env, info.picture_tag, info.picture_tag,
                                              _join([s.label for s in subjects]),
                                              "takes" if len(subjects) == 1 else "take"))
    elif env:
        defs.append("{} is the setting and composition shown in {}, with its framing, surroundings, lighting and "
                    "colors.".format(env, info.picture_tag))

    kinds = (["keyframe completion"] if start else []) + ["reference generation"] + (
        ["audio reference"] if voiced else [])
    who = _join([s.label for s in subjects]) or "the scene"
    where = " in {}".format(env) if env else (", starting from {}".format(info.picture_tag) if start else (
        ", with the body and setting of {}".format(info.picture_tag) if head else ""))
    summary = "[{}] The target video shows {}{}{}, told in one shot.".format(
        " + ".join(kinds), who, where,
        ", with their voices following their audio references" if voiced else "")

    if start:
        ret.append("{} ([Shot 1] first frame): fully_preserved - the supplied image remains the composition anchor, "
                   "retaining its framing, viewpoint, setting and lighting.".format(info.picture_tag))
    if head:
        ret.append("{} (appears in [Shot 1]): partially_preserved - the body, pose, hands, {}setting, lighting and "
                   "framing are retained; the face and head of the person are not retained.".format(
                       info.picture_tag, "" if any(s.outfit for s in subjects) else "clothing, "))
    for s in subjects:
        marker = retention_marker(s.strength)
        if s.face_only and head:
            ret.append("{} (appears in [Shot 1]): fully_preserved - {}'s face, hair and head follow {} and replace "
                       "the head of the person in {}.".format(
                           s.label, s.name or "the character", _join(s.tags), info.picture_tag))
            continue
        if s.face_only:
            ret.append("{} (appears in [Shot 1]): fully_preserved - the body, pose, {}and surroundings of {} "
                       "are retained, with {}'s face following {}.".format(
                           s.label, "" if s.outfit else "clothing, ", info.picture_tag, s.name or "the character",
                           _join(s.tags)))
            continue
        ret.append("{} (appears in [Shot 1]): {} - {}'s identity{} {}retained.".format(
            s.label, marker, s.name or "the character", " and outfit" if s.outfit else "",
            ("are " if s.outfit else "is ") + ("" if marker == "fully_preserved" else "largely ")))
        for a in s.audio_tags:
            ret.append("{}: reference - the voice timbre guides {} without copying the original signal.".format(
                a, s.label))
    if env:
        ret.append("{} (appears in [Shot 1]): fully_preserved - the framing, surroundings, lighting and colors of "
                   "{} are retained.".format(env, info.picture_tag))

    body = _body(info, subjects, True)
    if env:
        body = body.replace("[Shot 1] ", "[Shot 1] The scene takes place in {}. ".format(env), 1)
    elif head:
        body = body.replace("[Shot 1] ", "[Shot 1] The shot shows {}'s body and setting as in {}, with {} in place "
                            "of the original person's head. ".format(
                                subjects[0].label if len(subjects) == 1 else "the subjects", info.picture_tag,
                                "their own head" if len(subjects) == 1 else "their own heads"), 1)
    elif start:
        body = body.replace("[Shot 1] ", "[Shot 1] The shot begins from {}. ".format(info.picture_tag), 1)

    return ("subject_definitions:\n{}\n\nsummary:\n{}\n\nretention_analysis:\n{}\n\ndetailed_description:\n{}\n{}\n\n"
            "overall_soundscape:\n{}\n\nnon_diegetic_music:\n{}").format(
        "\n".join(defs), summary, "\n".join(ret), _style_line(info), body, _soundscape(info), _music(info))


def build_prompt(info: SceneInfo) -> str:
    """The scene's prompt in the right one of the skill's formats."""
    if info.subjects or (info.picture_tag and not info.picture_is_start):
        return build_ref2va(info)
    if info.picture_tag:
        return build_i2va(info)
    return build_t2va(info)
