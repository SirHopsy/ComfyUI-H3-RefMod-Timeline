# ComfyUI-H3-RefMod-Timeline

A ComfyUI node for making one longer MiniMax H3 video out of several scenes, with RefMod characters.

You write the video as a timeline. Each scene has its own length, a few words about what happens, optional dialogue, an optional picture, and a tick box for each character who is in it. The node writes a proper H3 prompt for every scene, attaches the right references, and samples the whole clip so each scene follows its own prompt.

It is based on the H3 Timeline node from ComfyUI-Pixaroma, reworked to take RefMods.

![The H3 RefMod Timeline node: Video Settings, Global Prompts & Sound, RefMods and a one-scene Timeline](screenshots/RefMod%20Timeline%20Node.png)

## What it does

- Takes a list of scenes and builds one video from them in a single run.
- Works as plain text to video when there are no RefMods and no pictures.
- Has a master On/Off switch for RefMods, so it can be used without them even with a loader connected.
- Detects the RefMods loaded by a "Load H3 RefMods" node, lets you name each one and add an outfit and appearance, and lets you choose per scene who appears. Several RefMods of one person can be stacked into one character.
- Accepts a picture per scene, with a mode for what the picture is for: plain image to video, or a basis for the scene where the RefMods replace the character or only the head (see Picture mode).
- Writes each scene's prompt in the official MiniMax H3 prompt format.
- Keeps scenes you like: tick keep, change the seed, and only the other scenes are made again.
- Lets you pick portrait or landscape, a ratio, megapixels or a custom size, and a video style (live-action, documentary, anime, claymation and so on).

## Dependencies

- ComfyUI with MiniMax H3 support. It needs `comfy_extras/nodes_minimax_h3.py`, which ships with ComfyUI 0.42 and newer. Developed against 0.46.3 with frontend 1.59.
- ComfyUI-MiniMaxH3Mod, for the "Load H3 RefMods" node and the RefMod files themselves: https://github.com/Luisacaotica/ComfyUI-MiniMaxH3Mod
- The MiniMax H3 reference-to-video diffusion model, the MiniMax H3 Qwen3-VL text encoder and the MiniMax H3 video and audio VAEs. This node does not load models itself, so you wire in whatever your H3 workflow already uses.
- Only needed if you want RefMods: some RefMod files, made with ComfyUI-MiniMaxH3Mod.

There are no extra Python packages. It uses torch, numpy and Pillow, which ComfyUI already has.

## Install

Clone this repository into `ComfyUI/custom_nodes/`, then restart ComfyUI and refresh the browser:

```
cd ComfyUI/custom_nodes
git clone https://github.com/SirHopsy/ComfyUI-H3-RefMod-Timeline
```

The node is called "H3 RefMod Timeline" and is under MiniMax-H3 / timeline.

## Example workflows

The `example_workflows` folder has three workflows. They also show up in ComfyUI's template browser under this node pack.

- `H3 RefMod Timeline.json`: the timeline node wired to the H3 model, a RefMod loader, a 4 step turbo LoRA and the sampler, with one empty scene to start from. Pick your own RefMod in the loader, since the one named there is not included. Besides this node and ComfyUI-MiniMaxH3Mod it uses ComfyUI-KJNodes (Set and Get, live preview, the SageAttention patch), rgthree-comfy (Power Lora Loader) and ComfyUI-Pixaroma (Save Video). The SageAttention patch needs sageattention installed; bypass it if you do not have it. The model loaders look in an `H3` subfolder, so point them at wherever your files are.
- `MM RefMod Image Pack - by LoRAtech.json`: makes a RefMod file from 5 to 8 photos of a character, in seconds and without training. Needs ComfyUI-MiniMaxH3Mod.
- `MM RefMod T2V - by LoRAtech.json`: a single-clip RefMod text to video workflow, without the timeline node, for comparison or for quick one-shot clips. Needs ComfyUI-MiniMaxH3Mod, ComfyUI-KJNodes, rgthree-comfy and ComfyUI-VideoHelperSuite.

## Models

These are the official MiniMax H3 files from Comfy-Org. Put each in the folder shown and restart ComfyUI.

- Diffusion model (`models/diffusion_models`): [minimax_h3_ref2va_pruned_int8_convrot.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors)
- Text encoder (`models/text_encoders`): [qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors)
- Video VAE (`models/vae`): [minimax_h3_video_vae_fp16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors)
- Audio VAE (`models/vae`): [minimax_h3_audio_vae_fp32.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors)
- Turbo LoRA, optional (`models/loras`): [minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors)
- Live preview decoder, optional (`models/vae_approx`): [taeh3.safetensors](https://huggingface.co/Kijai/MiniMax-H3-TAE/resolve/main/vae_approx/taeh3.safetensors)

RefMods go in `models/refmods`.

## Wiring

Connect model, clip and vae the same way you would for an H3 sampler. Connect the "Load H3 RefMods" output to `mods` if you want characters (it is optional). The outputs are:

- model, positive and latent: send these to your sampler.
- seconds, width and height: the final length and size, for anything downstream that needs them.
- prompts: the final prompt of every scene, as text, so you can check what the model is being told.

Use BasicGuider (CFG 1), as the example does. Do not also run the same RefMods through "Apply H3 RefMod" or "H3 RefMod Text Encode". This node attaches them itself, and doing it twice injects the character twice.

## The editor

Video Settings. Portrait or landscape, then a ratio from that orientation's list, megapixels, and the resulting width x height. Typing a different width or height switches the ratio to Custom. Sizes snap to multiples of 32. The video style dropdown changes the look wording used in every prompt.

Global Prompts & Sound. Three buttons: Scene, Ambient and Music. Each is a switch: green means on and shows its text box, which applies to every scene; grey means off, the box is hidden and its text is not used (it is kept for when you switch it back on). Scene is the shared look and setting, Ambient is background sound, Music is the score. The Scene text is left out of a scene whose picture is in one of the two replace modes (with ticked characters), because the picture already sets the setting and a written description of it would pull toward the picture's face. Ambient and Music still apply.

RefMods. Every RefMod loaded by the connected loader shows up here. Give each a name (it defaults to the file name), and optionally an outfit and an appearance. A slot set to (none) or to strength 0 is not listed.

- Appearance is a few distinguishing traits (hair, eyes, face shape, tattoos) that go into the character's definition in the prompt. It matters most when two characters look alike, because generic descriptions let H3 blend their faces. Saying where each one is in the scene text (screen left, screen right) helps too.
- Stacking: several RefMod files of the same person, for example three made from different photo sets at strengths 1.0, 1.0 and 0.8, give a stronger likeness than one. Give them the same name and they become one character: one tick per scene, one speaker in the dialogue list, and one `<Subject N>` in the prompt carrying all their references. A body-shape RefMod named after the person joins that character the same way. Fill in outfit and appearance on one of the files.

Timeline. Each scene has:

- a length in seconds (4 or more)
- a text box for what happens. Use a character's name and it becomes the right reference in the prompt.
- a tick box per character. The label is the character's current name and changes as you rename them.
- an optional picture, uploaded from the node, with a picture mode dropdown (see Picture mode). The Crop button next to Upload/Replace (greyed out until a picture is added) opens a small editor: a box with the shape of the selected video size that you drag over the picture to choose what is used, a Center button, and a fill (crop) / fit (bars) choice (fit keeps the whole picture and adds black bars). A scene without a picture says when it uses an earlier scene's picture. In image to video mode the scene's character ticks are greyed out, because the RefMods are not used.
- optional dialogue lines, each assigned to a character. Picking a speaker ticks them in the scene. A line from someone who is not ticked is spoken by an unnamed speaker, and the editor warns about it.
- cut: start this scene as a clean cut instead of blending from the previous one
- keep: hold this scene as the last run made it, so you can change the seed and redo only the others
- off: leave the scene out

The footer has the window length, the pre-roll of cut scenes, "RefMod with picture" (no longer used, see Picture mode) and "keep blend" (see Keep).

Ticks are remembered by RefMod file name, so reordering loader slots or reloading a workflow does not lose them.

## How it works

Prompts. Each scene gets its own prompt, written to the official h3-prompt-writing skill from MiniMax (https://github.com/MiniMax-AI/MiniMax-H3/tree/main/skills/h3-prompt-writing). A scene with nothing referenced gets the text-to-video format. A scene with only a starting picture gets the first-frame format. A scene with any RefMod gets the full six-section reference format (subject definitions, summary, retention analysis, detailed description, soundscape, music). Character names in your text are swapped for `<Subject N>` labels, dialogue gets stable speaker ids, and RefMod strength decides the retention wording. If you write your own `[Shot 2] At 00:03.000, ...` layout inside a scene, it is kept as written.

References. For each scene the node encodes the prompt together with that scene's picture and ticked RefMods in one pass, following the same reference order as ComfyUI's own MiniMax H3 reference node (pictures, then videos, then audio). Because the tags in the text and the references the model sees come from the same step, they always match.

Picture mode. A scene with a picture has a dropdown with three modes. A picture carries into the scenes after it, with its mode, until another picture replaces it or a scene starts with a cut.

- Scene basis - replace character (default): the picture sets the setting, composition and lighting, and the ticked RefMods take over its subject at full strength. The prompt says anyone shown in the picture is not in the video and the RefMod characters take their place, with their own faces, hair and bodies. A scene with no ticked characters just uses the picture as the first frame.
- Scene basis - replace head only: only the head changes. The picture is presented as the body, pose, clothing and setting reference, not as a first frame to keep (the model would keep its face too), and the prompt says the face and head come only from the RefMod, never from the person in the picture. An outfit filled in for the character is the one exception and replaces the picture's clothing.
- Image to video: the picture is animated as it is. The scene's ticked RefMods are ignored (greyed out in the editor, so their ticks are kept if you switch back) and no RefMod references are attached.

The "RefMod with picture" setting in the Timeline footer no longer changes anything: the replace modes always use the RefMods at full strength and image to video does not use them. It is only kept so older workflows still load.

If the RefMod seems to be ignored in the replace modes, check the strength on the RefMod loader. A RefMod's strength is multiplied by its visual strength (0.80 x 0.40 = 0.32), and a weak RefMod loses against a full-strength picture. Set both to 1.0 to test.

Sampling. ComfyUI still samples one latent for the whole clip. A model wrapper, adapted from ComfyUI-Pixaroma, runs the transformer over overlapping windows that follow your scenes. Each window reads its own scene's text and references, and the results are blended where windows overlap. Cut scenes switch cleanly at their border instead of blending. This is why a scene can show different characters from the one before it.

Keep. After a run, the node remembers the finished video in memory. On the next run a kept scene is copied from it and held, so only the other scenes are sampled again. Where a kept scene meets a scene that is made new, its last moments are redone on a short ramp so the join blends. "keep blend" sets how long that is (off, 0.7 s, 1.4 s or 2.1 s; default 0.7 s). The text under the node says what was held exactly, what was blended and why a scene could not be kept. A scene can be kept when scenes are added or removed after it, but not when its length, picture, characters or cut changed, or when a scene before it changed length. The sampler still runs over the whole clip, so a run with Keep takes about as long as one without.

## Limits and notes

- Up to 12 scenes, each 4 to 120 seconds.
- Pixaroma found that multi-scene clips with no picture at all can show double exposures. RefMods usually give the windows something to agree on, but a long text-only timeline may still drift. Putting a picture on scene 1 helps.
- Later scenes that blend from the previous one use a picture only as a look and setting reference, not as a first frame. For the strongest picture lock, put it on scene 1 or on a scene that starts with a cut.
- Keep remembers the last run of each node in RAM. It is lost when ComfyUI restarts, and it does not notice edited scene words.
- Settings are stored as JSON in the node's hidden `timeline` widget, so they save with the workflow.
- Nodes already saved in a workflow keep their saved size and colour. Add a fresh node to get the fitted size.

## Credits and licence

The scene windowing and keep logic (`grid.py`, `windows.py`, `keep.py`) is adapted from ComfyUI-Pixaroma by pixaroma (MIT): https://github.com/pixaroma/ComfyUI-Pixaroma. RefMods and the loader come from ComfyUI-MiniMaxH3Mod by Luisacaotica. The prompt format is from MiniMax's open h3-prompt-writing skill.

MIT licensed, see LICENSE.
