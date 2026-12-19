# Living ASCII Portrait

An interactive, animated ASCII portrait that runs in the browser: characters rain in and
assemble the portrait, the camera glides into a close-up, the curls sway, the eyes blink and
follow your cursor, and the cursor pushes ripples through the glyphs.

**Live:** https://hitanshjain-prog.github.io/hitanshjain-prog/living-portrait/

## Run locally

Open `index.html` in a browser, or serve the folder with any static server.

## Rebuild the portrait from another photo

```bash
pip install pillow numpy opencv-python-headless
python3 tools/build_portrait_data.py path/to/cutout.png portrait-data.js
```

The photo should be a PNG cut-out with a transparent background. The face, eye and hair
positions are set at the top of `tools/build_portrait_data.py`.

## Credits

The animation engine (`wallpaper.js`) and the idea come from
[Living ASCII Portrait by mishratanya2311](https://github.com/mishratanya2311/Living-ASCII-Portrait).
This version re-targets it to a different portrait: new data builder, retuned camera framing,
curly-hair sway instead of long-hair cascades, and no bindi or hand regions. That repository
has no licence file, so check with its author before reusing the code beyond this personal profile.
