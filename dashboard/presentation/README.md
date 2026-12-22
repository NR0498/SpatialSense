# SpatialSense engineering review — 15 October 2026

Start with **SpatialSense-engineering-review.pptx** in PowerPoint. Use Slide Show,
then click a video poster to play. There are 28 slides: 26 core and two appendix
slides. Allow about 20 minutes, plus optional 2½-minute all-20 archival playback.
Speaker notes contain the explanation and source trail.

If your presentation software does not play embedded MP4s, open **index.html** in
a browser. It runs entirely offline; arrows switch slides and video controls play
the bundled MP4s. **SpatialSense-engineering-review.pdf** is a static handout.
**contact-sheet.jpg** is the slide overview. **learning-guide.md** is the full
beginner explanation, and **speaker-notes.md** is the narrative export.

The latest result is **27/28 simulated placements**, compared with **17/28** on
identical paired inputs. It is not real-hardware or production acceptance.
The archived 20-trial video represents an earlier **15/20** placement experiment
and uses 4× recorded-state playback. The two shorter videos compare a legacy
failed lift and a revised success on the same initial cube. No live inference
is performed by this package; current masks in videos are initial detections.

## Provenance and generation

source-inventory.json records the 42 original reviewed Markdown inputs and their
SHA-256 hashes. source-documents preserves those exact pre-update snapshots.
review-manifest.json traces the numeric input artifacts and videos.
verification.json records package and media checks. previews/ are Pillow layout
proofs, not screenshots rendered by Microsoft PowerPoint. The PDF is generated
from these proofs; its text is rasterized. Text, tables and diagrams in the PPTX
remain editable. No Office/LibreOffice renderer is installed, so native slideshow
rendering/playback still needs a check on the presentation computer.

Regenerate from the repository root using existing dependencies:

```sh
.venv-linux/bin/python scripts/build_project_presentation.py --inventory docs/presentations/engineering-review-2026-10-15/source-inventory.json
```

The local builder uses Python standard-library ZIP/XML and installed Pillow,
with FFmpeg for the archived poster. No packages, models or assets are downloaded.
Structural guidance: Microsoft Open XML presentation documentation and the
public python-pptx movie XML implementation (the python-pptx package is not used).

- https://learn.microsoft.com/en-us/office/open-xml/presentation/how-to-create-a-presentation-document-by-providing-a-file-name
- https://raw.githubusercontent.com/scanny/python-pptx/master/src/pptx/oxml/shapes/picture.py
- https://raw.githubusercontent.com/scanny/python-pptx/master/src/pptx/oxml/slide.py
