#!/usr/bin/env python3
"""
Fill the course's one-page report template (Word) with this project's answers.

    python tools/build_one_page.py docs/course_brief_template.docx docs/report_one_page.docx

Keeps the template's styles and table, replaces the prompts, and drops the brief pages (not part of
the report). Edit the texts below and rebuild; check in Word that it still fits on one page.
The yellow-highlighted sentence is a placeholder until the deliberate-difference clip is recorded.
"""
import re
import sys
import zipfile
from xml.sax.saxutils import escape

src, dst = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as z:
    parts = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
x = parts["word/document.xml"].decode("utf-8")
b = x.index("<w:body>") + len("<w:body>")
head, body = x[:b], x[b:]
sect = body[body.index("<w:sectPr"):]
table = re.search(r"<w:tbl>.*?</w:tbl>", body, re.S).group(0)
SZ = 21


def runs(parts, sz=SZ):
    """parts: list of (text, style) with style in {'', 'b', 'hl'}."""
    rs = []
    for text, st in parts:
        rpr = f'<w:sz w:val="{sz}"/>'
        if "b" in st:
            rpr = "<w:b/>" + rpr
        if "hl" in st:
            rpr += '<w:highlight w:val="yellow"/>'
        rs.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>')
    return "".join(rs)


def para(parts, after=60, sz=SZ):
    if isinstance(parts, str):
        parts = [(parts, "")]
    return f'<w:p><w:pPr><w:spacing w:after="{after}"/></w:pPr>{runs(parts, sz)}</w:p>'


def heading(t):
    return f'<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>{escape(t)}</w:t></w:r></w:p>'


CELLS = {
    "Model and version; selected landmarks":
        "MediaPipe Pose Landmarker heavy (mediapipe 0.10.32, pretrained, float16); 33 landmarks mapped to the "
        "12 body points shoulders to ankles, each used only at confidence ≥ 0.35. YOLOv8m-pose kept as an option.",
    "Temporal method; centering, scale and any rotation correction":
        "Time: subsequence DTW finds the shot, then DTW (Sakoe-Chiba band 60%) on 8 joint angles + torso lean. "
        "Space: p = s·F·(p_ref − pelvis_ref) + pelvis_user; pelvis = hip midpoint per frame, s = median "
        "torso-length ratio over DTW-matched pairs (one per clip), F = reflection only if the user mirrors the "
        "reference. No rotation (level cameras; it would hide torso lean).",
    "Language and package versions; video sources and recording setup":
        "Python 3.13.18 (also 3.11.9 on Windows); mediapipe 0.10.32, opencv-python 5.0.0, numpy 2.5.3, imageio-ffmpeg "
        "0.6.0. Own phone videos (still camera, full body, 30 fps), Mixkit yoga/basketball clips, MIT exercise clips.",
}
for k, v in CELLS.items():
    assert k in table, k
    table = table.replace(f"<w:t>{k}</w:t>", f'<w:t xml:space="preserve">{escape(v)}</w:t>')

STEPS = [
    ("1. Install dependencies and obtain the model: ",
     "pip install -r requirements.txt; the MediaPipe model downloads on first run."),
    ("2. Prepare and read the two videos: ",
     "moves/jump-shot/reference.mp4 and attempts/, same side; read with OpenCV."),
    ("3. Extract and clean pose landmarks: ",
     "one person per frame; points below 0.35 ignored, gaps filled, smoothed."),
    ("4. Normalize spatial coordinates: ",
     "angles for matching; for drawing, the transform above (hip gaps ≤0.5 s filled)."),
    ("5. Match movement phases in time: ",
     "the DTW path gives the reference frame for every user frame."),
    ("6. Draw the aligned overlay and indicate differences: ",
     "reference at 0.55 opacity (addWeighted), wrong joints red."),
    ("7. Run the application and save the result: ",
     "python main.py analyze jump-shot <video> --overlays all"),
]
SOURCES = [
    "Project group, jump-shot reference and attempt videos (own recordings, 2026).",
    "Google, “MediaPipe Pose Landmarker”, https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker, accessed 5 Dec 2026.",
    "H. Sakoe, S. Chiba, “Dynamic programming algorithm optimization for spoken word recognition,” "
    "IEEE Trans. ASSP 26(1), 43–49, 1978.",
    "OpenCV, “Adding (blending) two images,” https://docs.opencv.org/4.x/d5/dc4/tutorial_adding_images.html, "
    "accessed 3 Dec 2026.",
    "Mixkit clips #2284, #44451, #1053, #43737 (mixkit.co, free license); Exercise-Correction demo videos (MIT).",
]

doc = [
    '<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>Image Processing Term Project</w:t></w:r></w:p>',
    '<w:p><w:pPr><w:pStyle w:val="Subtitle"/></w:pPr><w:r><w:t>One Page Report</w:t></w:r></w:p>',
    para([("Project topic:", "b"), (" a reference and a user basketball jump shot; also tested on yoga (Warrior I→II, a side bend by two people) and four exercises.", "")]),
    para([("Students: ", "b"), ("Eren Terakye (152120231068), Buğra Ayrancı (", ""),
          ("[Student ID]", "hl"), (")  ", ""), ("Date: ", "b"), ("5 December 2026", "")]),
    heading("1 Project Aim"),
    para("A user’s jump shot is compared with a jump shot our group recorded, both filmed from the same side. "
         "One output video shows the user’s frames with the reference skeleton (blue) moved into the user’s "
         "coordinates at the DTW-matched moment, the user’s skeleton (orange), differing joints in red and "
         "the frame pair (“Ref f99 = User f144”)."),
    heading("2 Technologies and Data"),
    table,
    heading("3 Reproduction Steps"),
    *[para([(lead, "b"), (text, "")], after=40) for lead, text in STEPS],
    heading("4 Results Limitations and Sources"),
    para([
        ("Output: ", "b"), ("an aligned and an unaligned overlay video per analysis. ", ""),
        ("Evidence ", "b"),
        ("(known ground truth, scripts/alignment_check.py): a copy slowed with a 0.6 s pause is matched 0.24 frames "
         "off on average by DTW (equal frame numbers: 14.7), e.g. user f146 = ref f101 (true 101); for a copy shrunk "
         "to 0.6× and moved, the scale found is 0.596 and the joint error 0.11 torso lengths (4.63 unaligned). ", ""),
        ("Deliberate difference: ", "b"),
        ("in a biceps curl with the upper arm swinging forward, the aligned reference arm stays at the side and the "
         "red line marks the gap (shoulder 104° vs 8°). In every exercise the correct take outscores all wrong ones. ", ""),
        ("Limitation: ", "b"),
        ("2D from one camera: another angle keeps projection errors; small errors near the tolerance cost few points.", ""),
    ], after=40),
    para([("Sources: ", "b")] + [(f"[{k + 1}] {s} ", "") for k, s in enumerate(SOURCES)], after=0, sz=19),
]
parts["word/document.xml"] = (head + "".join(doc) + sect).encode("utf-8")
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
    for name in ["[Content_Types].xml"] + [n for n in parts if n != "[Content_Types].xml"]:
        z.writestr(name, parts[name])
print(dst)
