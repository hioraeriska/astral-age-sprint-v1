# SCHEDULE — ASTRAL AGE: this program copies keyframes.jpg to /output/entry.png and prints the path.
# The video (video.mp4) was made beforehand by generate_video.py; the sheet
# (keyframes.jpg) was made from it with the exact ffmpeg commands in RULES.txt.
# Standard library only. No network, no video tools, runs in under a second.
import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "keyframes.jpg"), out)
print(out)
