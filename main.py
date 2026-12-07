# Astral Age Sprint — entrypoint (re-build).
# Copies the judged sheet (keyframes.jpg) to /output/entry.png and prints
# its path. Standard library only; the video itself is made beforehand by
# generate_video.py, which is the program that made the video.
import os
import shutil

out = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")
shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "keyframes.jpg"), out)
print(out)
