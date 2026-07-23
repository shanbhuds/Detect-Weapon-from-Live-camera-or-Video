# Legacy scripts (archived)

Everything in this folder is the original, un-refactored prototype code that
used to live at the repository root. It is kept only for historical
reference — **none of it is used by the new application** in
`weapon_detector/`, `streamlit_app.py`, or `download_weights.py`.

These scripts were exploratory Jupyter/Colab-style experiments and share a
number of bugs that the new implementation fixes:

- Bounding boxes were rescaled using a hard-coded `512x512` frame size
  instead of the real frame dimensions, so boxes were drawn in the wrong
  place for almost every input.
- `cv2.dnn.NMSBoxes(...)`'s return type differs across OpenCV versions; code
  like `if indexes == 0:` never evaluates to `True`, so "weapon detected"
  alerts never actually fired.
- Alert sounds were played with a blocking `os.system(...)` call directly in
  the capture loop, freezing the video feed on every detection.
- Model/video paths were hard-coded to a specific Windows user's `C:\` drive.
- `st_app.py`, `web_stu.py` and the `students_activities*.h5` model are from
  an unrelated "student classroom activity" classifier experiment, not
  weapon detection.
- `cascade.xml` is an alternative Haar-cascade-based gun detector
  (`app_11_10_22.py`) that was abandoned in favor of the YOLOv3 model.

If you need functionality from one of these scripts, prefer porting it into
`weapon_detector/` with tests rather than resurrecting the file directly.
