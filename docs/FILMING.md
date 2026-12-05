# Filming clips that compare well

The comparison uses 2D joint angles from a single camera. A joint angle seen from the front and the
same angle seen from 45° project differently, so **the camera position matters more than anything
else**. The live attempt is filmed by the laptop camera from the front, so record references from
the front too, unless the movement only reads from the side.

## Checklist

- **Same viewpoint** for the reference and for every attempt: front (facing the camera) or exact side
  view. Mark the camera spot on the floor.
- **Camera at hip height**, level, on a tripod or a shelf. No handheld footage, no zoom during the clip.
- **Full body in frame** with a little margin above the head and below the feet. The person should
  fill 50–70 % of the frame height.
- **Light from the front or the side**, never a bright window behind the person. Night footage with
  a single lamp is the most common cause of wrong keypoints.
- **Contrasting, fitted clothes**; wide sleeves and long coats hide the elbows and knees.
- **One person in frame.** Others in the background are ignored, but they slow detection down.
- **One repetition** for the reference, with half a second of stillness before and after. Attempts
  may contain several repetitions and idle time; they are found automatically.
- **Slow to moderate tempo.** Motion blur in fast movements makes the model lose wrists and ankles.
- **Landscape or portrait both work**; 720p at 24–30 fps is plenty.

## Turning a clip into a movement

1. Trim the reference to one repetition (any editor, or add `"sources"` with start/end times to
   `move.json` and run `python tools/fetch_moves.py`).
2. Save it as `moves/<id>/reference.mp4`, write `moves/<id>/move.json` (copy an existing one, list
   the deciding joints in `key_joints`).
3. Start the app. The move appears in the list after its reference has been analysed once.
4. Check it: analyse the reference against itself with `python main.py analyze <id> moves/<id>/reference.mp4`.
   The score must be ≥ 99. Then open stage 4 of "How it works" on a few frames: hollow
   (low-confidence) keypoints on the deciding joints mean the clip needs better light or framing.
