# Calibration pattern (printable)

## File

- **`charuco_board.png`** — ChArUco board for multi-camera calibration.

## How to print

1. **Size:** Print at **A2** (420 × 594 mm) so the physical scale matches the calibration code (4 cm per square).
2. **Quality:** Use 300 DPI (or “actual size” / 100% scale). The image is 4950×3510 px, which at 300 DPI gives ~16.5"×11.7" (A2).
3. **Media:** Print on stiff paper or mount on a flat, rigid board to avoid bending.
4. **Placement:** For extrinsic calibration, place the board so all cameras can see it; the board defines the world origin (center = (0,0,0), board plane = XY, Z up).

## Regenerating

From the repo root:

```bash
cd concern_02_triangulation
python -c "
import sys; sys.path.insert(0, 'src')
from calibration.generate_charuco import generate_printable
generate_printable('calibration/charuco_board.png', dpi=300)
"
```

Or from `concern_02_triangulation/src/calibration`:

```bash
python generate_charuco.py
```

Then move the generated `charuco_board.png` into `concern_02_triangulation/calibration/` if needed.
