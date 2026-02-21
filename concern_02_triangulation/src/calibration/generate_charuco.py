"""Generate and save a printable ChArUco calibration board."""
import cv2
import numpy as np

# Board parameters — these must match everywhere
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH = 0.04  # 4 cm per square (real-world meters)
MARKER_LENGTH = 0.03  # 3 cm per marker
ARUCO_DICT = cv2.aruco.DICT_6X6_250


def create_board():
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y), SQUARE_LENGTH, MARKER_LENGTH, aruco_dict
    )
    return board, aruco_dict


def generate_printable(output_path="charuco_board.png", dpi=300):
    board, _ = create_board()
    # A2 size at 300 DPI
    img_size = (int(16.5 * dpi), int(11.7 * dpi))
    img = board.generateImage(img_size, marginSize=int(0.5 * dpi))
    cv2.imwrite(output_path, img)
    print(f"Saved board to {output_path} ({img_size[0]}x{img_size[1]}px)")


if __name__ == "__main__":
    generate_printable()
