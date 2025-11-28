# XOX Board Detection System - Developer Guide

This document explains how the code works. It focuses on the two main files: `board_detector.py` (the brain) and `rt.py` (the application).

---

## 1. `board_detector.py`
**Objective:** This class is the "brain" of the system. It handles image processing, finding the board, and identifying X/O symbols.

### `__init__(self)`
*   **Objective:** To set up the detector's memory and load necessary data.
*   **How it works:**
    *   It initializes variables to store the board state (e.g., `stable_board_state`).
    *   It creates a `history_buffer` to remember the last 15 frames (used for stabilization).
    *   It calls `load_dataset()` to prepare the reference images for symbol recognition.

### `load_dataset(self)`
*   **Objective:** To load the "training data" (images of X, O, and Empty) so the system knows what to look for.
*   **How it works:**
    *   It reads images from the `dataset/` folder.
    *   **Preprocessing:** It converts them to black-and-white (binary) and applies a "blur" to smooth out noise.
    *   **Augmentation:** It creates rotated copies (tilted left and right) of each image. This helps the system recognize symbols even if they are drawn at an angle.

### `preprocess_image(self, image)`
*   **Objective:** To prepare the raw camera frame for finding the board.
*   **How it works:**
    *   It converts the image to grayscale (removes color).
    *   It applies a Gaussian Blur to reduce camera noise.
    *   It uses "Canny Edge Detection" to find the outlines (edges) of objects in the image.

### `find_board_contour(self, edged_image)`
*   **Objective:** To locate the square shape of the Tic-Tac-Toe board in the image.
*   **How it works:**
    *   It looks for all closed shapes (contours) in the edge-detected image.
    *   It sorts them by size (largest to smallest).
    *   It checks if a shape has **4 corners**. The largest 4-cornered shape is assumed to be the board.

### `perspective_transform(self, contour, image)`
*   **Objective:** To "flatten" the board image so it looks like a perfect top-down square, even if the camera is looking from an angle.
*   **How it works:**
    *   It orders the 4 corners of the detected board (Top-Left, Top-Right, etc.).
    *   It uses a mathematical matrix (Homography) to warp the image into a 450x450 pixel square.

### `extract_cells(self, warped_image)`
*   **Objective:** To cut the board into 9 individual cell images.
*   **How it works:**
    *   Since the board is now a perfect square (450x450), it simply divides the width and height by 3.
    *   It crops the image into 9 smaller squares (150x150 each).

### `classify_cell_contour(self, cell_image)`
*   **Objective:** To decide if a single cell contains an 'X', 'O', or is 'Empty'.
*   **How it works:**
    *   **Preprocessing:** It applies the same threshold (black/white) and blur as the dataset.
    *   **Nearest Neighbor:** It compares the cell pixel-by-pixel against *every* image in the dataset.
    *   **Scoring:** It calculates a "similarity score" (how close the match is).
    *   **Decision:**
        *   If the "Empty" match is very strong (>80%), it returns 'Empty'.
        *   Otherwise, it picks the best match between 'X' and 'O'.

### `update_stable_state(self, current_detection)`
*   **Objective:** To prevent flickering results (e.g., X -> Empty -> X) caused by camera noise.
*   **How it works:**
    *   It adds the current result to a `history_buffer` (a list of the last 15 results).
    *   It counts the votes: "How many times did we see X in the last 15 frames?"
    *   If one symbol has a clear majority (>60% of votes), it updates the official `stable_board_state`.

### `process_frame(self, frame)`
*   **Objective:** The main pipeline that runs everything in order.
*   **How it works:**
    1.  `preprocess_image` -> `find_board_contour`
    2.  `perspective_transform` (to get the flat board)
    3.  `extract_cells` (to get 9 cells)
    4.  `classify_cell_contour` (for each cell)
    5.  `update_stable_state` (to smooth the results)
    6.  Returns the final image and state to be displayed.

---

## 2. `rt.py`
**Objective:** This is the "Real-Time" application script. It connects the camera to the detector.

### `run_camera()`
*   **Objective:** To capture live video and show the results to the user.
*   **How it works:**
    *   **Setup:** It opens the webcam (`cv2.VideoCapture`).
    *   **Loop:** It runs an infinite loop to grab frames one by one.
    *   **Processing:** It sends each frame to `detector.process_frame()`.
    *   **Display:**
        *   It draws the detected board and symbols on the screen.
        *   It prints the "STABLE" board state (e.g., `['X', 'O', 'Empty']`) to the console.
    *   **Controls:** It listens for the 'q' key to quit the program.

### `process_static_image(image_path)`
*   **Objective:** To test the system on a single photo instead of a live camera.
*   **How it works:**
    *   It loads the image file.
    *   It runs the detection loop 10 times on the *same* image. This allows the `history_buffer` to fill up and stabilize the result, simulating a video feed.

### `main()`
*   **Objective:** The entry point of the program.
*   **How it works:**
    *   It checks if the user provided an image file (e.g., `python rt.py --image test.jpg`).
    *   If yes, it runs `process_static_image`.
    *   If no, it runs `run_camera`.
