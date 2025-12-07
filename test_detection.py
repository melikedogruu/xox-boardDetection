import cv2
import numpy as np
from board_detector import BoardDetector

def test_on_image(image_path):
    print(f"Testing on {image_path}...")
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load {image_path}")
        return

    detector = BoardDetector()

    # 1. Preprocess
    edged = detector.preprocess_image(img)
    cv2.imwrite('debug_edged.png', edged)
    
    # 2. Find Contour
    board_contour = detector.find_board_contour(edged)
    
    if board_contour is not None:
        print("Board contour found!")
        debug_img = img.copy()
        cv2.drawContours(debug_img, [board_contour], -1, (0, 255, 0), 3)
        cv2.imwrite('debug_contour.png', debug_img)
        
        # 3. Perspective Transform
        warped = detector.perspective_transform(board_contour, img)
        if warped is not None:
            print("Perspective transform successful!")
            cv2.imwrite('debug_warped.png', warped)
            
            # 4. Extract Cells
            cells = detector.extract_cells(warped)
            print(f"Extracted {len(cells)} cells.")
            
            if len(cells) == 9:
                # 5. Classify
                board_state = []
                for i, cell in enumerate(cells):
                    classification = detector.classify_cell_contour(cell)
                    board_state.append(classification)
                    cv2.imwrite(f'debug_cell_{i}_{classification}.png', cell)
                
                print("Board State:")
                print(f"[{board_state[0]}, {board_state[1]}, {board_state[2]}]")
                print(f"[{board_state[3]}, {board_state[4]}, {board_state[5]}]")
                print(f"[{board_state[6]}, {board_state[7]}, {board_state[8]}]")
            else:
                print("Failed to extract 9 cells.")
        else:
            print("Perspective transform failed.")
    else:
        print("No board contour found.")

if __name__ == "__main__":
    test_on_image('test14.jpeg')
