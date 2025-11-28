import cv2
import os
import argparse
import time
from board_detector import BoardDetector

def collect_data(image_path):
    print(f"Processing {image_path}...")
    detector = BoardDetector()
    img = cv2.imread(image_path)
    
    if img is None:
        print(f"Failed to load {image_path}")
        return

    # Preprocess and detect
    edged = detector.preprocess_image(img)
    board_contour = detector.find_board_contour(edged)
    
    if board_contour is None:
        print("No board detected!")
        return

    warped = detector.perspective_transform(board_contour, img)
    if warped is None:
        print("Perspective transform failed!")
        return
        
    cells = detector.extract_cells(warped)
    print(f"Extracted {len(cells)} cells.")
    
    if len(cells) != 9:
        print("Could not extract exactly 9 cells. Skipping.")
        return

    # Create directories if they don't exist
    for label in ['X', 'O', 'Empty']:
        os.makedirs(f'dataset/{label}', exist_ok=True)

    # Show each cell and ask for label
    for i, cell in enumerate(cells):
        cv2.imshow('Cell to Label', cell)
        cv2.moveWindow('Cell to Label', 100, 100)
        
        print(f"\nCell {i}: Press 'x' for X, 'o' for O, 'e' for Empty, 's' to Skip, 'q' to Quit")
        
        while True:
            key = cv2.waitKey(0) & 0xFF
            
            if key == ord('x'):
                label = 'X'
                break
            elif key == ord('o'):
                label = 'O'
                break
            elif key == ord('e'):
                label = 'Empty'
                break
            elif key == ord('s'):
                label = None
                print("Skipped.")
                break
            elif key == ord('q'):
                print("Quitting...")
                return

        if label:
            timestamp = int(time.time() * 1000)
            filename = f"dataset/{label}/{timestamp}_{i}.png"
            cv2.imwrite(filename, cell)
            print(f"Saved to {filename}")
            
    cv2.destroyAllWindows()
    print("Done processing image.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Collect dataset from images')
    parser.add_argument('image', type=str, help='Path to image file')
    args = parser.parse_args()
    
    collect_data(args.image)
