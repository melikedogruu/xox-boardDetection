import cv2
import numpy as np
import os
from board_detector import BoardDetector

def debug_similarity(image_path, cell_index=0):
    print(f"Debugging similarity for Cell {cell_index} in {image_path}...")
    detector = BoardDetector()
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load {image_path}")
        return

    # Preprocess and extract cells
    edged = detector.preprocess_image(img)
    board_contour = detector.find_board_contour(edged)
    if board_contour is None:
        print("No board contour found!")
        return

    warped = detector.perspective_transform(board_contour, img)
    if warped is None:
        print("Perspective transform failed!")
        return
        
    cells = detector.extract_cells(warped)
    if cell_index >= len(cells):
        print(f"Cell index {cell_index} out of range (found {len(cells)} cells)")
        return

    cell = cells[cell_index]
    
    # Preprocess the cell exactly as in classify_cell_contour
    if len(cell.shape) == 3:
        gray_cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
    else:
        gray_cell = cell
        
    # Apply Adaptive Thresholding for classification
    # Block size 11, C=2 for high sensitivity
    thresh = cv2.adaptiveThreshold(gray_cell, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY_INV, 11, 2)
    
    resized_cell = cv2.resize(thresh, (50, 50))
    
    print("\n--- Similarity Analysis (Lower L2 Distance = Better Match) ---")
    
    results = []
    
    for label, samples in detector.dataset.items():
        for i, sample in enumerate(samples):
            # Use Template Matching for shift-invariance
            # Pad the input cell to allow for small shifts
            padded = cv2.copyMakeBorder(resized_cell, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=0)
            
            # Match template
            # TM_CCOEFF_NORMED returns 1 for perfect match, -1 for perfect inverse
            res = cv2.matchTemplate(padded, sample, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            
            # Convert correlation (-1 to 1) to percentage (0 to 100)
            # We only care about positive correlation
            similarity = max(0, max_val * 100)
            
            # Store distance as 1 - correlation for sorting (lower is better)
            diff = 1 - max_val
            
            results.append({
                'label': label,
                'index': i,
                'distance': diff,
                'similarity': similarity,
            })

    # Sort by distance (best match first)
    results.sort(key=lambda x: x['distance'])
    
    # Aggregate max similarity per class
    max_sim = {'X': 0.0, 'O': 0.0, 'Empty': 0.0}
    best_indices = {'X': -1, 'O': -1, 'Empty': -1}
    
    for res in results:
        label = res['label']
        if res['similarity'] > max_sim[label]:
            max_sim[label] = res['similarity']
            best_indices[label] = res['index']
            
    # Find best match
    best_match = max(max_sim, key=max_sim.get)
    
    print(f"\ncell{cell_index}:")
    print(f"  X: {max_sim['X']:.1f}% (Index {best_indices['X']})")
    print(f"  O: {max_sim['O']:.1f}% (Index {best_indices['O']})")
    print(f"  E: {max_sim['Empty']:.1f}% (Index {best_indices['Empty']})")
    print(f"  Final: {best_match}")

if __name__ == "__main__":
    # Test on all cells 
    for i in range(9):
        debug_similarity('test15.jpeg', cell_index=i)
