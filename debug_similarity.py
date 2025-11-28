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
        
    _, thresh = cv2.threshold(gray_cell, 127, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    resized_cell = cv2.resize(thresh, (50, 50))
    
    print("\n--- Similarity Analysis (Lower L2 Distance = Better Match) ---")
    
    results = []
    
    for label, samples in detector.dataset.items():
        for i, sample in enumerate(samples):
            # Calculate L2 norm
            diff = cv2.norm(resized_cell, sample, cv2.NORM_L2)
            
            # Also calculate a "similarity percentage" for user intuition
            # Max possible distance for 50x50 image with 0-255 values is sqrt(50*50*255^2) ≈ 12750
            max_dist = np.sqrt(50 * 50 * 255**2)
            similarity = max(0, (1 - diff / max_dist) * 100)
            
            results.append({
                'label': label,
                'index': i,
                'distance': diff,
                'similarity': similarity
            })

    # Sort by distance (best match first)
    results.sort(key=lambda x: x['distance'])
    
    # Aggregate max similarity per class
    max_sim = {'X': 0.0, 'O': 0.0, 'Empty': 0.0}
    
    for res in results:
        label = res['label']
        if res['similarity'] > max_sim[label]:
            max_sim[label] = res['similarity']
            
    # Find best match
    best_match = max(max_sim, key=max_sim.get)
    
    print(f"\ncell{cell_index}: x similarity: {max_sim['X']:.1f}% , o similarity: {max_sim['O']:.1f}% , empty similarity: {max_sim['Empty']:.1f}% final decision: {best_match}")

if __name__ == "__main__":
    # Test on all cells 
    for i in range(9):
        debug_similarity('test12.jpeg', cell_index=i)
