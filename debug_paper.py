import cv2
import numpy as np
from board_detector import BoardDetector

def debug_image(image_path):
    detector = BoardDetector()
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load {image_path}")
        return

    print(f"Processing {image_path}...")
    
    # 1. Preprocessing
    enhanced = detector.improve_lighting_conditions(img)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    edged = cv2.Canny(blurred, 30, 100)
    
    # Save intermediate steps (optional, but good for user to see)
    cv2.imwrite('debug_edged.jpg', edged)
    
    # 2. Find Contours
    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    
    print(f"Found {len(contours)} top contours.")
    
    for i, c in enumerate(contours):
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        
        print(f"Contour {i}: Area={area:.1f}, Peri={peri:.1f}, Vertices={len(approx)}")
        
        if len(approx) == 4 and area > 5000:
            print("  -> MATCH! This would be detected as the board.")
            cv2.drawContours(img, [approx], -1, (0, 255, 0), 3)
            
            # Visualize the grid division
            warped = detector.perspective_transform(approx, gray) # Use gray for transform to match logic
            if warped is not None:
                h, w = warped.shape[:2]
                cell_h = h // 3
                cell_w = w // 3
                
                # Convert back to BGR to draw colored lines
                warped_color = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
                
                # Get Smart Grid Lines
                x1, x2 = detector.find_grid_lines(warped, is_vertical=True)
                y1, y2 = detector.find_grid_lines(warped, is_vertical=False)
                
                print(f"  -> Smart Grid Found: X=[{x1}, {x2}], Y=[{y1}, {y2}]")
                
                # Fallback if failed (shouldn't happen on good image)
                if x1 is None: x1, x2 = w // 3, (2 * w) // 3
                if y1 is None: y1, y2 = h // 3, (2 * h) // 3

                # Draw vertical lines
                cv2.line(warped_color, (x1, 0), (x1, h), (0, 0, 255), 2)
                cv2.line(warped_color, (x2, 0), (x2, h), (0, 0, 255), 2)
                # Draw horizontal lines
                cv2.line(warped_color, (0, y1), (w, y1), (0, 0, 255), 2)
                cv2.line(warped_color, (0, y2), (w, y2), (0, 0, 255), 2)
                
                cv2.imwrite(f'debug_warped_{i}.jpg', warped_color)
                print(f"  -> Saved debug_warped_{i}.jpg showing SMART grid alignment.")
        else:
            print("  -> No match.")
            # Draw failed candidates in Red
            cv2.drawContours(img, [approx], -1, (0, 0, 255), 2)

    cv2.imwrite('debug_result.jpg', img)
    print("Saved debug_edged.jpg and debug_result.jpg")

if __name__ == "__main__":
    # Use the path to the uploaded image
    debug_image('test16.jpeg')
