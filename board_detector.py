import cv2
import numpy as np
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class BoardDetector:
    def __init__(self):
        self.stable_board_state = ['Empty'] * 9
        self.current_detections = ['Empty'] * 9
        # history_buffer stores the last N detections for each cell
        self.HISTORY_SIZE = 15
        self.history_buffer = [[] for _ in range(9)]
        
        self.last_valid_warped = None
        self.frame_count = 0
        
        # Default threshold for Empty detection (0-100)
        # Higher = Stricter (Must be very similar to Empty sample)
        self.empty_threshold = 70.0
        
        # Load dataset
        self.dataset = {'X': [], 'O': [], 'Empty': []}
        self.load_dataset()

    def load_dataset(self):
        """Load reference images from dataset directory"""
        dataset_dir = 'dataset'
        if not os.path.exists(dataset_dir):
            logging.warning("Dataset directory not found.")
            return

        for label in ['X', 'O', 'Empty']:
            path = os.path.join(dataset_dir, label)
            if os.path.exists(path):
                for filename in os.listdir(path):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(path, filename)
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            # Preprocess dataset image same as input (Adaptive Threshold)
                            thresh = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                         cv2.THRESH_BINARY_INV, 25, 10)
                            # Apply Gaussian Blur to smooth out noise/pixel differences
                            thresh = cv2.GaussianBlur(thresh, (5, 5), 0)
                            # Resize to fixed size for comparison
                            img = cv2.resize(thresh, (50, 50))
                            self.dataset[label].append(img)
                            
                            # Add rotated versions for data augmentation
                            rows, cols = img.shape
                            for angle in [-15, 15]:
                                M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
                                rotated = cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                                self.dataset[label].append(rotated)
        
        total_samples = sum(len(imgs) for imgs in self.dataset.values())
        logging.info(f"Loaded {total_samples} samples from dataset.")

    def improve_lighting_conditions(self, img):
        """Apply filters to improve bad lighting"""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return enhanced

    def preprocess_image(self, img):
        """Convert to grayscale and detect edges using Adaptive Thresholding"""
        enhanced = self.improve_lighting_conditions(img)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        
        # Use Adaptive Thresholding instead of Canny for better shadow handling
        # Block size 25 (was 11), C=5 are standard starting points
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 25, 5)
                                     
        # Clean up noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        # Canny is still useful for contours, but let's try using the thresholded map directly
        # or Canny on the thresholded map
        edged = cv2.Canny(thresh, 30, 100)
        return edged

    def find_board_contour(self, edged_img):
        """Find the largest quadrilateral contour"""
        contours, _ = cv2.findContours(edged_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        
        for contour in contours:
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
            
            if len(approx) == 4:
                area = cv2.contourArea(approx)
                if area > 5000:
                    return approx
        return None

    def perspective_transform(self, contour, img):
        """Transform the board to a top-down view"""
        try:
            pts = contour.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")
            
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]     # top left tl
            rect[2] = pts[np.argmax(s)]     # bottom right br
            
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]  # top right tr
            rect[3] = pts[np.argmax(diff)]  # bottom left bl
            
            (tl, tr, br, bl) = rect
            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxHeight = max(int(heightA), int(heightB))
            
            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")
            
            M = cv2.getPerspectiveTransform(rect, dst)
            # Apply perspective transform to the original image
            warped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))
            return warped
        except Exception as e:
            logging.error(f"Perspective transform failed: {e}")
            return None

    def find_grid_lines(self, warped_img, is_vertical=True):
        """Find the two main grid lines using projection profiles"""
        if is_vertical:
            # Sum columns (reduce to row vector)
            projection = cv2.reduce(warped_img, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).flatten()
            length = warped_img.shape[1]
        else:
            # Sum rows (reduce to column vector)
            projection = cv2.reduce(warped_img, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).flatten()
            length = warped_img.shape[0]
            
        # Invert projection if lines are black on white (which they are for paper)
        # We want peaks where the lines are (dark pixels = low value usually, but depends on threshold)
        # Let's assume binary threshold: Lines are 0 (black), Background is 255 (white).
        # So lines will be valleys (low sum).
        # Inverted threshold (Lines=255, Bg=0) -> Lines are peaks.
        
        # Use Otsu's thresholding for robustness against lighting
        if len(warped_img.shape) == 3:
            gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = warped_img
            
        # Blur slightly to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        if is_vertical:
            projection = cv2.reduce(thresh, 0, cv2.REDUCE_SUM, dtype=cv2.CV_32S).flatten()
        else:
            projection = cv2.reduce(thresh, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S).flatten()

        # We expect 2 main lines roughly at 1/3 and 2/3
        # Search window for first line: 15% to 50%
        # Search window for second line: 50% to 85%
        
        start1 = int(length * 0.15)
        end1 = int(length * 0.50)
        
        start2 = int(length * 0.50)
        end2 = int(length * 0.85)
        
        # Find max in regions
        if end1 > start1 and end2 > start2:
            line1 = start1 + np.argmax(projection[start1:end1])
            line2 = start2 + np.argmax(projection[start2:end2])
            
            # Check if these peaks are significant (simple heuristic)
            # If the image is empty, argmax returns something but it's noise.
            # We'll trust them for now, but fallback if they are too close to edges is handled by windows.
            return line1, line2
            
        return None, None

    def extract_cells(self, warped_img):
        """Split the warped board image into 9 cells using smart grid detection"""
        if warped_img is None:
            return []
            
        cells = []
        h, w = warped_img.shape[:2]
        
        # Default to thirds
        x1, x2 = w // 3, (2 * w) // 3
        y1, y2 = h // 3, (2 * h) // 3
        
        # Try to find actual lines
        # Use grayscale for projection
        if len(warped_img.shape) == 3:
            gray = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = warped_img
            
        found_x1, found_x2 = self.find_grid_lines(gray, is_vertical=True)
        found_y1, found_y2 = self.find_grid_lines(gray, is_vertical=False)
        
        if found_x1 is not None:
            x1, x2 = found_x1, found_x2
            logging.info(f"Smart Grid X: {x1}, {x2}")
            
        if found_y1 is not None:
            y1, y2 = found_y1, found_y2
            logging.info(f"Smart Grid Y: {y1}, {y2}")

        # Define boundaries
        xs = [0, x1, x2, w]
        ys = [0, y1, y2, h]
        
        for i in range(3):
            for j in range(3):
                # Calculate cell boundaries
                startY = ys[i]
                endY = ys[i+1]
                startX = xs[j]
                endX = xs[j+1]
                
                margin = 10      # Reduced margin for hand-drawn
                y_start_cell = max(startY + margin, 0)
                y_end_cell = min(endY - margin, h)
                x_start_cell = max(startX + margin, 0)
                x_end_cell = min(endX - margin, w)
                
                # Safety check
                if y_end_cell > y_start_cell and x_end_cell > x_start_cell:
                    cell = warped_img[y_start_cell:y_end_cell, x_start_cell:x_end_cell]
                    cells.append(cell)
                else:
                    # Fallback to empty if invalid
                    cells.append(np.zeros((50,50), dtype=np.uint8))
                    
        return cells

    def classify_cell_contour(self, cell_img):
        """Classify a cell using Nearest Neighbor with the dataset"""
        if cell_img is None or cell_img.size == 0:
            return 'Empty'
            
        # Check dataset
        has_data = any(len(imgs) > 0 for imgs in self.dataset.values())
        if not has_data:
            return 'Empty'

        # Preprocess current cell
        if len(cell_img.shape) == 3:
            gray_cell = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
        else:
            gray_cell = cell_img
            
        # Apply Adaptive Thresholding for classification
        # This ensures ink is separated from paper even with shadows
        thresh = cv2.adaptiveThreshold(gray_cell, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY_INV, 25, 10)
                                     
        # Apply Gaussian Blur to smooth out noise/pixel differences
        thresh = cv2.GaussianBlur(thresh, (5, 5), 0)
        resized_cell = cv2.resize(thresh, (50, 50))
        
        # Compare with all samples
        max_sim = {'X': 0.0, 'O': 0.0, 'Empty': 0.0}
        max_dist = np.sqrt(50 * 50 * 255**2) # Max possible L2 distance
        
        for label, samples in self.dataset.items():
            for sample in samples:
                # Calculate L2 norm (Euclidean distance)
                diff = cv2.norm(resized_cell, sample, cv2.NORM_L2)
                
                # Convert to percentage
                similarity = max(0, (1 - diff / max_dist) * 100)
                
                if similarity > max_sim[label]:
                    max_sim[label] = similarity
        
        # User heuristic: Only accept Empty if similarity > threshold
        # Otherwise force choice between X and O
        if max_sim['Empty'] > self.empty_threshold:
            return 'Empty'
        else:
            # NEW: Minimum confidence check
            # If it's not Empty, but also doesn't look like X or O (e.g. just noise/shadow),
            # then treat it as Empty.
            min_symbol_confidence = 50.0
            if max_sim['X'] < min_symbol_confidence and max_sim['O'] < min_symbol_confidence:
                return 'Empty'

            if max_sim['X'] > max_sim['O']:
                return 'X'
            else:
                return 'O'

    def update_stable_state(self, current_detection):
        """Update stable state based on majority vote from history"""
        for i in range(9):
            # Add current detection to history
            self.history_buffer[i].append(current_detection[i])
            
            # Keep buffer at fixed size
            if len(self.history_buffer[i]) > self.HISTORY_SIZE:
                self.history_buffer[i].pop(0)
            
            # Count occurrences in history
            counts = {'X': 0, 'O': 0, 'Empty': 0}
            for det in self.history_buffer[i]:
                counts[det] += 1
            
            # Find the most frequent detection
            most_frequent = max(counts, key=counts.get)
            count = counts[most_frequent]
            
            # Only update if we have enough history and a clear majority (>60%)
            if len(self.history_buffer[i]) == self.HISTORY_SIZE:
                if count > (self.HISTORY_SIZE * 0.6):
                    self.stable_board_state[i] = most_frequent

    def process_frame(self, frame):
        """Main processing loop for a single frame"""
        self.frame_count += 1 
        display_frame = frame.copy()
        
        # Process every 2nd frame (performans için yaygın bir kullanım olarak gösteriyor)
        if self.frame_count % 2 == 0:
            edged = self.preprocess_image(frame)
            board_contour = self.find_board_contour(edged)
            
            if board_contour is not None:
                # Find and draw board contour as green
                cv2.drawContours(display_frame, [board_contour], -1, (0, 255, 0), 3)
                warped = self.perspective_transform(board_contour, frame)
                
                if warped is not None:
                    self.last_valid_warped = warped
                    cells = self.extract_cells(warped)
                    
                    if len(cells) == 9:
                        for i, cell in enumerate(cells):
                            self.current_detections[i] = self.classify_cell_contour(cell)
                        
                        self.update_stable_state(self.current_detections)
                        return display_frame, warped, True
            
        return display_frame, None, False

    def get_stable_state(self):
        return self.stable_board_state

    # Oyun yeniden başlatıldığında stable state'ı güncellemek için
    def force_update_state(self):
        self.stable_board_state = self.current_detections.copy()
        # Reset history to the forced state
        self.history_buffer = [[self.current_detections[i]] * self.HISTORY_SIZE for i in range(9)]
