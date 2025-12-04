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
                            # Preprocess dataset image same as input
                            _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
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
        """Convert to grayscale and detect edges"""
        enhanced = self.improve_lighting_conditions(img)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edged = cv2.Canny(blurred, 30, 100)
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

    def extract_cells(self, warped_img):
        """Split the warped board image into 9 cells"""
        if warped_img is None:
            return []
            
        cells = []
        h, w = warped_img.shape[:2]
        cell_height = h // 3
        cell_width = w // 3
        
        for i in range(3):
            for j in range(3):
                # Calculate cell boundaries
                startY = i * cell_height
                endY = (i + 1) * cell_height
                startX = j * cell_width
                endX = (j + 1) * cell_width
                
                margin = 15      # To avoid border lines 
                y1 = max(startY + margin, 0)
                y2 = min(endY - margin, h)
                x1 = max(startX + margin, 0)
                x2 = min(endX - margin, w)
                
                cell = warped_img[y1:y2, x1:x2]
                if cell.size > 0:
                    cells.append(cell)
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
            
        # Apply same thresholding as dataset
        _, thresh = cv2.threshold(gray_cell, 127, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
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
        
        # User heuristic: Only accept Empty if similarity > 80%
        # Otherwise force choice between X and O  (En iyi performansı bu şekilde verdi duruma göre değer değiştirilebilir)
        if max_sim['Empty'] > 80.0:
            return 'Empty'
        else:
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
