import cv2
import logging
import argparse
import sys
from board_detector import BoardDetector

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def process_static_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        logging.error(f"Could not read image: {image_path}")
        return

    detector = BoardDetector()
    logging.info(f"Processing {image_path}...")

    # Run a few times to allow stabilization logic to work
    display_frame = img.copy()
    warped = None
    detected = False
    
    for _ in range(10):
        display_frame, warped, detected = detector.process_frame(img)
    
    # If still not stable, force update for static image
    if detected:
        detector.force_update_state()
        # Get the final state
        display_frame, warped, detected = detector.process_frame(img)

    if detected and warped is not None:
        cv2.putText(display_frame, "Board Detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw current detections on warped image
        current_detections = detector.current_detections
        h, w = warped.shape[:2]
        cell_w = w // 3
        cell_h = h // 3
        
        for i, classification in enumerate(current_detections):
            row = i // 3
            col = i % 3
            
            x = col * cell_w + 20
            y = row * cell_h + 40
            
            color = (0, 255, 0) if classification == 'Empty' else (0, 0, 255)
            cv2.putText(warped, classification, (x, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        cv2.imshow('Warped Board', warped)
    else:
        cv2.putText(display_frame, "No Board Detected", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # Display STABLE board state
    stable_board_state = detector.get_stable_state()
    y_offset = 60
    cv2.putText(display_frame, "STABLE Board State:", (10, y_offset), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    y_offset += 25
    
    for i in range(3):
        row_text = f"{stable_board_state[i*3]} | {stable_board_state[i*3+1]} | {stable_board_state[i*3+2]}"
        cv2.putText(display_frame, row_text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        y_offset += 20
    
    cv2.imshow('Static Image Analysis', display_frame)
    print(f"Final State: {stable_board_state}")
    print("Press any key to exit...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_camera():
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        logging.error("No camera found!")
        return

    logging.info("Camera opened successfully!")
    logging.info("Press 'q' to quit")
    logging.info("Press 's' to manually save/update the board state")
    
    detector = BoardDetector()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            logging.error("Failed to grab frame")
            break
        
        display_frame, warped, detected = detector.process_frame(frame)
        
        if detected and warped is not None:
            cv2.putText(display_frame, "Board Detected (Stable Mode)", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw current detections on warped image
            current_detections = detector.current_detections
            h, w = warped.shape[:2]
            cell_w = w // 3
            cell_h = h // 3
            
            for i, classification in enumerate(current_detections):
                row = i // 3
                col = i % 3
                
                x = col * cell_w + 20
                y = row * cell_h + 40
                
                color = (0, 255, 0) if classification == 'Empty' else (0, 0, 255)
                cv2.putText(warped, classification, (x, y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            cv2.imshow('Warped Board (Current Detection)', warped)
        else:
            cv2.putText(display_frame, "No Board Detected", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display STABLE board state
        stable_board_state = detector.get_stable_state()
        y_offset = 60
        cv2.putText(display_frame, "STABLE Board State:", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        y_offset += 25
        
        for i in range(3):
            row_text = f"{stable_board_state[i*3]} | {stable_board_state[i*3+1]} | {stable_board_state[i*3+2]}"
            cv2.putText(display_frame, row_text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            y_offset += 20
        

        
        cv2.imshow('Tic Tac Toe - STABLE Camera View', display_frame)
        
        # Print stable state to console
        print(f"\rSTABLE: {stable_board_state[:3]} {stable_board_state[3:6]} {stable_board_state[6:]}", end="")
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            detector.force_update_state()
            logging.info("\nManual state update!")
    
    cap.release()
    cv2.destroyAllWindows()
    logging.info("\nExited successfully!")

def main():
    parser = argparse.ArgumentParser(description='XOX Board Detector')
    parser.add_argument('--image', type=str, help='Path to image file to process')
    args = parser.parse_args()

    if args.image:
        process_static_image(args.image)
    else:
        run_camera()

if __name__ == "__main__":
    main()