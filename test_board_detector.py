import unittest
import cv2
import numpy as np
import os
from board_detector import BoardDetector

class TestBoardDetector(unittest.TestCase):
    def setUp(self):
        self.detector = BoardDetector()
        self.board_img = cv2.imread('board.png')

    def test_initialization(self):
        self.assertEqual(self.detector.stable_board_state, ['Empty'] * 9)

    def test_detection_on_board_png(self):
        if self.board_img is None:
            self.skipTest("board.png not found")
            
        display, warped, detected = self.detector.process_frame(self.board_img)
        # Note: process_frame processes every 2nd frame, so we might need to call it twice
        if not detected:
             display, warped, detected = self.detector.process_frame(self.board_img)
             
        self.assertTrue(detected)
        self.assertIsNotNone(warped)
        
        # Check state (should be empty for board.png based on previous test)
        # But stable state needs consistency, so we might need to loop
        for _ in range(5):
             self.detector.process_frame(self.board_img)
             
        state = self.detector.get_stable_state()
        self.assertEqual(state, ['Empty'] * 9)

    def test_detection_on_board_webp(self):
        img = cv2.imread('board.webp')
        if img is None:
            self.skipTest("board.webp not found")
            
        # Should detect board but be empty
        display, warped, detected = self.detector.process_frame(img)
        if not detected:
             display, warped, detected = self.detector.process_frame(img)
             
        self.assertTrue(detected)
        
        for _ in range(5):
             self.detector.process_frame(img)
             
        state = self.detector.get_stable_state()
        self.assertEqual(state, ['Empty'] * 9)

    def test_detection_on_testBoard_jpeg(self):
        img = cv2.imread('testBoard.jpeg')
        if img is None:
            self.skipTest("testBoard.jpeg not found")
            
        # Run enough times to stabilize
        for _ in range(10):
            self.detector.process_frame(img)
            
        state = self.detector.get_stable_state()
        expected = ['Empty', 'Empty', 'Empty', 'X', 'O', 'Empty', 'Empty', 'Empty', 'Empty']
        self.assertEqual(state, expected)

if __name__ == '__main__':
    unittest.main()
