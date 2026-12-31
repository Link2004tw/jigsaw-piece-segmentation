import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

class PuzzlePreprocessor:
    """
    Preprocessing pipeline for jigsaw puzzle pieces.
    Handles noise reduction, enhancement, and preparation for segmentation.
    """
    
    def __init__(self, image_path):
        """Initialize with image path"""
        self.original = cv2.imread(image_path)
        if self.original is None:
            raise ValueError(f"Could not load image from {image_path}")
        self.processed = self.original.copy()
        self.steps = []  # Track processing steps for documentation
        
    def show_comparison(self, title="Processing Step"):
        """Display before and after comparison"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(cv2.cvtColor(self.original, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original")
        axes[0].axis('off')
        
        axes[1].imshow(cv2.cvtColor(self.processed, cv2.COLOR_BGR2RGB))
        axes[1].set_title(title)
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def denoise(self, method='bilateral', **kwargs):
        """
        Apply noise reduction while preserving edges.
        
        Methods:
        - 'bilateral': Good for edge preservation
        - 'gaussian': Simple blur
        - 'median': Good for salt-and-pepper noise
        - 'nlm': Non-local means (slower but effective)
        """
        if method == 'bilateral':
            # Bilateral filter preserves edges while smoothing
            d = kwargs.get('d', 9)
            sigma_color = kwargs.get('sigma_color', 75)
            sigma_space = kwargs.get('sigma_space', 75)
            self.processed = cv2.bilateralFilter(self.processed, d, sigma_color, sigma_space)
            self.steps.append(f"Bilateral Filter (d={d}, σ_color={sigma_color}, σ_space={sigma_space})")
            
        elif method == 'gaussian':
            ksize = kwargs.get('ksize', (5, 5))
            sigma = kwargs.get('sigma', 0)
            self.processed = cv2.GaussianBlur(self.processed, ksize, sigma)
            self.steps.append(f"Gaussian Blur (ksize={ksize})")
            
        elif method == 'median':
            ksize = kwargs.get('ksize', 5)
            self.processed = cv2.medianBlur(self.processed, ksize)
            self.steps.append(f"Median Blur (ksize={ksize})")
            
        elif method == 'nlm':
            h = kwargs.get('h', 10)
            template_window = kwargs.get('template_window', 7)
            search_window = kwargs.get('search_window', 21)
            self.processed = cv2.fastNlMeansDenoisingColored(
                self.processed, None, h, h, template_window, search_window
            )
            self.steps.append(f"Non-Local Means Denoising (h={h})")
            
        return self
    
    def enhance_contrast(self, method='clahe', **kwargs):
        """
        Enhance contrast to make edges more visible.
        
        Methods:
        - 'clahe': Contrast Limited Adaptive Histogram Equalization
        - 'histogram_eq': Global histogram equalization
        - 'normalize': Simple normalization
        """
        if method == 'clahe':
            # CLAHE works on grayscale, so convert to LAB and apply to L channel
            clip_limit = kwargs.get('clip_limit', 2.0)
            tile_size = kwargs.get('tile_size', (8, 8))
            
            lab = cv2.cvtColor(self.processed, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
            l = clahe.apply(l)
            
            lab = cv2.merge([l, a, b])
            self.processed = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            self.steps.append(f"CLAHE (clip={clip_limit}, tile={tile_size})")
            
        elif method == 'histogram_eq':
            # Convert to YCrCb and equalize Y channel
            ycrcb = cv2.cvtColor(self.processed, cv2.COLOR_BGR2YCrCb)
            y, cr, cb = cv2.split(ycrcb)
            y = cv2.equalizeHist(y)
            ycrcb = cv2.merge([y, cr, cb])
            self.processed = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
            self.steps.append("Histogram Equalization")
            
        elif method == 'normalize':
            self.processed = cv2.normalize(self.processed, None, 0, 255, cv2.NORM_MINMAX)
            self.steps.append("Normalization")
            
        return self
    
    def sharpen(self, method='unsharp', **kwargs):
        """
        Sharpen image to enhance edges.
        
        Methods:
        - 'unsharp': Unsharp masking
        - 'laplacian': Laplacian sharpening
        - 'kernel': Custom kernel sharpening
        """
        if method == 'unsharp':
            sigma = kwargs.get('sigma', 1.0)
            amount = kwargs.get('amount', 1.5)
            
            # Create blurred version
            blurred = cv2.GaussianBlur(self.processed, (0, 0), sigma)
            # Unsharp mask: original + amount * (original - blurred)
            self.processed = cv2.addWeighted(self.processed, 1 + amount, blurred, -amount, 0)
            self.steps.append(f"Unsharp Mask (σ={sigma}, amount={amount})")
            
        elif method == 'laplacian':
            # Convert to grayscale for Laplacian
            gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            laplacian = np.uint8(np.absolute(laplacian))
            
            # Add back to original
            for i in range(3):
                self.processed[:, :, i] = cv2.addWeighted(
                    self.processed[:, :, i], 1.0, laplacian, 0.5, 0
                )
            self.steps.append("Laplacian Sharpening")
            
        elif method == 'kernel':
            # Simple sharpening kernel
            kernel = np.array([[-1, -1, -1],
                             [-1,  9, -1],
                             [-1, -1, -1]])
            self.processed = cv2.filter2D(self.processed, -1, kernel)
            self.steps.append("Kernel Sharpening")
            
        return self
    
    def enhance_edges(self, alpha=1.5):
        """
        Specifically enhance edges using edge detection + blending.
        """
        # Convert to grayscale
        gray = cv2.cvtColor(self.processed, cv2.COLOR_BGR2GRAY)
        
        # Detect edges using Canny
        edges = cv2.Canny(gray, 50, 150)
        
        # Dilate edges slightly to make them more prominent
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Convert edges to 3-channel
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        # Blend with original
        self.processed = cv2.addWeighted(self.processed, 1.0, edges_colored, alpha, 0)
        self.steps.append(f"Edge Enhancement (α={alpha})")
        
        return self
    
    def morphological_operations(self, operation='close', kernel_size=3, iterations=1):
        """
        Apply morphological operations.
        
        Operations: 'open', 'close', 'gradient', 'tophat', 'blackhat'
        """
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        
        if operation == 'close':
            self.processed = cv2.morphologyEx(self.processed, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        elif operation == 'open':
            self.processed = cv2.morphologyEx(self.processed, cv2.MORPH_OPEN, kernel, iterations=iterations)
        elif operation == 'gradient':
            self.processed = cv2.morphologyEx(self.processed, cv2.MORPH_GRADIENT, kernel)
        elif operation == 'tophat':
            self.processed = cv2.morphologyEx(self.processed, cv2.MORPH_TOPHAT, kernel)
        elif operation == 'blackhat':
            self.processed = cv2.morphologyEx(self.processed, cv2.MORPH_BLACKHAT, kernel)
            
        self.steps.append(f"Morphological {operation.capitalize()} (kernel={kernel_size}x{kernel_size})")
        
        return self
    
    def save(self, output_path):
        """Save processed image"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, self.processed)
        print(f"Saved to: {output_path}")
        
    def get_processing_summary(self):
        """Return summary of all processing steps"""
        return "\n".join([f"{i+1}. {step}" for i, step in enumerate(self.steps)])


# Example usage pipeline
def preprocess_puzzle_image(img_number, img_dim, show_steps=True):
    """
    Complete preprocessing pipeline for puzzle images.
    
    Args:
        img_number: Image number/name
        img_dim: Puzzle dimension (2, 4, or 8)
        show_steps: Whether to display intermediate results
    """
    # Load image
    input_path = f'data/raw/Gravity_Falls/puzzle_{img_dim}x{img_dim}/{img_number}.jpg'
    output_path = f'data/processed/Gravity_Falls/{img_dim}x{img_dim}/{img_number}_processed.jpg'
    
    print(f"Processing: {input_path}")
    print("=" * 60)
    
    # Initialize preprocessor
    preprocessor = PuzzlePreprocessor(input_path)
    
    # Pipeline steps
    # Step 1: Noise reduction (preserve edges)
    preprocessor.denoise(method='bilateral', d=9, sigma_color=75, sigma_space=75)
    if show_steps:
        preprocessor.show_comparison("After Denoising")
    
    # Step 2: Enhance contrast (make details pop)
    preprocessor.enhance_contrast(method='clahe', clip_limit=3.0, tile_size=(8, 8))
    if show_steps:
        preprocessor.show_comparison("After Contrast Enhancement")
    
    # Step 3: Sharpen to enhance edges
    preprocessor.sharpen(method='unsharp', sigma=1.0, amount=1.2)
    if show_steps:
        preprocessor.show_comparison("After Sharpening")
    
    # Step 4: Additional edge enhancement (important for edge matching)
    preprocessor.enhance_edges(alpha=0.3)
    if show_steps:
        preprocessor.show_comparison("After Edge Enhancement")
    
    # Optional: Morphological closing to fill small gaps
    # preprocessor.morphological_operations(operation='close', kernel_size=3, iterations=1)
    
    # Save result
    preprocessor.save(output_path)
    
    # Print summary
    print("\nProcessing Steps:")
    print(preprocessor.get_processing_summary())
    print("=" * 60)
    
    return preprocessor


# Main execution
if __name__ == "__main__":
    img_number = input("Enter image number: ")
    img_dim = input("Enter Puzzle dimension (2 or 4 or 8): ")
    
    # Process single image
    preprocessor = preprocess_puzzle_image(img_number, img_dim, show_steps=True)
    
    # Show final comparison
    preprocessor.show_comparison("Final Result")