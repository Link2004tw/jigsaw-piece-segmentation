import cv2
import numpy as np
from collections import Counter

def fft_piece_size(image_path, debug=False):
    img = cv2.imread(image_path, 0)  # grayscale
    h, w = img.shape

    # Apply FFT
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    # Sum FFT energy along axes
    vertical_freq = np.sum(magnitude, axis=0)   # vertical direction
    horizontal_freq = np.sum(magnitude, axis=1) # horizontal direction

    # Peaks correspond to periodic tile spacing
    def find_peak_spacing(signal):
        signal = signal - np.min(signal)
        thresh = 0.6 * np.max(signal)
        idx = np.where(signal > thresh)[0]

        # Find distances between peak groups
        groups = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
        centers = [int(np.mean(g)) for g in groups]

        # Convert frequency to spatial domain
        spacings = []
        for i in range(1, len(centers)-1):
            freq = abs(centers[i] - centers[i-1])
            if freq > 0:
                spacings.append(w // freq)

        return spacings

    v_sizes = find_peak_spacing(vertical_freq)
    h_sizes = find_peak_spacing(horizontal_freq)

    # Get the most common tile size
    all_sizes = v_sizes + h_sizes
    piece_size = Counter(all_sizes).most_common(1)[0][0]

    if debug:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(12,3))
        plt.plot(vertical_freq)
        plt.title("Vertical FFT frequency profile")
        plt.show()

        plt.figure(figsize=(12,3))
        plt.plot(horizontal_freq)
        plt.title("Horizontal FFT frequency profile")
        plt.show()

    return piece_size


def cut_image_into_squares(image_path, size):
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    pieces = []
    k = 0
    for y in range(0, h, size):
        for x in range(0, w, size):
            piece = img[y:y+size, x:x+size]
            pieces.append(piece)
            cv2.imwrite(f"piece_{k}.png", piece)
            k += 1
    print("Saved", k, "pieces.")


img_path = "data/raw/Gravity_Falls/puzzle_4x4/1.jpg"
size = fft_piece_size(img_path, debug=True)
print("Detected piece size:", size)

cut_image_into_squares(img_path, size)

from matplotlib import pyplot as plt
import os

current_dir = os.path.dirname(os.path.abspath(__file__))

# go from src/ → data/raw/Gravity_Falls
base_path = os.path.join(current_dir, "..", "data", "raw", "Gravity_Falls")
base_path = os.path.abspath(base_path)  # normalize

# Map folder names to grid dimensions
folder_configs = {
    "puzzle_2x2": 2,
    "puzzle_4x4": 4,
    "puzzle_8x8": 8
}

images = {}

def pad_inverted(img, pad=1):
    inverted = 255 - img
    h, w = img.shape[:2]
    #new shape is h+2 and w+2
    padded = np.empty((h + 2*pad, w + 2*pad), dtype=img.dtype)
    
    # centering el image nfsaha
    padded[pad:-pad, pad:-pad] = img
    
    # calculating el 4 paddings edges
    padded[:pad, pad:-pad]  = inverted[0, :][np.newaxis, :].repeat(pad, axis=0)      # top
    padded[-pad:, pad:-pad] = inverted[-1, :][np.newaxis, :].repeat(pad, axis=0)     # bottom
    padded[pad:-pad, :pad]  = inverted[:, 0][:, np.newaxis].repeat(pad, axis=1)  # left
    padded[pad:-pad, -pad:] = inverted[:, -1][:, np.newaxis].repeat(pad, axis=1)     # right
    
    # el corners
    padded[:pad, :pad]         = inverted[0, 0]
    padded[:pad, -pad:]        = inverted[0, -1]
    padded[-pad:, :pad]        = inverted[-1, 0]
    padded[-pad:, -pad:]       = inverted[-1, -1]
    
    return padded

for folder in folder_configs.keys():
    folder_path = os.path.join(base_path, folder)
    files = sorted(os.listdir(folder_path))

    imgs = []
    for f in files:
        img_path = os.path.join(folder_path, f)
        img = cv2.imread(img_path)
        if img is not None:
            imgs.append(img)
    images[folder] = imgs

print("Loaded successfully!")

for folder, img_list in images.items():
    grid_size = folder_configs[folder]  # 2, 4, or 8
    
    for index, img in enumerate(img_list):
        img = images[folder][index]
        h, w = img.shape[:2]
        
        # Convert to grayscale
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_gray_padded = pad_inverted(img_gray, pad=1)
        
        # Apply Gaussian blur to reduce noise
        img_blurred = cv2.GaussianBlur(img_gray_padded, (3, 3), 0)
        
        # Edge detection
        edges = cv2.Canny(img_blurred, threshold1=40, threshold2=150)
        
        h_padded, w_padded = img_gray_padded.shape[:2]
        
        # Calculate uniform piece size
        piece_height = h / grid_size
        piece_width = w / grid_size
        
        print(f"\nProcessing {folder}/image_{index}:")
        print(f"  Image size: {h}x{w}")
        print(f"  Grid: {grid_size}x{grid_size}")
        print(f"  Piece size: {piece_height:.1f}x{piece_width:.1f}")
        
        # Generate uniform grid boundaries
        # For original image (no padding)
        x_lines_oj = []
        y_lines_oj = []
        
        # For edge image (with padding)
        x_lines_edges = []
        y_lines_edges = []
        
        # Generate boundaries for each row
        for i in range(grid_size + 1):
            y_oj = int(round(i * piece_height))
            y_edge = y_oj + 1  # Account for padding
            
            x_lines_oj.append(y_oj)
            x_lines_edges.append(y_edge)
        
        # Generate boundaries for each column
        for i in range(grid_size + 1):
            x_oj = int(round(i * piece_width))
            x_edge = x_oj + 1  # Account for padding
            
            y_lines_oj.append(x_oj)
            y_lines_edges.append(x_edge)
        
        # Clip to image boundaries
        x_lines_oj = [max(0, min(h, y)) for y in x_lines_oj]
        y_lines_oj = [max(0, min(w, x)) for x in y_lines_oj]
        x_lines_edges = [max(0, min(h_padded, y)) for y in x_lines_edges]
        y_lines_edges = [max(0, min(w_padded, x)) for x in y_lines_edges]
        
        print(f"  Generated {len(x_lines_oj)-1} rows and {len(y_lines_oj)-1} columns")
        
        # Extract pieces
        idx = 0
        mapping = {}
        
        for j in range(len(x_lines_oj) - 1):         # rows
            for i in range(len(y_lines_oj) - 1):     # columns

                # ---- original piece ----
                orig_piece = img[
                    x_lines_oj[j] : x_lines_oj[j+1],          # row range
                    y_lines_oj[i] : y_lines_oj[i+1]           # col range
                ]

                # ---- edge-based piece ----
                edge_piece = edges[
                    x_lines_edges[j] : x_lines_edges[j+1],    # row range
                    y_lines_edges[i] : y_lines_edges[i+1]     # col range
                ]

                # save tuple: (original_piece, edge_piece)
                mapping[idx] = (orig_piece, edge_piece)
                idx += 1
        
        # Save pieces
        output_root = os.path.join(current_dir, "..", "data", "processed")
        output_root = os.path.abspath(output_root)
        folder_out = os.path.join(output_root, folder)
        image_name = f"image_{index}"
        image_out_folder = os.path.join(folder_out, image_name)

        os.makedirs(image_out_folder, exist_ok=True)

        print(f"  Saving {len(mapping)} pieces to {image_out_folder}")

        for k, (orig_piece, edge_piece) in mapping.items():
            # File names
            orig_path = os.path.join(image_out_folder, f"piece_{k}_orig.png")
            edge_path = os.path.join(image_out_folder, f"piece_{k}_edge.png")

            # Save original RGB piece
            cv2.imwrite(orig_path, orig_piece)

            # Save edge piece (grayscale)
            cv2.imwrite(edge_path, edge_piece)
        
        # Optional: Save debug visualization
        debug_grid = img.copy()
        
        # Draw grid lines
        for y in x_lines_oj:
            cv2.line(debug_grid, (0, y), (w - 1, y), (0, 0, 255), 2)
        
        for x in y_lines_oj:
            cv2.line(debug_grid, (x, 0), (x, h - 1), (0, 255, 0), 2)
        
        # Number each piece
        for j in range(len(x_lines_oj) - 1):
            for i in range(len(y_lines_oj) - 1):
                piece_num = j * (len(y_lines_oj) - 1) + i
                center_y = (x_lines_oj[j] + x_lines_oj[j+1]) // 2
                center_x = (y_lines_oj[i] + y_lines_oj[i+1]) // 2
                
                cv2.putText(debug_grid, str(piece_num), (center_x - 10, center_y + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        
        debug_path = os.path.join(image_out_folder, "debug_grid.png")
        cv2.imwrite(debug_path, debug_grid)

print("\nProcessing complete!")
