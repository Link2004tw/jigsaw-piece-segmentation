import cv2
import numpy as np
from matplotlib import pyplot as plt

def detect_grid_size(edges, possible_sizes=[2, 4, 8]):
    """
    Detect the most likely grid size (2x2, 4x4, or 8x8) based on edge patterns.
    
    Args:
        edges: Edge-detected image
        possible_sizes: List of possible grid sizes to test
    
    Returns:
        n: Detected grid size
    """
    h, w = edges.shape
    best_n = 2
    best_score = 0
    
    for n in possible_sizes:
        cell_h = h // n
        cell_w = w // n
        score = 0
        
        # Check horizontal grid lines
        for i in range(1, n):
            y = i * cell_h
            strip = edges[max(0, y-2):min(h, y+2), :]
            score += np.sum(strip)
        
        # Check vertical grid lines
        for i in range(1, n):
            x = i * cell_w
            strip = edges[:, max(0, x-2):min(w, x+2)]
            score += np.sum(strip)
        
        # Normalize by number of grid lines
        score /= (2 * (n - 1))
        
        if score > best_score:
            best_score = score
            best_n = n
    
    return best_n


def segment_puzzle_pieces(image_path, n=None):
    """
    Segment puzzle pieces in an nxn grid, only cutting where edges are visible.
    
    Args:
        image_path: Path to the puzzle image
        n: Grid size (2, 4, or 8). If None, will auto-detect.
    
    Returns:
        segments: List of segment masks
        labeled_image: Image with segments labeled
        n: Detected/used grid size
    """
    # Read image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    
    # Edge detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    # Auto-detect grid size if not provided
    if n is None:
        n = detect_grid_size(edges)
        print(f"Auto-detected grid size: {n}x{n}")
    
    # Calculate grid cell size
    cell_h = h // n
    cell_w = w // n
    
    # Create adjacency matrix for grid cells
    adjacency = np.ones((n*n, n*n), dtype=bool)
    np.fill_diagonal(adjacency, False)
    
    # Check horizontal boundaries
    for row in range(n):
        for col in range(n - 1):
            # Extract boundary region between cells
            y1 = row * cell_h
            y2 = (row + 1) * cell_h
            x_boundary = (col + 1) * cell_w
            
            # Check a strip around the boundary
            strip_width = max(5, min(cell_w, cell_h) // 20)
            boundary_strip = edges[y1:y2, 
                                   max(0, x_boundary-strip_width):min(w, x_boundary+strip_width)]
            
            # If strong edge detected, mark as separated
            edge_strength = np.sum(boundary_strip) / boundary_strip.size
            threshold = 10  # Adjust based on testing
            
            if edge_strength > threshold:
                cell1 = row * n + col
                cell2 = row * n + (col + 1)
                adjacency[cell1, cell2] = False
                adjacency[cell2, cell1] = False
    
    # Check vertical boundaries
    for row in range(n - 1):
        for col in range(n):
            y_boundary = (row + 1) * cell_h
            x1 = col * cell_w
            x2 = (col + 1) * cell_w
            
            strip_width = max(5, min(cell_w, cell_h) // 20)
            boundary_strip = edges[max(0, y_boundary-strip_width):min(h, y_boundary+strip_width),
                                   x1:x2]
            
            edge_strength = np.sum(boundary_strip) / boundary_strip.size
            threshold = 10
            
            if edge_strength > threshold:
                cell1 = row * n + col
                cell2 = (row + 1) * n + col
                adjacency[cell1, cell2] = False
                adjacency[cell2, cell1] = False
    
    # Find connected components using Union-Find
    parent = list(range(n * n))
    
    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
    
    # Union adjacent cells
    for i in range(n * n):
        for j in range(i + 1, n * n):
            if adjacency[i, j]:
                union(i, j)
    
    # Group cells by segment
    segments = {}
    for i in range(n * n):
        root = find(i)
        if root not in segments:
            segments[root] = []
        segments[root].append(i)
    
    # Create labeled image
    labeled_img = np.zeros((h, w, 3), dtype=np.uint8)
    colors = plt.cm.tab20(np.linspace(0, 1, len(segments)))[:, :3] * 255
    
    for idx, (root, cells) in enumerate(segments.items()):
        color = colors[idx].astype(np.uint8)
        for cell in cells:
            row = cell // n
            col = cell % n
            y1, y2 = row * cell_h, (row + 1) * cell_h
            x1, x2 = col * cell_w, (col + 1) * cell_w
            labeled_img[y1:y2, x1:x2] = color
    
    # Blend with original
    result = cv2.addWeighted(img_rgb, 0.6, labeled_img, 0.4, 0)
    
    # Draw boundaries
    for row in range(n):
        for col in range(n - 1):
            cell1 = row * n + col
            cell2 = row * n + (col + 1)
            if not adjacency[cell1, cell2]:
                x = (col + 1) * cell_w
                cv2.line(result, (x, row * cell_h), (x, (row + 1) * cell_h), (255, 0, 0), 3)
    
    for row in range(n - 1):
        for col in range(n):
            cell1 = row * n + col
            cell2 = (row + 1) * n + col
            if not adjacency[cell1, cell2]:
                y = (row + 1) * cell_h
                cv2.line(result, (col * cell_w, y), ((col + 1) * cell_w, y), (255, 0, 0), 3)
    
    return segments, result, edges, n
def getImagePath():
    dim = input("Enter the dimension of the puzzle(2,4,8): ")
    n = input("Enter the puzzle number: ")
    image_path = f"data/raw/Gravity_Falls/puzzle_{dim}x{dim}/{n}.jpg"   # Replace with your image path
    return image_path


# Example usage
if __name__ == "__main__":
    image_path = getImagePath()  # Replace with your image path
    
    # Auto-detect grid size
    segments, result, edges, n = segment_puzzle_pieces(image_path)
    
    # Or specify grid size manually
    # segments, result, edges, n = segment_puzzle_pieces(image_path, n=4)
    
    print(f"Found {len(segments)} segments:")
    for idx, (root, cells) in enumerate(segments.items()):
        print(f"Segment {idx+1}: {len(cells)} connected pieces")
    
    # Display results
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    axes[0].imshow(img_rgb)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    axes[1].imshow(edges, cmap='gray')
    axes[1].set_title("Edge Detection")
    axes[1].axis('off')
    
    axes[2].imshow(result)
    axes[2].set_title(f"Segmented Pieces (n={n})")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()




