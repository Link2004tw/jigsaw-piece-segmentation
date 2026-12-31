import cv2

def to_grayscale(img):
    """
    Converts a BGR image to grayscale.

    Parameters:
        img (numpy array): Input image in BGR format (as read by cv2.imread)

    Returns:
        gray (numpy array): Grayscale version of the image
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray

def getImagePath():
    #dim = input("Enter the dimension of the puzzle(2,4,8): ")
    #n = input("Enter the puzzle number: ")
    dim = 4
    n = 4
    image_path = f"data/raw/Gravity_Falls/puzzle_{dim}x{dim}/{n}.jpg"   # Replace with your image path
    return image_path

import math

def detect_grid_size(image_path):
    """
    Detects grid size (2x2, 4x4, or 8x8) by counting square puzzle pieces.
    
    Args:
        image_path: Path to the puzzle image
        
    Returns:
        int: Detected grid size (2, 4, or 8)
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    height, width = img.shape[:2]
    
    # Try multiple detection methods
    methods_results = []
    
    # Method 1: Grid line detection
    grid_size_1 = detect_by_grid_lines(img)
    if grid_size_1:
        methods_results.append(grid_size_1)
        print(f"Method 1 (Grid Lines): {grid_size_1}x{grid_size_1}")
    
    # Method 2: Contour counting
    grid_size_2 = detect_by_piece_count(img)
    if grid_size_2:
        methods_results.append(grid_size_2)
        print(f"Method 2 (Piece Count): {grid_size_2}x{grid_size_2}")
    
    # Method 3: Connected components
    grid_size_3 = detect_by_connected_components(img)
    if grid_size_3:
        methods_results.append(grid_size_3)
        print(f"Method 3 (Connected Components): {grid_size_3}x{grid_size_3}")
    
    # Use majority vote or most common result
    if methods_results:
        grid_size = max(set(methods_results), key=methods_results.count)
    else:
        grid_size = 4  # Default fallback
    
    return grid_size

def detect_by_grid_lines(img):
    """
    Detect grid by finding horizontal and vertical divisions.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Edge detection
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    # Detect lines
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                            minLineLength=min(img.shape[:2]) * 0.3,
                            maxLineGap=20)
    
    if lines is None:
        return None
    
    vertical_positions = []
    horizontal_positions = []
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        
        # Calculate angle
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        
        # Vertical lines (angle close to 90)
        if 80 < angle < 100:
            vertical_positions.append((x1 + x2) // 2)
        # Horizontal lines (angle close to 0 or 180)
        elif angle < 10 or angle > 170:
            horizontal_positions.append((y1 + y2) // 2)
    
    # Cluster lines
    v_lines = cluster_positions(vertical_positions, img.shape[1] // 20)
    h_lines = cluster_positions(horizontal_positions, img.shape[0] // 20)
    
    # Number of lines = grid_size - 1
    if v_lines and h_lines:
        avg_divisions = (len(v_lines) + len(h_lines)) / 2
        grid_size = round(avg_divisions + 1)
        return closest_valid_size(grid_size)
    
    return None

def detect_by_piece_count(img):
    """
    Detect grid by counting individual puzzle pieces.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Try multiple thresholding methods
    piece_counts = []
    
    # Method 1: Adaptive threshold
    thresh1 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 11, 2)
    count1 = count_pieces(thresh1, img.shape[0] * img.shape[1])
    if count1 > 0:
        piece_counts.append(count1)
    
    # Method 2: Otsu's threshold
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count2 = count_pieces(thresh2, img.shape[0] * img.shape[1])
    if count2 > 0:
        piece_counts.append(count2)
    
    # Method 3: Inverted threshold
    _, thresh3 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count3 = count_pieces(thresh3, img.shape[0] * img.shape[1])
    if count3 > 0:
        piece_counts.append(count3)
    
    # Method 4: Edge-based detection
    edges = cv2.Canny(gray, 30, 100)
    kernel = np.ones((3, 3), np.uint8)
    edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    count4 = count_pieces(edges_closed, img.shape[0] * img.shape[1])
    if count4 > 0:
        piece_counts.append(count4)
    
    print(f"  Piece counts from different methods: {piece_counts}")
    
    if not piece_counts:
        return None
    
    # Use the count that matches valid grid sizes best
    valid_totals = [4, 16, 64]  # 2x2, 4x4, 8x8
    best_count = min(piece_counts, key=lambda c: min(abs(c - v) for v in valid_totals))
    
    print(f"  Best piece count: {best_count}")
    
    # Calculate grid size from piece count
    grid_size = math.sqrt(best_count)
    return closest_valid_size(round(grid_size))

def count_pieces(thresh, img_area):
    """
    Count valid puzzle pieces in a thresholded image.
    """
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    piece_count = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Adjusted size range: between 0.3% and 35% of image
        if 0.003 * img_area < area < 0.35 * img_area:
            # Check if it's roughly square-shaped
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / h if h > 0 else 0
            if 0.4 < aspect_ratio < 2.5:  # More lenient aspect ratio
                piece_count += 1
    
    return piece_count

def detect_by_connected_components(img):
    """
    Detect grid using connected components analysis.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    component_counts = []
    
    # Method 1: Standard binary threshold
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    count1 = count_components(thresh1, img.shape[0] * img.shape[1])
    if count1 > 0:
        component_counts.append(count1)
    
    # Method 2: Inverted threshold
    _, thresh2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count2 = count_components(thresh2, img.shape[0] * img.shape[1])
    if count2 > 0:
        component_counts.append(count2)
    
    # Method 3: Morphological operations
    kernel = np.ones((3, 3), np.uint8)
    morph = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel, iterations=2)
    morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel, iterations=1)
    count3 = count_components(morph, img.shape[0] * img.shape[1])
    if count3 > 0:
        component_counts.append(count3)
    
    print(f"  Component counts: {component_counts}")
    
    if not component_counts:
        return None
    
    # Use the count closest to valid grid sizes
    valid_totals = [4, 16, 64]
    best_count = min(component_counts, key=lambda c: min(abs(c - v) for v in valid_totals))
    
    print(f"  Best component count: {best_count}")
    
    grid_size = math.sqrt(best_count)
    return closest_valid_size(round(grid_size))

def count_components(thresh, img_area):
    """
    Count valid connected components.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    
    valid_pieces = 0
    
    # Count valid components (skip background label 0)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        # Adjusted size filter: 0.3% to 35%
        if 0.003 * img_area < area < 0.35 * img_area:
            valid_pieces += 1
    
    return valid_pieces

def cluster_positions(positions, min_distance):
    """
    Cluster nearby positions together.
    """
    if not positions:
        return []
    
    positions = sorted(positions)
    clusters = []
    current_cluster = [positions[0]]
    
    for i in range(1, len(positions)):
        if positions[i] - positions[i-1] < min_distance:
            current_cluster.append(positions[i])
        else:
            clusters.append(int(np.mean(current_cluster)))
            current_cluster = [positions[i]]
    
    clusters.append(int(np.mean(current_cluster)))
    
    return clusters

def closest_valid_size(size):
    """
    Return the closest valid grid size (2, 4, or 8).
    """
    valid_sizes = [2, 4, 8]
    return min(valid_sizes, key=lambda x: abs(x - size))

def visualize_detection(image_path, grid_size):
    """
    Visualize the detected grid on the image.
    
    Args:
        image_path: Path to image
        grid_size: Detected grid size
    """
    img = cv2.imread(image_path)
    height, width = img.shape[:2]
    
    # Create overlay
    overlay = img.copy()
    
    # Draw grid lines
    step_x = width // grid_size
    step_y = height // grid_size
    
    for i in range(1, grid_size):
        # Vertical lines
        cv2.line(overlay, (i * step_x, 0), (i * step_x, height), (0, 0, 255), 3)
        # Horizontal lines
        cv2.line(overlay, (0, i * step_y), (width, i * step_y), (0, 0, 255), 3)
    
    # Blend with original
    alpha = 0.7
    result = cv2.addWeighted(img, alpha, overlay, 1 - alpha, 0)
    
    # Add text with background
    text = f"{grid_size}x{grid_size} Grid ({grid_size*grid_size} pieces)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 3
    
    # Get text size for background rectangle
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(result, (5, 5), (text_width + 15, text_height + 20), (0, 0, 0), -1)
    cv2.putText(result, text, (10, text_height + 10), font, font_scale, (0, 255, 0), thickness)
    
    # Save result
    output_path = image_path.rsplit('.', 1)[0] + '_detected.jpg'
    cv2.imwrite(output_path, result)
    print(f"\n✓ Visualization saved to: {output_path}")
    
    return result

# Example usage
if __name__ == "__main__":
    # Replace with your image path
    image_path = getImagePath()
    
    try:
        print("Analyzing puzzle image...\n")
        grid_size = detect_grid_size(image_path)
        total_pieces = grid_size * grid_size
        
        print(f"\n{'='*50}")
        print(f"✓ FINAL RESULT: {grid_size}x{grid_size} grid")
        print(f"✓ Total pieces: {total_pieces}")
        print(f"{'='*50}\n")
        
        # Create visualization
        visualize_detection(image_path, grid_size)
        
    except Exception as e:
        print(f"Error: {e}")