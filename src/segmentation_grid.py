import cv2
import numpy as np
from matplotlib import pyplot as plt
import os

current_dir = os.path.dirname(os.path.abspath(__file__))

# go from src/ → data/raw/Gravity_Falls
base_path = os.path.join(current_dir, "..", "data", "raw", "Gravity_Falls")
base_path = os.path.abspath(base_path)  # normalize

folders = ["puzzle_2x2", "puzzle_4x4", "puzzle_8x8"]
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

for folder in folders:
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
    for index, img in enumerate(img_list):
        img = images[folder][index]
        h, w = img.shape[:2]
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_gray_padded = pad_inverted(img_gray, pad=1)
        edges = cv2.Canny(img_gray_padded, threshold1=50, threshold2=180)
        h, w = img_gray_padded.shape[:2]
        num_cells = 8

        grid_mask = np.full((h, w), 0, dtype=np.uint8) #image kolaha black

        spacing_y = (h - 2) / num_cells #space between piece edges (piece size)
        spacing_x = (w - 2) / num_cells
        line_thickness = 1 #sharpest possible edges

        for i in range(1, num_cells + 1):
            y = int(round(1 + i * spacing_y))
            cv2.line(grid_mask, (0, y), (w - 1, y), 255, line_thickness)  # horizontal lines in white

        for i in range(1, num_cells + 1):
            x = int(round(1 + i * spacing_x))
            cv2.line(grid_mask, (x, 0), (x, h - 1), 255, line_thickness)  # vertical lines in white

        # the outer(padded) cells
        grid_mask[0, :] = 255
        grid_mask[-1, :] = 255
        grid_mask[:, 0] = 255
        grid_mask[:, -1] = 255

        grid_edges = cv2.bitwise_and(edges, edges, mask=grid_mask)
        kernel_h = np.ones((1, 5), np.uint8)   # close hosrisontal 3 pixel gaps
        kernel_v = np.ones((5, 1), np.uint8)   # close vertical 3 pixel gaps

        grid_edges = cv2.morphologyEx(grid_edges, cv2.MORPH_CLOSE, kernel_h, iterations=1)
        grid_edges = cv2.morphologyEx(grid_edges, cv2.MORPH_CLOSE, kernel_v, iterations=1)

        #step 6:if a threshold of white pixels is met this is def a piece edge =>set all of it to 1 else it is regular edges intersecting
        #with the plaves where 8x8 grid edges is present so set it to 0
        threshold=0.5
        x_lines_edges=[1]
        x_lines_oj=[0]
        y_lines_edges=[1]
        y_lines_oj=[0]
        reinforced_grid = grid_edges.copy()
        for i in range(1, num_cells):
            y = int(round(1+i * spacing_y))
            x= int(round( 1+i * spacing_x))
            # print(f"grid_edges[1:225, {x}].mean()= {grid_edges[1:225, x].mean()/255}")
            # print(f"grid_edges[{y}, 1:225].mean()= {grid_edges[y, 1:225].mean()/255}")
            if grid_edges[1:225, x].mean() >= 255*threshold:
                y_lines_edges.append(y)
                y_lines_oj.append(y-1)
            if grid_edges[y, 1:225].mean() >= 255*threshold:
                x_lines_edges.append(x)
                x_lines_oj.append(x-1)
        #padded edgest are always included
        x_lines_edges.append(225)
        x_lines_oj.append(224)
        y_lines_edges.append(225)
        y_lines_oj.append(224)

    # Loop over grid cells (i = horizontal index, j = vertical index)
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
        output_root = os.path.join(current_dir, "..", "data", "processed")
        output_root = os.path.abspath(output_root)
        folder_out = os.path.join(output_root, folder)          # puzzle_2x2 or puzzle_4x4...
        image_name = f"image_{index}"                 # or use index directly
        image_out_folder = os.path.join(folder_out, image_name)

        os.makedirs(image_out_folder, exist_ok=True)

        print(f"Saving {len(mapping)} pieces to {image_out_folder}")

        for k, (orig_piece, edge_piece) in mapping.items():

            # File names
            orig_path = os.path.join(image_out_folder, f"piece_{k}_orig.png")
            edge_path = os.path.join(image_out_folder, f"piece_{k}_edge.png")

            # Save original RGB piece
            cv2.imwrite(orig_path, orig_piece)

            # Save edge piece (grayscale)
            cv2.imwrite(edge_path, edge_piece)

                
        # --- DISPLAY instead of saving ---
        plt.figure(figsize=(12, 6))
        plt.suptitle(f"{folder} - Image {index} - Original + Pieces")

        # Show original full image first
        plt.subplot(1, len(mapping)+1, 1)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title("Original Image")
        plt.axis("off")

        # Show all pieces
        for k, (orig_piece, edge_piece) in mapping.items():
            plt.subplot(1, len(mapping)+1, k+2)
            # Stack original piece and edge piece vertically
            combined = np.vstack([
                cv2.cvtColor(orig_piece, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(edge_piece, cv2.COLOR_GRAY2RGB)  # convert grayscale to 3-channel for stacking
            ])
            plt.imshow(combined)
            plt.title(f"Piece {k}")
            plt.axis("off")

        plt.tight_layout()
        plt.show()

        # output_root = os.path.join(current_dir, "..", "data", "processed")
        # output_root = os.path.abspath(output_root)
        # folder_out = os.path.join(output_root, folder)          # puzzle_2x2 or puzzle_4x4...
        # image_name = f"image_{index}"                 # or use index directly
        # image_out_folder = os.path.join(folder_out, image_name)

        # os.makedirs(image_out_folder, exist_ok=True)

        # print(f"Saving {len(mapping)} pieces to {image_out_folder}")

        # for k, (orig_piece, edge_piece) in mapping.items():

        #     # File names
        #     orig_path = os.path.join(image_out_folder, f"piece_{k}_orig.png")
        #     edge_path = os.path.join(image_out_folder, f"piece_{k}_edge.png")

        #     # Save original RGB piece
        #     cv2.imwrite(orig_path, orig_piece)

        #     # Save edge piece (grayscale)
        #     cv2.imwrite(edge_path, edge_piece)


                