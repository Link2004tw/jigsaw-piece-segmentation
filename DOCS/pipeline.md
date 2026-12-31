# Milestone 1 pipeline

The full processing flow the modules implement: from a raw image of
scattered pieces to per-piece color crops + edge maps, ready for the
matching stage (Milestone 2, separate work).

```mermaid
flowchart TD
    A["Start: Input Image<br/>(Scattered Jigsaw Puzzle Pieces)"] --> B["1. Load Image<br/>(Optional: Resize for speed)"]
    
    B --> C["2. Noise Reduction<br/>Gaussian + Median or Bilateral Filter"]
    C --> D["3. Edge-Aware Enhancement<br/>CLAHE + Unsharp Mask<br/>or Morphological Gradient"]
    
    D --> E["4. Convert to Grayscale"]
    E --> F["5. Robust Binarization<br/>Adaptive Thresholding + Otsu<br/>or GrabCut / FloodFill if uniform background"]
    
    F --> G["6. Morphological Cleanup<br/>Closing → fill holes<br/>Opening → remove small noise"]
    
    G --> H["7. Find External Contours<br/>RETR_EXTERNAL, CHAIN_APPROX_NONE"]
    H --> I["8. Filter Contours<br/>Area, Aspect Ratio, Convexity<br/>Remove noise & table edges"]
    
    I --> J{{"9. Pieces Touching<br/>or Overlapping?"}}
    J -- Yes --> K["Handle Overlaps<br/>Distance Transform + Watershed<br/>or Erosion + Connected Components"]
    J -- No --> L[Valid Puzzle Piece Contours]
    K --> L
    
    L --> M{For Each Detected Piece}
    M --> N["10. Compute Tight Bounding Box<br/>(or minAreaRect for alignment)"]
    N --> O["11. Crop Color Image + Create Binary Mask"]
    
    O --> P["12. Contour Cleaning<br/>approxPolyDP (ε ≈ 1–2 px)"]
    P --> Q["13. Detect 4 Corners<br/>Harris / Curvature maxima<br/>or Quadrilateral fitting"]
    
    Q --> R["14. Split into 4 Edge Contours<br/>Ordered Clockwise"]
    R --> S["15. Assign Unique ID<br/>(piece_001, piece_002, ...)"]
    
    S --> T["16. Save Piece Data (.pkl or .npz)<br/>• id<br/>• bbox & angle<br/>• cropped_color (RGB)<br/>• mask (binary)<br/>• full_contour<br/>• edges[4]<br/>• corner_indices"]
    
    T --> U{All Pieces Processed?}
    U -- No --> M
    U -- Yes --> V["17. Save Manifest File<br/>pieces_manifest.json"]
    
    V --> W["18. Generate Visualization<br/>• Original + detected contours<br/>• Grid of all cropped pieces<br/>• Each edge highlighted in color"]
    
    W --> X["End: Milestone 1 Complete<br/>pieces_db/ ready for matching"]
    
    style A fill:#e3f2fd,stroke:#1565c0
    style X fill:#e8f5e8,stroke:#2e7d32
    style J fill:#fff3e0,stroke:#ef6c00
    style U fill:#fff3e0,stroke:#ef6c00
```

The load → denoise → enhance → binarize → clean → segment flow is
implemented across `main.py` (preprocessing toolkit),
`src/grid_size_detection.py` / `src/grid_edge_scoring.py` (grid size) and
`src/segmentation_grid.py` / `src/segmentation_uniform.py` (the
contour-extraction and grid variants of the segmentation step).
