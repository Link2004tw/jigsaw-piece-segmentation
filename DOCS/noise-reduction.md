# Noise reduction — why each filter was chosen

The filter choices behind the Milestone 1 preprocessing pipeline for the
puzzle images (2×2, 4×4, and 8×8), and why they fit this dataset.

The original dataset consists of **cartoon-style Gravity Falls images**, which have:

- strong edges,
- large flat color regions,
- clean outlines,
- minimal real-world camera noise.

Because of these characteristics, we selected filters that **smooth color noise while preserving important edges** used for puzzle segmentation.

---

# ✅ **1. Grayscale Conversion**

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
```

### **Why we use it**

- Simplifies the image by removing color channels
- Reduces computational cost
- Makes thresholding and edge detection more stable
- Required for most OpenCV binary image operations

Cartoon images still have strong contrast in grayscale, so no important information is lost.

---

# ✅ **2. Bilateral Filter (Primary Noise Reduction)**

```python
clean = cv2.bilateralFilter(gray, 9, 75, 75)
```

### **Why this filter was chosen**

The **bilateral filter** is the best choice for cartoon/comic images because:

- ✔ **Preserves edges** (very important for puzzle boundaries)
- ✔ Smooths flat colored areas without blurring outlines
- ✔ Prevents the edge-destruction caused by Gaussian/median filters

Cartoon images rely heavily on hard outlines, so this filter is ideal.

---

# ✅ **3. Gaussian Blur (Light Smoothing)**

```python
blur = cv2.GaussianBlur(clean, (3,3), 0)
```

### **Why we use it**

- Removes remaining high-frequency noise
- Helps adaptive thresholding produce cleaner binary regions
- Applied lightly to avoid losing edge sharpness

This small amount of blur stabilizes thresholding without erasing puzzle boundaries.

---

# ✅ **4. Adaptive Thresholding**

```python
thresh = cv2.adaptiveThreshold(
    blur, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    11, 2
)
```

### **Why we use Adaptive Threshold (instead of simple thresholding)**

- Works better with **uneven lighting** or **region-to-region variation**
- Produces sharper binary edges for segmentation
- Avoids losing detail in dark/light transitions within the image

### **Why we use THRESH_BINARY_INV**

- Produces **white foreground on black background**
- Easier to process with contour detection & segmentation
- Standard practice in puzzle/grid extraction pipelines

---

# ⭐ **Pipeline Summary**

| Step | Filter             | Purpose                                                      |
| ---- | ------------------ | ------------------------------------------------------------ |
| 1    | Grayscale          | Simplify image & prepare for binary ops                      |
| 2    | Bilateral Filter   | Main noise reduction while **preserving edges**              |
| 3    | Gaussian Blur      | Additional smoothing for stable thresholding                 |
| 4    | Adaptive Threshold | Convert to binary for segmentation, handles lighting changes |

This stack gives the best balance between **cleaning**, **sharpness**, and **feature preservation**.

---

# 🎯 **Why this pipeline is ideal for puzzle segmentation**

- Keeps outlines crisp (important for tile boundaries)
- Reduces noise without losing cartoon details
- Produces clean binary masks for extracting puzzle pieces
- Works consistently across 2×2, 4×4, and 8×8 puzzle dimensions

---
