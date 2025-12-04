# Lane Detection and Track Segmentation

## Overview

This project implements a comprehensive computer vision solution for detecting lane boundaries and track segmentation in images. The implementation uses custom algorithms without relying on high-level OpenCV functions, providing educational insights into the underlying mechanics of image processing and line detection.

**Course**: COL780 / JRL780  
**Assignment**: Assignment 1

## Features

- **Dual-Mode Image Processing**: Separate optimized pipelines for grass and non-grass environments
- **Custom Canny Edge Detection**: Full manual implementation including:
  - Bilateral filtering for noise reduction
  - Sobel gradient computation
  - Non-maximum suppression
  - Double thresholding with hysteresis
  - Hysteresis edge tracking
- **Manual Hough Transform**: Custom line detection without OpenCV's `HoughLines`
- **Lane Boundary Detection**: Straight line detection with angular binning
- **Curved Track Detection**: Polynomial fitting for curved boundaries
- **LAB Color Space Segmentation**: Track isolation in grass environments
- **CLAHE Enhancement**: Contrast limited adaptive histogram equalization
- **Color Space Conversions**: Custom BGR↔HSV, BGR↔LAB implementations
- **Line Quality Metrics**: Intersection-based analysis for Task 2

## Project Structure

```
COL780/Assignment1/
├── main.py                              # Main execution script
├── README.md                            # This file
├── COL780_A1.pdf                        # Assignment specifications
├── input_grass/                         # Test images (grass type)
├── input_nongrass/                      # Test images (non-grass type)
├── Task1_output_images/                 # Output directory for Task 1
├── Canny_output/                        # Edge detection visualizations
└── results_task2.csv                    # Task 2 output (sample)
```

## Usage

### Installation

```bash
pip install numpy opencv-python matplotlib
```

### Task 1: Process Images and Detect Lane Boundaries

Detect lane boundaries in images and save visualized outputs.

```bash
python main.py 1 <input_image_directory> <output_image_directory>
```

**Example** (Grass environment):
```bash
python main.py 1 input_grass Task1_output_images
```

**Example** (Non-grass environment):
```bash
python main.py 1 input_nongrass Task1_output_images
```

### Task 2: Generate Line Fit Quality Metrics

Process images and compute intersection-based line fit measures. Results are saved to a CSV file.

```bash
python main.py 2 <input_image_directory> <output_csv_file>
```

**Example**:
```bash
python main.py 2 input_grass results_task2.csv
```

**CSV Output Format**:
```
Image File,Line Fit Measure
image1.jpg,245.67
image2.jpg,189.34
```

## Algorithm Details

### Image Type Classification

The script automatically detects image type based on color dominance:

```python
if is_green_dominant(image):
    # Grass environment: use LAB segmentation + specific parameters
else:
    # Non-grass environment: use standard preprocessing
```

### Processing Pipeline

#### Grass Environments (Green-Dominant)
1. **Color Segmentation**: LAB-based track mask generation
2. **Enhancement**: CLAHE on L and V channels
3. **Edge Detection**: Canny with optimized thresholds (low=0.18, high=0.32)
4. **Line Detection**: Hough transform with parameters:
   - `vote_threshold=53`
   - `bin_size=8°`
   - `best_k=2` (lines per bin)
   - Angle filtering: 80-107° removed, 0-3° removed

#### Non-Grass Environments (Red-Dominant)
1. **Preprocessing**: Bilateral filtering + CLAHE on grayscale
2. **Edge Detection**: Canny with optimized thresholds (low=0.17, high=0.33)
3. **Line Detection**: Hough transform with parameters:
   - `vote_threshold=45`
   - `bin_size=12°`
   - `best_k=1` (line per bin)
   - Angle filtering: 80-105° removed, 0-5° and 175-179° removed

### Core Algorithms

#### 1. Canny Edge Detection Pipeline

```python
# Step 1: Bilateral Filtering
edges = canny_edge_detection_grasstype(img)
# Returns: Binary edge map (0 or 255)
```

**Components**:
- **Bilateral Filter**: Preserves edges while reducing noise
  - Spatial kernel (Gaussian)
  - Intensity kernel (color difference)
- **Sobel Filters**: Compute gradient magnitude and direction
- **Non-Maximum Suppression**: Thin edges to 1-pixel width
- **Double Thresholding**: Classify pixels as strong, weak, or non-edge
- **Hysteresis**: Connect weak edges to strong edges

#### 2. Hough Transform

```python
lane_img = detect_lane_boundaries_grasstype(orig_img, edges)
```

**Process**:
1. **Accumulator Construction**: Vote for each (ρ, θ) pair
   - ρ: perpendicular distance from origin
   - θ: angle of perpendicular (0° to 180°)

2. **Line Extraction**: Collect lines exceeding vote threshold

3. **Angular Binning**: Group lines by angle
   ```
   bin_index = int(angle_deg // bin_size)
   ```

4. **Line Selection**: Select best K lines per bin by vote count

5. **Filtering**: Remove lines by:
   - Angular ranges (specific to environment)
   - ρ proximity (minimum difference threshold)

6. **Visualization**: Overlay detected lines (green) on original image

#### 3. Line Fit Quality Metric (Task 2)

Computed as the sum of distances from intersection points to their centroid:

```python
def compute_line_fit_quality(lines):
    # 1. Find all pairwise intersections
    intersections = [compute_intersection(L1, L2) for all pairs]
    
    # 2. Compute centroid
    centroid = mean(intersections)
    
    # 3. Sum distances
    quality = sum(||intersection - centroid|| for all intersections)
    
    return quality  # Lower values = better fit
```

**Interpretation**:
- **Lower values** indicate better lane detection (more concentrated intersections)
- **Higher values** indicate poor detection (scattered intersections)

### Detection Modes

Configure detection mode in `main.py`:

```python
DETECTION_MODE = "straight"  # For straight lane detection
# DETECTION_MODE = "curved"  # For curved track detection (polynomial fitting)
```

#### Straight Mode
Uses Hough transform to detect straight line boundaries.

#### Curved Mode
Performs polynomial fitting on edge points:
```python
poly_coeffs = np.polyfit(ys, xs, 2)  # 2nd-order polynomial
x = a*y^2 + b*y + c
```

## Configuration Parameters

Edit these parameters in `main.py` to customize detection:

### Canny Edge Detection
```python
# Grass type
lowThresholdRatio = 0.18
highThresholdRatio = 0.32

# Non-grass type
lowThresholdRatio = 0.17
highThresholdRatio = 0.33
```

### Bilateral Filter
```python
my_bilateral_filter(img, d=7, sigmaColor=80, sigmaSpace=30)
```

### Hough Transform
```python
# Grass
vote_threshold = 53
bin_size = 8
best_k = 2

# Non-grass
vote_threshold = 45
bin_size = 12
best_k = 1
```

### Angle Filtering
```python
remove_lower = 80   # Remove angles in [80, 107]°
remove_upper = 107
```

## Custom Implementations

The following core algorithms are implemented from scratch (no high-level OpenCV functions):

### Image Processing
- ✅ Bilateral filtering (`my_bilateral_filter`)
- ✅ CLAHE (`my_CLAHE`)
- ✅ Median blur (`median_blur`)
- ✅ Gaussian kernel (`gaussian_kernel`)
- ✅ 2D convolution (`convolve`)

### Edge Detection
- ✅ Sobel filters (`sobel_filters`)
- ✅ Non-maximum suppression (`non_max_suppression`)
- ✅ Double thresholding (`double_threshold`)
- ✅ Hysteresis (`hysteresis`)

### Line Detection
- ✅ Hough transform accumulator
- ✅ Angular binning
- ✅ Line filtering by angle and ρ

### Color Space Conversions
- ✅ BGR ↔ HSV (`my_bgr_to_hsv`, `my_hsv_to_bgr`)
- ✅ BGR ↔ LAB (`my_bgr_to_lab`, `my_lab_to_bgr`)
- ✅ Range masking (`my_inRange`)

### Utility Functions
- ✅ Channel splitting/merging (`my_split`, `my_merge`)
- ✅ Image type detection (`is_green_dominant`)
- ✅ Contrast enhancement (`enhance_contrast`)
- ✅ Grayscale conversion (`convert_to_grayscale`)

## Key Functions Reference

### Image Processing
| Function | Purpose |
|----------|---------|
| `process_image()` | Main pipeline for a single image |
| `preprocess_image()` | Grayscale conversion + CLAHE |
| `color_segmentation_lab()` | LAB-based track segmentation |
| `my_bilateral_filter()` | Edge-preserving noise reduction |
| `my_CLAHE()` | Contrast enhancement |

### Edge Detection
| Function | Purpose |
|----------|---------|
| `canny_edge_detection_grasstype()` | Canny for grass environments |
| `canny_edge_detection_nongrasstype()` | Canny for non-grass environments |
| `sobel_filters()` | Gradient magnitude and direction |
| `non_max_suppression()` | Thin edges to 1-pixel width |
| `double_threshold()` | Classify strong/weak/non-edges |
| `hysteresis()` | Connect weak to strong edges |

### Lane Detection
| Function | Purpose |
|----------|---------|
| `detect_lane_boundaries_grasstype()` | Hough transform for grass |
| `detect_lane_boundaries_nongrasstype()` | Hough transform for non-grass |
| `detect_curved_tracks1()` | Polynomial fitting for curves |
| `detect_curved_tracks()` | Dual curve detection |
| `remove_lines_by_angle()` | Filter lines by angle range |
| `remove_close_rho_lines()` | Remove redundant lines by ρ |

### Task 2 (Quality Metrics)
| Function | Purpose |
|----------|---------|
| `process_images_for_task2()` | Batch process for Task 2 |
| `compute_line_fit_quality()` | Calculate intersection-based measure |
| `compute_intersection()` | Find intersection of two lines |

### Color Space Conversions
| Function | Purpose |
|----------|---------|
| `my_bgr_to_hsv()` | BGR to HSV conversion |
| `my_hsv_to_bgr()` | HSV to BGR conversion |
| `my_bgr_to_lab()` | BGR to LAB conversion |
| `my_lab_to_bgr()` | LAB to BGR conversion |
| `my_inRange()` | Create mask within bounds |

## Performance Notes

⚠️ **Warning**: Some functions use nested Python loops for educational purposes and are computationally expensive:

- `median_blur()`: O(h × w × k²) - pixel-by-pixel median computation
- `sobel_filters()`: O(h × w) - but with explicit loops
- `my_bilateral_filter()`: O(h × w × d²) - nested loops per pixel

**Optimization Tips**:
1. Downsize images before processing
2. Use vectorized NumPy operations for production
3. Consider OpenCV implementations for real-time applications
4. Profile code with `cProfile` to identify bottlenecks

## Troubleshooting

### Problem: No lines detected

**Solution**: Adjust vote threshold lower
```python
vote_threshold = 40  # From 45
```

### Problem: Too many spurious lines

**Solution**: Increase vote threshold or adjust angle filtering
```python
vote_threshold = 60  # From 45
filtered_lines = remove_lines_by_angle(lines, 75, 110)  # Wider removal
```

### Problem: Poor edge detection quality

**Solution**: Adjust bilateral filter parameters
```python
my_bilateral_filter(img, d=9, sigmaColor=100, sigmaSpace=50)
```

### Problem: Incorrect image type classification

**Solution**: Check or manually set image type
```python
# Check mean values
print(f"Mean Green: {np.mean(image[:,:,1])}, Mean Red: {np.mean(image[:,:,2])}")

# Or explicitly set in process_image()
grass = True  # Override auto-detection
```

### Problem: Lines not connecting properly (curved tracks)

**Solution**: Adjust polynomial order or use more edge points
```python
poly_coeffs = np.polyfit(ys, xs, 3)  # 3rd-order instead of 2nd
```

## Output Examples

### Task 1 Output
- **Input**: Original image with lane/track
- **Process**: Edge detection → Line detection → Overlay
- **Output**: Image with detected lanes drawn in **green** (BGR: 0, 255, 0)

### Task 2 Output
CSV file with quality metrics:
```
Image File,Line Fit Measure
grass_track_01.jpg,156.23
grass_track_02.jpg,203.45
nongrass_road_01.jpg,89.12
```

## Visualization (Disabled by Default)

Uncomment `plt.show()` calls to visualize intermediate results:

```python
# In canny_edge_detection_nongrasstype():
plt.figure(figsize=(6,6))
plt.imshow(img_blur, cmap='gray')
plt.title("After Bilateral Filter")
plt.axis("off")
plt.show()  # Uncomment this line
```

## Dependencies

```
numpy>=1.19.0
opencv-python>=4.5.0
matplotlib>=3.3.0
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install numpy opencv-python matplotlib
```

## Assignment Requirements

✅ **Task 1**: Detect and visualize lane boundaries in provided images  
✅ **Task 2**: Compute line fit quality metrics and export to CSV  
✅ **Custom Implementations**: All core algorithms from scratch  
✅ **Dual Pipelines**: Optimized for grass and non-grass environments  

## Author

**Course**: COL780 - Computer Vision / JRL780  
**Semester**: 6  
**Year**: 2024

## License

Educational use only. For academic purposes in course COL780/JRL780.

---

**Last Updated**: December 2024  
**Status**: Complete