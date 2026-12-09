# scikit-image cheat sheet – 02502/02503 Image Analysis

Version in this repo: **scikit-image 0.26.0** (NumPy 2.5, Python 3.14). Deprecations below were checked against this version.

Images are NumPy arrays, indexed **(row, col) = (y, x)**. Gray `(H, W)`, RGB `(H, W, 3)`.
See also [numpy_cheatsheet.md](numpy_cheatsheet.md).

## 0. Deprecated in 0.26 – use the new form

| Old (warns) | Use instead |
|---|---|
| `io.imshow(img); io.show()` | `plt.imshow(img, cmap="gray"); plt.show()` |
| `tform = SimilarityTransform(); tform.estimate(src, dst)` | `tform = SimilarityTransform.from_estimate(src, dst)` |
| `morphology.square(n)` | `morphology.footprint_rectangle((n, n))` |
| `morphology.binary_erosion/dilation/opening/closing` | `morphology.erosion/dilation/opening/closing` (works on bool images) |
| `remove_small_objects(img, min_size=n)` | `remove_small_objects(img, max_size=n)` – removes objects **≤ n** px |

Old forms still run (with a warning), so course solutions still work.

## 1. Reading, writing, showing

```python
from skimage import io, color
import matplotlib.pyplot as plt

img = io.imread("data/img.png")          # uint8, RGB or gray (PNG can be RGBA!)
io.imsave("out.png", img)
print(img.shape, img.dtype, img.min(), img.max())

plt.imshow(img, cmap="gray", vmin=0, vmax=255)   # fix range; otherwise matplotlib auto-stretches
plt.show()
```

`plt.imread` on PNG → **float 0..1 and often RGBA**. Prefer `io.imread`.

## 2. Type conversions (`skimage.util`)

```python
from skimage.util import img_as_float, img_as_ubyte
img_as_float(u8)     # uint8 0..255 -> float 0..1 (divides by 255)
img_as_ubyte(f)      # float 0..1 (or -1..1) -> uint8 0..255; bool -> 0/255
```

Values outside [0, 1] make `img_as_ubyte` fail → rescale first.

## 3. Colour (`skimage.color`)

```python
color.rgb2gray(rgb)      # -> float 0..1 (weighted: 0.2125 R + 0.7154 G + 0.0721 B)
hsv = color.rgb2hsv(rgb) # H, S, V all in [0, 1]; red hue near 0 AND near 1
h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
color.label2rgb(labels, image=img, bg_label=0)   # colour BLOBs for display
```

Thresholds on `rgb2gray` / `rgb2hsv` output must be in [0, 1] (e.g. `230/255`).

## 4. Histograms & profiles

```python
plt.hist(img.ravel(), bins=256)
from skimage import exposure
counts, centers = exposure.histogram(img)
from skimage.measure import profile_line
p = profile_line(img, (r0, c0), (r1, c1))     # (row, col) points
```

## 5. Thresholding (`skimage.filters`)

```python
from skimage.filters import threshold_otsu
t = threshold_otsu(img)       # same scale as img (uint8 -> 0..255, float -> 0..1)
binary = img > t              # convention: foreground is ABOVE the threshold
```

## 6. Filtering (`skimage.filters`, `scipy.ndimage`)

```python
from scipy.ndimage import correlate
out = correlate(img, weights, mode="reflect")          # mode: "constant" (cval=), "reflect", "nearest"

from skimage.filters import median, gaussian, prewitt, prewitt_h, prewitt_v, sobel
median(img, footprint=np.ones((5, 5)))                 # salt & pepper noise
gaussian(img, sigma=2)                                  # returns FLOAT (0..1 for uint8 input)
prewitt_h(img), prewitt_v(img), prewitt(img)            # edges; prewitt = magnitude
```

- Average filter: `weights = np.ones((n, n)) / n**2`.
- Edge filters return float; threshold the result for an edge image.
- `correlate` on uint8 keeps uint8 → convert to float first to avoid clipping.

## 7. Morphology (`skimage.morphology`)

```python
from skimage.morphology import erosion, dilation, opening, closing, disk, footprint_rectangle
fp = disk(3)                                  # round; footprint_rectangle((5, 5)) square
erosion(bin_img, fp)    # shrink foreground / remove small specks
dilation(bin_img, fp)   # grow foreground / fill small gaps
opening(bin_img, fp)    # erosion -> dilation: removes small objects
closing(bin_img, fp)    # dilation -> erosion: fills small holes
outline = dilation(bin_img, fp) ^ bin_img     # outline via XOR (or bin_img & ~erosion(...))
```

## 8. BLOB analysis (`skimage.measure`, `skimage.segmentation`)

```python
from skimage import measure, segmentation, morphology
bin_img = segmentation.clear_border(bin_img)          # remove BLOBs touching the border
labels = measure.label(bin_img, connectivity=2)       # 2 = 8-connectivity, 1 = 4-connectivity
n_blobs = labels.max()
props = measure.regionprops(labels)
areas = np.array([p.area for p in props])
perims = np.array([p.perimeter for p in props])
circularity = 4 * np.pi * areas / perims**2           # 1 = perfect circle

# keep only BLOBs with area in a range
keep = np.zeros_like(bin_img, dtype=bool)
for p in props:
    if min_a < p.area < max_a:
        keep[labels == p.label] = True

morphology.remove_small_objects(bin_img, max_size=n)  # removes objects <= n px
```

`regionprops` fields: `area`, `perimeter`, `centroid` (row, col), `bbox`, `area_bbox`, `eccentricity`, `label`, `coords`, `intensity_mean` (with `intensity_image=`).
Table form: `measure.regionprops_table(labels, properties=("label", "area", "perimeter"))`.

## 9. Geometric transforms (`skimage.transform`)

```python
from skimage.transform import (rotate, rescale, resize, warp, swirl, matrix_transform,
                               EuclideanTransform, SimilarityTransform, AffineTransform)

rotate(img, angle, center=(x, y), mode="constant", cval=0, resize=False)   # degrees, CCW; center is (col, row)!
rescale(img, 0.25, channel_axis=2)        # scale factor (RGB: give channel_axis)
resize(img, (rows, cols))                 # target shape is (ROWS, COLS)

t = EuclideanTransform(rotation=np.deg2rad(10), translation=(10, 20))   # translation = (x, y)
t = SimilarityTransform(scale=0.6, rotation=..., translation=...)
warp(img, t.inverse)                      # warp needs the INVERSE map
t.params                                  # 3x3 homogeneous matrix

# Landmark registration (src -> dst), points as (x, y) = (col, row)
t = SimilarityTransform.from_estimate(src_pts, dst_pts)
registered = warp(src_img, t.inverse)
moved = matrix_transform(src_pts, t.params)
F = np.sum((dst_pts - moved) ** 2)        # sum of squared landmark distances (objective)

swirl(img, rotation=0, strength=10, radius=300)
```

All transform outputs are **float 0..1** (use `preserve_range=True` to keep values).
Landmark/transform coordinates are **(x, y)**, image indexing is **(row, col)** – don't mix them up.

## 10. Hough lines

```python
from skimage.transform import hough_line, hough_line_peaks
h, theta, d = hough_line(edge_img)
_, angles, dists = hough_line_peaks(h, theta, d)
```

## 11. Common pipelines

```python
# Gray + Otsu segmentation
gray = color.rgb2gray(io.imread(path))
bin_img = gray > threshold_otsu(gray)

# BLOB pipeline: threshold -> morphology -> clear border -> label -> regionprops -> filter
bin_img = closing(opening(bin_img, disk(2)), disk(2))
labels = measure.label(segmentation.clear_border(bin_img))
props = measure.regionprops(labels)

# Pixel classification (ex6): values in ROI -> mean/std per class -> min-distance or Gaussian
spleen = img[spleen_roi > 0]; mu, sd = spleen.mean(), spleen.std()
spleen_mask = (img > t1) & (img < t2)
```
