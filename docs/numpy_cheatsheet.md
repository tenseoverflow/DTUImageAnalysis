# NumPy cheat sheet – 02502/02503 Image Analysis

Images are NumPy arrays. Gray: `(H, W)`, RGB: `(H, W, 3)`. Indexing is always **(row, col) = (y, x)**.

## 0. First thing after loading any image

```python
print(img.shape, img.dtype, img.min(), img.max())
```

- Shape ends in `4` → RGBA (alpha channel!) → `img = img[:, :, :3]` or use `io.imread`.
- `uint8` → values 0..255. `float` → usually 0..1.
- "gray" files can still have 3 channels → `color.rgb2gray(img)`.

## 1. Array basics

```python
a.shape    # (rows, cols[, channels])
a.dtype    # uint8, float64, bool, ...
a.ndim     # number of dimensions
a.size     # total number of elements  (use for percentages: count / a.size * 100)
```

## 2. Creating arrays

```python
np.array([1, 2, 3])
np.zeros((3, 4));  np.ones((3, 4));  np.full((3, 4), 7)
np.zeros_like(img)                 # same shape/dtype as img
np.arange(0, 10, 2)                # 0 2 4 6 8
np.linspace(0, 1, 5)               # 5 evenly spaced values incl. both ends
np.random.uniform(-1, 1, size=10)
np.random.randn(10)                # standard normal
```

## 3. Indexing & slicing

```python
img[10, 20]            # pixel at row 10, col 20
img[10:50, 20:80]      # crop (end exclusive)
img[:, :, 0]           # red channel (RGB)     -> OpenCV frames are BGR: [:, :, 0] = blue!
img[:, :, ::-1]        # RGB <-> BGR
img[::-1]              # flip upside down; img[:, ::-1] mirror left-right
data[3]                # row 3  (e.g. sample/cat 3)
data[:, 0]             # column 0 (e.g. PC1 of all samples, feature 0)
```

Slices are **views**: modifying them modifies the original → use `.copy()`.

## 4. Boolean masks (thresholding, grouping, counting)

```python
mask = img > T                       # bool image, same shape
mask.sum()                           # number of True pixels (True = 1)
np.count_nonzero(mask)               # same
mask.sum() / mask.size * 100         # percentage of pixels
img[mask]                            # 1-D array of the selected pixel values
img[mask].mean()                     # mean of selected pixels
img[img > 200] = 255                 # assign where True

(r < 100) & (g < 100) & (b > 100)    # AND   (brackets are required!)
(h < 0.05) | (h > 0.95)              # OR    (red hue wraps around)
~mask                                # NOT

values[labels == 0].mean()           # group statistics (e.g. per class / per cluster)
(pred == target).mean()              # accuracy
binary = img_as_ubyte(mask)          # bool -> uint8 0/255 for saving/showing
```

## 5. Element-wise maths (no loops!)

```python
a + b,  a - b,  a * b,  a / b,  a ** 2
np.abs(a - b)           # absolute difference image
np.sqrt(a), np.power(a, gamma), np.exp(a), np.log(a)
np.clip(a, 0, 1)        # limit values to a range
```

`a * b` is element-wise. Matrix multiplication: `a @ b` or `a.dot(b)`.

## 6. Reductions & `axis`

`axis` = the dimension that is **collapsed** (it disappears from the shape).

```python
a.sum(), a.mean(), a.std(), a.var(), a.min(), a.max(), np.median(a)
a.mean(axis=0)      # (n_samples, n_features) -> (n_features,)  one value per column
a.sum(axis=1)       # (n_samples, n_features) -> (n_samples,)   one value per row
a.std(axis=0)       # per-feature std (for standardising)
```

| Course use | Code |
|---|---|
| Mean image / average cat | `np.mean(data_matrix, axis=0)` |
| SSD of every sample to one vector | `np.sum((data_matrix - v) ** 2, axis=1)` |
| Euclidean distance per row | `np.linalg.norm(data_matrix - v, axis=1)` (= √SSD) |
| Standardise features | `(X - X.mean(axis=0)) / X.std(axis=0)` |

## 7. Finding positions (arg-functions)

```python
np.argmin(d), np.argmax(d)          # INDEX of smallest/largest
np.argsort(d)[:5]                    # 5 smallest, sorted
np.argsort(d)[::-1][:5]              # 5 largest, sorted
np.argpartition(d, 5)[:5]            # 5 smallest, unordered (faster)
np.where(mask)                       # (rows, cols) of True pixels
np.unravel_index(np.argmax(img), img.shape)   # (row, col) of brightest pixel
np.unique(labels, return_counts=True)         # distinct values + counts
```

`argmax` on a 2-D array returns a **flat** index → use `unravel_index` for (row, col).

## 8. Broadcasting

Shapes combine when the trailing dimensions match:

```python
data_matrix - mean_vec      # (100, N) - (N,)   -> subtract from every row
img_rgb * [1, 0, 0]         # (H, W, 3) * (3,)  -> keep only red
X / X.std(axis=0)           # (n, f) / (f,)     -> divide each column
```

## 9. Reshaping & combining

```python
img.flatten()               # -> 1-D copy (image -> feature vector)
img.ravel()                 # -> 1-D view when possible
v.reshape(H, W, 3)          # vector -> image
v.reshape(1, -1)            # one sample for sklearn (needs 2-D: (n_samples, n_features))
a.T                         # transpose
np.stack([a, b])            # new axis
np.concatenate([a, b], axis=0)
np.vstack / np.hstack
np.delete(a, idx, axis=0)   # remove rows (e.g. outlier samples)
np.expand_dims(a, 0)
```

## 10. dtype pitfalls (common exam traps)

- **uint8 overflow:** `np.uint8(10) - np.uint8(20)` → `246`. Convert to float before subtracting/multiplying images.
- `img_as_float(uint8)` → divides by 255 → [0, 1]. `img_as_ubyte(float)` → × 255 → [0, 255] (float must be in [0, 1] or [-1, 1]).
- `.astype(float)` keeps the values (0..255). `.astype(np.uint8)` **truncates/wraps** without scaling.
- Match the threshold to the range: `rgb2gray`/`rgb2hsv` output is in [0, 1] → threshold 230 must be `230/255`.
- Use `np.sum`, `a.min()` etc., not Python's `sum`/`min` (slow on arrays).
- `int(x)` truncates; `round(x)` rounds; `np.floor` / `np.ceil` for fps-type "how many whole frames".

## 11. Linear algebra (PCA, LDA, transforms)

```python
np.cov(X, rowvar=False)          # covariance; variables in COLUMNS
np.cov(X.T)                      # same thing
vals, vecs = np.linalg.eig(C)    # eigenvectors are COLUMNS: vecs[:, i]
vals / vals.sum()                # explained variance ratio (sort descending first!)
order = np.argsort(vals)[::-1]; vals, vecs = vals[order], vecs[:, order]
proj = vecs.T @ (X - X.mean(axis=0)).T   # projection -> (n_components, n_samples)
np.linalg.norm(v)                # length of a vector
np.linalg.inv(A), np.linalg.det(A)
np.corrcoef(a, b)                # correlation matrix
```

sklearn: `pca.components_` → eigenvectors as **rows**; `pca.transform(X)` → `(n_samples, n_components)`.
Eigenvector **signs can flip** between `np.linalg.eig` and sklearn – compare magnitudes.

## 12. Histograms

```python
counts, edges = np.histogram(img.ravel(), bins=256, range=(0, 256))
edges[np.argmax(counts)]        # argmax gives the BIN index -> look up the edge
plt.hist(img.ravel(), bins=256)
```

## 13. Course recipes

```python
# Linear histogram stretch to [min_d, max_d]
out = (f - f.min()) * (max_d - min_d) / (f.max() - f.min()) + min_d

# Gamma mapping
out = np.power(img_as_float(img), gamma)

# Change detection
diff = np.abs(new - background)
changed = (diff > T).sum();  F = changed / diff.size * 100
background = alpha * background + (1 - alpha) * new

# Data matrix: one flattened image per row
data_matrix = np.zeros((n, H * W * 3))
for i, f in enumerate(files):
    data_matrix[i, :] = io.imread(f).flatten()

# Synthesise from PCA
synth = mean + w * pca.components_[0, :]
mode_plus = mean + 3 * np.sqrt(pca.explained_variance_[m]) * pca.components_[m, :]

# Closest sample in PCA space
coords = pca.transform(v.reshape(1, -1)).flatten()
d = np.linalg.norm(components - coords, axis=1);  best = np.argmin(d)
```
