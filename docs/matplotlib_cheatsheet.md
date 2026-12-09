# matplotlib (plt) cheat sheet – 02502/02503 Image Analysis

matplotlib 3.11.1. Only what the exercises and solutions actually use.

```python
import matplotlib.pyplot as plt
%matplotlib inline     # normal plots in the notebook
%matplotlib widget     # interactive: zoom + read pixel values with the mouse
```

## 1. Two ways to write the same thing

**Simple (`plt.`)** – one plot:

```python
plt.imshow(img, cmap="gray")
plt.title("Image")
plt.show()
```

**Subplots (`fig, ax`)** – several plots next to each other:

```python
fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(12, 5))   # figsize = (width, height)
ax[0].imshow(img, cmap="gray")
ax[0].set_title("Original")
ax[1].imshow(result, cmap="gray")
ax[1].set_title("Result")
plt.show()
```

Same functions, but on `ax` labels get a `set_` prefix:

| `plt.` | `ax.` |
|---|---|
| `plt.title("t")` | `ax.set_title("t")` |
| `plt.xlabel("x")`, `plt.ylabel("y")` | `ax.set_xlabel("x")`, `ax.set_ylabel("y")` |
| `plt.xlim(a, b)`, `plt.ylim(a, b)` | `ax.set_xlim(a, b)`, `ax.set_ylim(a, b)` |
| `plt.axis("off")` | `ax.axis("off")` or `ax.set_axis_off()` |
| `plt.imshow / plot / hist / scatter` | `ax.imshow / plot / hist / scatter` |

- One subplot → `ax.set_title(...)`. Several → `ax[0].set_title(...)`.
- Unpacking also used: `fig, (ax0, ax1, ax2) = plt.subplots(ncols=3, figsize=(8, 2))`.
- `fig.suptitle("...")` = title over all subplots; `plt.tight_layout()` = stop overlap.
- Always end with `plt.show()`.

## 2. Images: `imshow`

```python
plt.imshow(rgb_img)                                # colour image
plt.imshow(gray, cmap="gray")                      # gray image: always cmap="gray"
plt.imshow(gray, cmap="gray", vmin=0, vmax=255)    # fixed range (see note)
plt.imshow(hue_img, cmap="hsv")                    # hue channel (ex3)
plt.colorbar()                                     # value scale next to the image
```

- **Without `vmin`/`vmax` the image is auto-stretched** (min = black, max = white). Use `vmin=0, vmax=255` to see the real brightness.
- 2-D image without `cmap="gray"` → shown in yellow/purple.
- Vector (e.g. a cat from `data_matrix`) → reshape to `(H, W, 3)` before `imshow`.

## 3. Points and lines: `plot`

```python
plt.plot(y)                              # line, x = 0, 1, 2, ...
plt.plot(x, y)                           # line
plt.plot(x, y, "o")                      # points
plt.plot(x, y, "ro", markersize=10)      # big red points
plt.plot(x, y, "b-", label="blue line")
plt.legend()                             # shows the labels
```

Format string = colour + marker/line: `r` red, `g` green, `b` blue, `k` black · `o` circle, `.` dot, `x` · `-` line, `--` dashed.

Typical uses:

```python
# PCA space, highlight one sample (ex8)
plt.plot(pc_1, pc_2, "o")
plt.plot(pc_1[i], pc_2[i], "ro", markersize=10)
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.show()

# Landmarks on an image (ex7, ex8) – plot takes (x, y) = (column, row)
plt.imshow(img)
plt.plot(lm[:, 0], lm[:, 1], ".r", markersize=12)
plt.show()

# Explained variance (ex1b, ex8)
plt.plot(pca.explained_variance_ratio_)
plt.plot(pca.explained_variance_ratio_.cumsum())
```

## 4. Scatter: `scatter`

```python
plt.scatter(x, y)                                   # like plot(x, y, "o")
plt.scatter(x, y, c=labels)                         # colour each point by class
ax.scatter(x[target == 0], y[target == 0], label="class 0")
ax.scatter(x[target == 1], y[target == 1], label="class 1")
ax.legend()
```

## 5. Histograms: `hist`

```python
plt.hist(img.ravel(), bins=256)          # .ravel() makes the image 1-D
plt.title("Image histogram")
plt.show()

# Compare classes (ex6): density=True makes them comparable, alpha = transparency
plt.hist(spleen_values, bins=60, density=True, alpha=0.5, label="Spleen")
plt.hist(liver_values,  bins=60, density=True, alpha=0.5, label="Liver")
plt.legend()
plt.show()
```

Add a fitted Gaussian on top (ex6):

```python
from scipy.stats import norm
x = np.arange(-200, 1000, 1.0)
plt.plot(x, norm.pdf(x, mu, std), "r", label="Spleen")
```

## 6. Small extras that appear

```python
plt.axvline(x=t, color="r")          # vertical line, e.g. a threshold on a histogram
ax.contour(mask, [254, 256])         # outline of a binary (0/255) mask on top of an image (ex3)
ax.invert_yaxis()                    # y downwards like an image (landmark plots, ex7)
plt.figure()                         # start a new figure
plt.close()                          # close the figure
```

## 7. Common mistakes

| Problem | Fix |
|---|---|
| Gray image is yellow/purple | add `cmap="gray"` |
| Image looks more contrasty than it is | add `vmin`, `vmax` |
| Colours wrong in OpenCV frame | BGR → `img[:, :, ::-1]` |
| `ndarray has no attribute set_title` | several subplots → `ax[0].set_title` |
| `not subscriptable` on `ax[0]` | only one subplot → `ax.set_title` |
| Points in the wrong place on the image | `plot(x=column, y=row)` |
| Histogram very slow / wrong | use `img.ravel()` |
