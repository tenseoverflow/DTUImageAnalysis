# AI Agent Guidelines for DTUImageAnalysis

## Project Overview
- **Purpose**: Educational repository for DTU's introductory image analysis course (bachelor/master level)
- **Scope**: 9 structured exercises covering image analysis techniques without deep learning
- **Author**: Rasmus R. Paulsen (DTU Compute)
- **License**: CC BY 4.0

See [README.md](README.md) for full exercise list and course information.

## Project Structure

```
exercises/
  ex1-IntroductionToImageAnalysis/     # Python fundamentals, image I/O, basic operations
  ex1b-PCA/                             # Principal Component Analysis
  ex2-CamerasAndLenses/                 # Imaging theory
  ex2b-ChangeDetectionInVideos/         # Video processing
  ex3-PixelwiseOperations/              # Intensity transformations, thresholding
  ex4-ImageFiltering/                   # Convolution-based filtering
  ex4b-ImageMorphology/                 # Dilation, erosion, morphological operations
  ex5-BLOBAnalysis/                     # Connected component analysis, object classification
  ex6-PixelClassificationAndObjectSegmentation/  # Segmentation (DICOM data)
  ex6b-AdvancedPixelClassification/     # LDA-based classification
  Ex7-GeometricTransformationsAndRegistration/   # Transforms, registration
  ex8-CatsCatsCats/                     # EigenFaces/eigenimages (PCA application)
  ex9-AdvancedRegistration/             # Advanced registration techniques
```

Each exercise folder contains:
- `readme.md` - Learning objectives and exercise description
- `data/` - Data files (images, DICOM files, `.dcm`, `.mat`, `.jpg.cat` formats)
- `figs/` or `figures/` - Reference figures
- Python scripts for interactive exercises (e.g., `Ex3-VideoPixelWiseOperations.py`)

## Key Dependencies

| Library | Usage | Notes |
|---------|-------|-------|
| scikit-image | Core image processing (transforms, filtering, morphology, segmentation) | Primary tool for most exercises |
| pydicom | DICOM file handling | Used in ex6 (medical imaging data) |
| matplotlib | Visualization and interactive plots | With `ipympl` for Jupyter integration |
| NumPy | Array operations | Implicit dependency for image manipulation |

See `pyproject.toml` for complete dependency list. Requires Python ≥ 3.14.

## Development Conventions

### Exercise Format
Each exercise is self-contained with:
1. **Theory**: Covered in exercise readme
2. **Implementation**: In readme or standalone scripts
3. **Data**: Included in `data/` subfolder
4. **Testing**: Against provided datasets

### Code Style
- Use `scikit-image` functions over raw NumPy when applicable
- Follow numpy's (row, col) coordinate convention consistently
- Use `img_as_float()` and `img_as_ubyte()` for type conversions
- Prefer vectorized operations over loops

### Data Handling
- DICOM files (`.dcm`): Read with `pydicom.dcmread()`
- Images: Use `skimage.io.imread()` / `imwrite()`
- MAT files: Use `scipy.io.loadmat()`
- Custom formats (`.cat`): Check exercise readme for loading instructions

### Common Patterns
- Video processing: Iterate frame-by-frame, apply pixelwise operations
- Segmentation: Threshold → binary mask → connected components analysis
- Registration: Feature detection → transform estimation → image warping
- Classification: Feature extraction → training → prediction

## When Adding/Modifying Content

1. **New Exercise**: Create exercise folder with `readme.md` (learning objectives first), `data/` subfolder for datasets
2. **Updating Readme**: Keep learning objectives separate from implementation details
3. **Adding Code**: Include docstrings explaining scikit-image function usage and coordinate systems
4. **Data Files**: Organize by format, add `readme.md` in `data/` if format is non-obvious

## Useful Commands

```bash
# Install dependencies
pip install -e .

# Run a specific exercise script (example)
python exercises/ex3-PixelwiseOperations/data/Ex3-VideoPixelWiseOperations.py

# Open Jupyter for interactive work
jupyter notebook exercises/ex1-IntroductionToImageAnalysis/
```

## Notes for AI Agents

- **Avoid deep learning frameworks**: This course explicitly excludes deep learning (TensorFlow, PyTorch)
- **Educational focus**: Prioritize clarity and pedagogical value over optimization
- **DICOM handling**: Only exercises 6 and 6b use DICOM; use `pydicom` (already in dependencies)
- **Coordinate systems**: `scikit-image` uses (row, col) / (y, x); be explicit when converting to/from other formats
- **Visualization**: Use matplotlib with `%matplotlib inline` or `%matplotlib notebook` in Jupyter

## Pedagogical Approach for Exercise Support

**When helping with exercises, guide the student to complete the work independently:**

- **Provide hints, not solutions**: Ask guiding questions, suggest relevant functions or concepts to explore, but avoid writing complete code or answers
- **Direct to documentation**: Point students to scikit-image docs, NumPy references, or exercise readmes rather than solving directly
- **Break down problems**: Help decompose complex tasks into smaller steps the student can tackle
- **Validate understanding**: Ask clarifying questions to ensure the student understands what they're trying to accomplish before helping further
- **Encourage experimentation**: Suggest testing different approaches rather than prescribing the "right" answer

**Example approach:**
- ❌ Don't: Write a complete function that solves the problem
- ✅ Do: "Which scikit-image function handles histogram stretching? Try looking at the brightness range transformation functions."
- ❌ Don't: Provide full threshold values
- ✅ Do: "Consider Otsu's method—it automatically finds the optimal threshold. What parameter would you need to adjust?"
