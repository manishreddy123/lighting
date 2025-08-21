# Pre-Diffusion Scene Analysis System

A comprehensive computer vision system for analyzing images before diffusion-based shadow generation. This system provides crucial metadata about light direction, scene classification, floor detection, and environmental factors to enable realistic shadow generation.

## 🎯 Overview

This system implements the five key components needed for realistic shadow generation:

1. **Light Direction Estimation** - Finds the main light source and calculates direction vectors
2. **Indoor vs. Outdoor Classification** - Determines scene type for appropriate shadow characteristics
3. **Floor/Ground Masking** - Identifies where shadows should fall
4. **Exposure and Brightness Maps** - Creates environmental brightness maps
5. **Ambient Occlusion Hints** - Generates contact shadows and occlusion maps

## 🚀 Features

### Core Analysis Components

- **Light Direction Estimation**: Uses Gaussian blur and peak detection to find the brightest region, then calculates normalized direction vectors from subject to light source
- **Scene Classification**: Analyzes brightness, color distribution, and sky-blue detection to classify indoor vs outdoor scenes
- **Floor Detection**: Uses YOLO person detection to project bounding boxes downward, creating floor masks
- **Exposure Mapping**: Creates downsampled, blurred luminance maps for environmental brightness
- **Ambient Occlusion**: Generates contact shadows and occlusion maps for realistic grounding

### Shadow Generation

- **Realistic Shadow Shapes**: Based on light direction and subject geometry
- **Scene-Adaptive Parameters**: Different shadow characteristics for indoor vs outdoor
- **Multi-Light Support**: Handles multiple light sources for complex indoor lighting
- **Contact Shadows**: Creates realistic shadows directly under subjects
- **Perspective Transform**: Applies realistic perspective effects to shadows

## 📦 Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd pre-diffusion-scene-analysis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download YOLO model (automatically done on first run):
```python
from ultralytics import YOLO
YOLO("yolov8n.pt")  # Downloads automatically
```

## 🛠️ Usage

### Basic Scene Analysis

```python
from scene_analyzer import SceneAnalyzer

# Initialize analyzer
analyzer = SceneAnalyzer()

# Analyze an image
analysis = analyzer.analyze_scene("path/to/image.jpg")

# Access results
print(f"Scene Type: {'Outdoor' if analysis.is_outdoor else 'Indoor'}")
print(f"Light Direction: {analysis.light_direction}")
print(f"Floor Mask Shape: {analysis.floor_mask.shape}")
```

### Shadow Generation

```python
from shadow_generator import ShadowGenerator, create_subject_mask_from_bbox
import cv2

# Load image and create subject mask
image = cv2.imread("path/to/image.jpg")
subject_mask = create_subject_mask_from_bbox(image, (100, 100, 300, 400))

# Generate shadow
shadow_gen = ShadowGenerator()
shadow = shadow_gen.generate_shadow(subject_mask, analysis)

# Composite with original image
result = shadow_gen.composite_shadow(image, shadow)
cv2.imwrite("result.jpg", result)
```

### Complete Demo

```bash
# Run with sample image
python demo.py

# Run with your own image
python demo.py path/to/your/image.jpg
```

## 📊 Output Files

The system generates several output files:

- `floor_mask.png` - Binary mask of floor/ground areas
- `exposure_map.png` - Environmental brightness map
- `ao_mask.png` - Ambient occlusion mask
- `metadata.json` - Analysis results and parameters
- `analysis_visualization.png` - Comprehensive visualization

## 🏗️ Architecture

### SceneAnalyzer Class

The main analysis class that performs all scene analysis:

```python
class SceneAnalyzer:
    def analyze_scene(self, image_path: str) -> SceneAnalysis
    def _detect_subjects(self, image: np.ndarray) -> List[Dict]
    def _estimate_light_direction(self, gray: np.ndarray, subject_center) -> Tuple
    def _classify_indoor_outdoor(self, image_rgb: np.ndarray, gray: np.ndarray) -> bool
    def _create_floor_mask(self, image: np.ndarray, subjects: List[Dict]) -> np.ndarray
    def _create_exposure_map(self, gray: np.ndarray) -> np.ndarray
    def _create_ambient_occlusion_mask(self, floor_mask: np.ndarray, subjects: List[Dict]) -> np.ndarray
```

### ShadowGenerator Class

Generates realistic shadows based on analysis results:

```python
class ShadowGenerator:
    def generate_shadow(self, subject_mask: np.ndarray, analysis: SceneAnalysis) -> np.ndarray
    def create_contact_shadow(self, subject_mask: np.ndarray, analysis: SceneAnalysis) -> np.ndarray
    def generate_multi_light_shadows(self, subject_mask: np.ndarray, analysis: SceneAnalysis) -> np.ndarray
    def composite_shadow(self, original_image: np.ndarray, shadow_mask: np.ndarray) -> np.ndarray
```

## 🔬 Technical Details

### Light Direction Estimation

1. **Grayscale Conversion**: Convert image to grayscale for intensity analysis
2. **Gaussian Blur**: Apply blur to find overall light distribution
3. **Peak Detection**: Use `cv2.minMaxLoc()` to find brightest region
4. **Vector Calculation**: Compute normalized direction from subject to light source

### Indoor/Outdoor Classification

Uses a weighted scoring system:
- **Brightness Score** (40%): Overall image luminance
- **High-Intensity Ratio** (30%): Percentage of bright pixels
- **Sky-Blue Detection** (30%): Presence of sky-blue regions

### Floor Masking

1. **Person Detection**: Use YOLO to detect people
2. **Bounding Box Projection**: Extend boxes downward 2x subject height
3. **Morphological Operations**: Clean up mask with opening/closing
4. **Fallback**: Use bottom 40% of image if no subjects detected

### Exposure Mapping

1. **Downsampling**: Scale image to 25% for efficiency
2. **Gaussian Blur**: Apply large kernel (21x21) with sigma=10
3. **Upsampling**: Scale back to original size
4. **Normalization**: Convert to [0,1] range

### Ambient Occlusion

1. **Contact Region Creation**: Create regions around subject feet
2. **Distance Calculation**: Compute distance from feet center
3. **Gradient Generation**: Create smooth falloff from contact points
4. **Blur Application**: Apply Gaussian blur for smoothness

## 🎨 Shadow Generation Process

### Parameter Calculation

- **Opacity**: Outdoor (0.7) vs Indoor (0.5) base, adjusted by exposure
- **Blur Radius**: Outdoor (3px) vs Indoor (8px), adjusted by brightness
- **Shadow Length**: 1.5x subject height by default

### Shadow Shape Creation

1. **Contour Detection**: Find subject contours
2. **Projection**: Offset contours by light direction
3. **Polygon Creation**: Fill area between original and projected contours
4. **Perspective Transform**: Apply realistic perspective effects
5. **Gradient Fade**: Apply distance-based fade

### Multi-Light Support

For indoor scenes with multiple light sources:
- **Primary Light**: Original detected direction
- **Secondary Light**: Opposite direction (70% intensity)
- **Overhead Light**: Vertical downward direction
- **Combination**: Maximum of all shadow masks

## 📈 Benefits for Diffusion Models

### Explicit Shadow Reasoning

Instead of relying on learned priors, this system provides explicit metadata:

- **Light Direction Vector**: Ensures shadows align with real light sources
- **Scene Classification**: Drives appropriate shadow characteristics
- **Floor Constraints**: Prevents shadows on walls or floating objects
- **Exposure Adaptation**: Adjusts shadow intensity to scene brightness
- **Contact Shadows**: Adds realistic grounding and occlusion

### Integration with ControlNet

The generated masks can be directly used with ControlNet:

```python
# Floor mask for shadow placement
floor_mask = analysis.floor_mask

# Exposure map for intensity modulation
exposure_map = analysis.exposure_map

# AO mask for contact shadows
ao_mask = analysis.ao_mask

# Combine for comprehensive shadow control
control_mask = np.stack([floor_mask, exposure_map, ao_mask], axis=2)
```

## 🔧 Configuration

### Adjustable Parameters

```python
# Scene Analyzer
analyzer.blur_kernel_size = 15  # Light detection blur
analyzer.gaussian_sigma = 5.0   # Gaussian blur sigma

# Shadow Generator
generator.shadow_opacity_range = (0.3, 0.8)  # Min/max opacity
generator.blur_range = (3, 15)               # Min/max blur radius
```

### Scene-Specific Tuning

```python
# Outdoor shadows
if analysis.is_outdoor:
    shadow_opacity = 0.7
    blur_radius = 3
    shadow_length = 2.0

# Indoor shadows
else:
    shadow_opacity = 0.5
    blur_radius = 8
    shadow_length = 1.5
```

## 🧪 Testing

Run the demo with different image types:

```bash
# Test with sample image
python demo.py

# Test with outdoor image
python demo.py outdoor_photo.jpg

# Test with indoor image
python demo.py indoor_photo.jpg
```

## 📝 Example Output

```
=== Analysis Results ===
Scene Type: Indoor
Light Direction: (0.342, -0.940)
Subject Center: (200, 300)
Light Source Position: (268, 138)
Floor Mask Shape: (600, 400)
Exposure Map Shape: (600, 400)
AO Mask Shape: (600, 400)

=== Detailed Insights ===
Floor Coverage: 35.2% of image
Mean Exposure: 0.523 ± 0.156
Mean Ambient Occlusion: 0.234

=== Shadow Generation Recommendations ===
- Use soft, lighter shadows (low contrast)
- Apply gentle blur for shadow edges
- Consider multiple light sources
- Shadow direction: vertical (upward)
- Shadow intensity: Medium
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- YOLO object detection by Ultralytics
- OpenCV for computer vision operations
- NumPy for numerical computations
- Matplotlib for visualization

## 📚 References

- Zhao et al. - ControlNet-based shadow generation
- ComfyUI Image SSAO node for ambient occlusion
- Computer vision techniques for light estimation
- Shadow generation in computer graphics
