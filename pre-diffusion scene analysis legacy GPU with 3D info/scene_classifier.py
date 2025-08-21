#!/usr/bin/env python3
"""
Robust Outdoor Lighting Detector
Multi-signal scene classification for reliable outdoor vs indoor detection
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass
import math


@dataclass
class SceneClassificationResult:
    """Result of scene classification analysis"""
    is_outdoor: bool
    outdoor_conf: float  # 0..1 confidence
    features: Dict[str, Any]  # debug signals
    sky_mask: Optional[np.ndarray] = None  # HxW bool mask
    scene_type: str = "unknown"  # "outdoor", "indoor", "indoor-window", "outdoor-night"


class SceneClassifier:
    """
    Robust outdoor lighting detector using multi-signal features
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize scene classifier with configuration
        
        Args:
            config: Configuration dictionary with weights and thresholds
        """
        # Default configuration
        self.config = {
            # Feature weights for rule-based fusion
            'weights': {
                'sky_area_ratio': 0.35,
                'sky_conf': 0.20,
                'p95_luma': 0.20,
                'highlight_mass': 0.20,
                'window_penalty': -0.25,
                'edge_dir_entropy': -0.15,
                'horizon_score': 0.15,
                'low_freq_ratio': 0.10,
                'sky_touch_top': 0.15,
                'color_temp': 0.10,
                'blue_red_ratio': 0.10
            },
            # Thresholds
            'thresholds': {
                'outdoor_thresh': 0.5,
                'sky_hue_min': 90,
                'sky_hue_max': 130,
                'sky_sat_min': 40,
                'sky_val_min': 120,
                'window_bright_thresh': 220,
                'window_min_area_ratio': 0.01,
                'horizon_line_thresh': 0.6
            },
            # Parameter presets for different scene types
            'presets': {
                'outdoor_high_conf': {
                    'shadow_blur': 8,
                    'shadow_opacity': 0.65,
                    'ao_strength': 0.3,
                    'cfg_nudge': 'sun-shadow'
                },
                'outdoor_mid_conf': {
                    'shadow_blur': 10,
                    'shadow_opacity': 0.55,
                    'ao_strength': 0.4,
                    'cfg_nudge': 'balanced'
                },
                'indoor_window': {
                    'shadow_blur': 14,
                    'shadow_opacity': 0.45,
                    'ao_strength': 0.5,
                    'cfg_nudge': 'single-direction'
                },
                'indoor_multilight': {
                    'shadow_blur': 18,
                    'shadow_opacity': 0.35,
                    'ao_strength': 0.6,
                    'cfg_nudge': 'soften'
                }
            }
        }
        
        # Update with custom config if provided
        if config:
            self.config.update(config)
    
    def analyze(self, img_bgr: np.ndarray) -> SceneClassificationResult:
        """
        Analyze image to determine if it's outdoor or indoor
        
        Args:
            img_bgr: Input image in BGR format
            
        Returns:
            SceneClassificationResult with classification and features
        """
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        # Extract all features
        features = {}
        
        # 1. Sky detection
        sky_mask, sky_touch_top, sky_conf = self._detect_sky(img_bgr)
        features['sky_area_ratio'] = np.mean(sky_mask) if sky_mask is not None else 0.0
        features['sky_conf'] = sky_conf
        features['sky_touch_top'] = sky_touch_top
        
        # 2. Global luminance profile
        luma_features = self._analyze_luminance(gray)
        features.update(luma_features)
        
        # 3. Directional contrast analysis
        edge_features = self._analyze_directional_contrast(gray)
        features.update(edge_features)
        
        # 4. Color temperature analysis
        color_features = self._analyze_color_temperature(img_bgr)
        features.update(color_features)
        
        # 5. Horizon detection
        horizon_score = self._detect_horizon(gray)
        features['horizon_score'] = horizon_score
        
        # 6. Depth-like parallax proxy
        low_freq_ratio = self._analyze_frequency_content(gray)
        features['low_freq_ratio'] = low_freq_ratio
        
        # 7. Window false-positive detection
        window_features = self._detect_windows(img_bgr, sky_mask)
        features.update(window_features)
        
        # Calculate outdoor score using rule-based fusion
        score = self._calculate_outdoor_score(features)
        
        # Determine scene type and confidence
        is_outdoor = score >= self.config['thresholds']['outdoor_thresh']
        outdoor_conf = self._sigmoid(score, self.config['thresholds']['outdoor_thresh'])
        
        # Determine specific scene type
        scene_type = self._determine_scene_type(features, is_outdoor, outdoor_conf)
        
        return SceneClassificationResult(
            is_outdoor=is_outdoor,
            outdoor_conf=outdoor_conf,
            features=features,
            sky_mask=sky_mask,
            scene_type=scene_type
        )
    
    def _detect_sky(self, img_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], bool, float]:
        """
        Detect sky regions using HSV color space
        
        Returns:
            (sky_mask, sky_touch_top, sky_conf)
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Sky color range (blue-ish)
        thresh = self.config['thresholds']
        sky_mask = (
            (h > thresh['sky_hue_min']) & 
            (h < thresh['sky_hue_max']) & 
            (s > thresh['sky_sat_min']) & 
            (v > thresh['sky_val_min'])
        )
        
        if not np.any(sky_mask):
            return None, False, 0.0
        
        # Morphological cleanup
        sky_mask = sky_mask.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_OPEN, kernel)
        sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, kernel)
        
        # Check if sky touches top of image
        sky_touch_top = np.mean(sky_mask[0, :]) > 1
        
        # Calculate sky confidence based on color consistency
        sky_conf = np.mean(sky_mask > 0) * (1.0 if sky_touch_top else 0.7)
        
        return sky_mask > 0, sky_touch_top, sky_conf
    
    def _analyze_luminance(self, gray: np.ndarray) -> Dict[str, float]:
        """
        Analyze global luminance profile
        
        Returns:
            Dictionary with luminance features
        """
        # Apply Gaussian blur for smoother histogram
        blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=5)
        
        # Calculate histogram
        hist = cv2.calcHist([blurred], [0], None, [256], [0, 256]).ravel()
        hist_norm = hist / hist.sum()
        
        # Cumulative distribution
        cdf = np.cumsum(hist_norm)
        
        # Extract features
        p95_idx = np.searchsorted(cdf, 0.95)
        p95_luma = p95_idx / 255.0
        
        mean_luma = blurred.mean() / 255.0
        std_luma = blurred.std() / 255.0
        
        # Highlight and shadow mass
        highlight_mass = np.sum(hist_norm[220:])  # Very bright pixels
        shadow_mass = np.sum(hist_norm[:30])      # Very dark pixels
        
        return {
            'p95_luma': p95_luma,
            'mean_luma': mean_luma,
            'std_luma': std_luma,
            'highlight_mass': highlight_mass,
            'shadow_mass': shadow_mass
        }
    
    def _analyze_directional_contrast(self, gray: np.ndarray) -> Dict[str, float]:
        """
        Analyze directional contrast using structure tensor
        
        Returns:
            Dictionary with edge direction features
        """
        # Compute gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Structure tensor components
        Ixx = grad_x * grad_x
        Ixy = grad_x * grad_y
        Iyy = grad_y * grad_y
        
        # Smooth structure tensor
        kernel_size = 15
        Ixx = cv2.GaussianBlur(Ixx, (kernel_size, kernel_size), 0)
        Ixy = cv2.GaussianBlur(Ixy, (kernel_size, kernel_size), 0)
        Iyy = cv2.GaussianBlur(Iyy, (kernel_size, kernel_size), 0)
        
        # Compute eigenvalues and orientation
        trace = Ixx + Iyy
        det = Ixx * Iyy - Ixy * Ixy
        
        # Avoid division by zero
        eps = 1e-8
        lambda1 = (trace + np.sqrt(trace * trace - 4 * det + eps)) / 2
        lambda2 = (trace - np.sqrt(trace * trace - 4 * det + eps)) / 2
        
        # Edge strength
        edge_strength = np.sqrt(lambda1 + lambda2)
        edge_strength_p95 = np.percentile(edge_strength, 95) / 255.0
        
        # Edge direction entropy (lower = more directional)
        orientation = np.arctan2(2 * Ixy, Ixx - Iyy) / 2
        orientation_hist, _ = np.histogram(orientation.flatten(), bins=18, range=(-np.pi/2, np.pi/2))
        orientation_hist = orientation_hist / orientation_hist.sum()
        
        # Calculate entropy
        eps = 1e-8
        edge_dir_entropy = -np.sum(orientation_hist * np.log(orientation_hist + eps))
        edge_dir_entropy = edge_dir_entropy / np.log(18)  # Normalize to [0, 1]
        
        return {
            'edge_dir_entropy': edge_dir_entropy,
            'edge_strength_p95': edge_strength_p95
        }
    
    def _analyze_color_temperature(self, img_bgr: np.ndarray) -> Dict[str, float]:
        """
        Analyze color temperature and color ratios
        
        Returns:
            Dictionary with color temperature features
        """
        # Convert to RGB for better color analysis
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        r, g, b = cv2.split(img_rgb)
        
        # Simple color temperature proxy (blue/red ratio)
        blue_red_ratio = np.mean(b) / (np.mean(r) + 1e-8)
        
        # Analyze highlights specifically
        bright_mask = (r + g + b) > 600  # Bright pixels
        if np.any(bright_mask):
            blue_red_ratio_highlights = np.mean(b[bright_mask]) / (np.mean(r[bright_mask]) + 1e-8)
        else:
            blue_red_ratio_highlights = blue_red_ratio
        
        # Kelvin proxy (very rough approximation)
        # Higher blue/red ratio = cooler temperature
        kelvin_proxy = 3000 + (blue_red_ratio * 4000)  # Rough range 3000-7000K
        
        return {
            'kelvin_proxy': kelvin_proxy,
            'blue_red_ratio': blue_red_ratio,
            'blue_red_ratio_highlights': blue_red_ratio_highlights
        }
    
    def _detect_horizon(self, gray: np.ndarray) -> float:
        """
        Detect horizon lines using Hough transform
        
        Returns:
            Horizon score (0-1)
        """
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Hough line detection
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        if lines is None:
            return 0.0
        
        horizon_score = 0.0
        h, w = gray.shape
        
        for line in lines:
            rho, theta = line[0]
            
            # Check if line is near horizontal (within 20 degrees)
            if abs(theta - np.pi/2) < np.pi/9:  # 20 degrees
                # Check if line is in upper third of image (typical horizon position)
                y_pos = rho / np.sin(theta)
                if 0 < y_pos < h * 0.4:  # Upper 40% of image
                    horizon_score += 1.0
        
        # Normalize by number of lines
        horizon_score = min(horizon_score / len(lines), 1.0)
        
        return horizon_score
    
    def _analyze_frequency_content(self, gray: np.ndarray) -> float:
        """
        Analyze frequency content as depth-like parallax proxy
        
        Returns:
            Low frequency ratio (0-1)
        """
        # Downsample for efficiency
        small_gray = cv2.resize(gray, (128, 128))
        
        # Compute local variance map
        kernel_size = 7
        mean_filtered = cv2.blur(small_gray, (kernel_size, kernel_size))
        mean_sq_filtered = cv2.blur(small_gray.astype(np.float32)**2, (kernel_size, kernel_size))
        variance_map = mean_sq_filtered - mean_filtered.astype(np.float32)**2
        
        # Calculate frequency content
        variance_hist, _ = np.histogram(variance_map.flatten(), bins=50)
        variance_hist = variance_hist / variance_hist.sum()
        
        # Low frequency ratio (outdoor has more low-frequency content)
        low_freq_ratio = np.sum(variance_hist[:25])  # Lower half of variance spectrum
        
        return low_freq_ratio
    
    def _detect_windows(self, img_bgr: np.ndarray, sky_mask: Optional[np.ndarray]) -> Dict[str, float]:
        """
        Detect windows and bright rectangular regions
        
        Returns:
            Dictionary with window detection features
        """
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Detect bright regions
        thresh_val = self.config['thresholds']['window_bright_thresh']
        _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        window_bright_rect_ratio = 0.0
        sky_in_windows = 0.0
        
        for contour in contours:
            # Calculate bounding rectangle
            x, y, rect_w, rect_h = cv2.boundingRect(contour)
            area = rect_w * rect_h
            total_area = h * w
            
            # Check if it's a large bright patch
            if area > total_area * self.config['thresholds']['window_min_area_ratio']:
                # Check aspect ratio (rectangular)
                aspect_ratio = rect_w / float(rect_h)
                if 0.3 < aspect_ratio < 3.5:
                    window_bright_rect_ratio += area / total_area
                    
                    # Check if sky is only inside this rectangle
                    if sky_mask is not None:
                        roi_sky = sky_mask[y:y+rect_h, x:x+rect_w]
                        if np.any(roi_sky):
                            sky_in_windows += np.sum(roi_sky)
        
        # Check if sky touches top of image
        sky_touch_top = False
        if sky_mask is not None:
            sky_touch_top = np.mean(sky_mask[0, :]) > 0.1
        
        return {
            'window_bright_rect_ratio': window_bright_rect_ratio,
            'sky_in_windows': sky_in_windows,
            'sky_touch_top': sky_touch_top
        }
    
    def _calculate_outdoor_score(self, features: Dict[str, Any]) -> float:
        """
        Calculate outdoor score using rule-based fusion
        
        Returns:
            Outdoor score (can be negative)
        """
        weights = self.config['weights']
        score = 0.0
        
        # Add weighted features
        score += weights['sky_area_ratio'] * features['sky_area_ratio']
        score += weights['sky_conf'] * features['sky_conf']
        score += weights['p95_luma'] * features['p95_luma']
        score += weights['highlight_mass'] * features['highlight_mass']
        score += weights['window_penalty'] * features['window_bright_rect_ratio']
        score += weights['edge_dir_entropy'] * features['edge_dir_entropy']
        score += weights['horizon_score'] * features['horizon_score']
        score += weights['low_freq_ratio'] * features['low_freq_ratio']
        score += weights['sky_touch_top'] * (1.0 if features['sky_touch_top'] else 0.0)
        score += weights['color_temp'] * (features['kelvin_proxy'] - 3000) / 4000  # Normalize
        score += weights['blue_red_ratio'] * min(features['blue_red_ratio'], 2.0) / 2.0  # Cap at 2.0
        
        return score
    
    def _sigmoid(self, score: float, center: float = 0.5) -> float:
        """
        Apply sigmoid function to convert score to confidence
        
        Returns:
            Confidence value (0-1)
        """
        # Sigmoid with steepness parameter
        steepness = 8
        return 1.0 / (1.0 + np.exp(-steepness * (score - center)))
    
    def _determine_scene_type(self, features: Dict[str, Any], is_outdoor: bool, outdoor_conf: float) -> str:
        """
        Determine specific scene type based on features
        
        Returns:
            Scene type string
        """
        if is_outdoor:
            if features['mean_luma'] < 0.3:
                return "outdoor-night"
            else:
                return "outdoor"
        else:
            # Indoor classification
            if features['window_bright_rect_ratio'] > 0.05:
                return "indoor-window"
            elif features['highlight_mass'] > 0.1:
                return "indoor-multilight"
            else:
                return "indoor"
    
    def get_shadow_parameters(self, result: SceneClassificationResult) -> Dict[str, Any]:
        """
        Get shadow generation parameters based on scene classification
        
        Returns:
            Dictionary with shadow parameters
        """
        scene_type = result.scene_type
        outdoor_conf = result.outdoor_conf
        
        # Select appropriate preset
        if scene_type == "outdoor" and outdoor_conf >= 0.7:
            preset = self.config['presets']['outdoor_high_conf']
        elif scene_type == "outdoor":
            preset = self.config['presets']['outdoor_mid_conf']
        elif scene_type == "indoor-window":
            preset = self.config['presets']['indoor_window']
        else:  # indoor-multilight or indoor
            preset = self.config['presets']['indoor_multilight']
        
        return preset.copy()


def create_scene_classifier(config: Optional[Dict] = None) -> SceneClassifier:
    """
    Factory function to create a scene classifier
    
    Args:
        config: Optional configuration dictionary
        
    Returns:
        Configured SceneClassifier instance
    """
    return SceneClassifier(config)


# Example usage and testing
if __name__ == "__main__":
    # Test with a sample image
    import sys
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        img = cv2.imread(image_path)
        
        if img is not None:
            classifier = SceneClassifier()
            result = classifier.analyze(img)
            
            print(f"Scene Type: {result.scene_type}")
            print(f"Outdoor Confidence: {result.outdoor_conf:.3f}")
            print(f"Is Outdoor: {result.is_outdoor}")
            
            # Print key features
            print("\nKey Features:")
            for key, value in result.features.items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.3f}")
                else:
                    print(f"  {key}: {value}")
            
            # Get shadow parameters
            shadow_params = classifier.get_shadow_parameters(result)
            print(f"\nShadow Parameters:")
            for key, value in shadow_params.items():
                print(f"  {key}: {value}")
        else:
            print(f"Could not load image: {image_path}")
    else:
        print("Usage: python scene_classifier.py <image_path>")
