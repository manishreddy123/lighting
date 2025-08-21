import cv2
import numpy as np
from typing import Tuple, Dict, Optional, List
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for parallel processing
import matplotlib.pyplot as plt
from ultralytics import YOLO
import math
from dataclasses import dataclass
from scipy import signal
from scipy.ndimage import gaussian_filter
from scene_classifier import SceneClassifier, SceneClassificationResult
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
import json


@dataclass
class LightSource:
    """Data class for individual light source information"""
    position: Tuple[int, int]  # (x, y) position in image
    vector: Tuple[float, float]  # (dx, dy) normalized direction vector
    intensity: float  # Relative intensity (0-1)
    distance: float  # Distance from subject center
    confidence: float = 0.0  # Detection confidence
    is_virtual: bool = False  # Whether this is an off-frame virtual light
    softness_hint: float = 0.5  # Shadow softness hint (0=hard, 1=soft)

@dataclass
class SceneAnalysis:
    """Data class to store scene analysis results"""
    light_direction: Tuple[float, float]  # (x, y) vector from subject to light (primary/effective)
    is_outdoor: bool
    exposure_map: np.ndarray
    subject_center: Optional[Tuple[int, int]] = None
    light_source_position: Optional[Tuple[int, int]] = None
    brightness_score: float = 0.0
    sky_blue_ratio: float = 0.0
    # New multi-light fields
    light_sources: List[LightSource] = None
    scene_type: str = "unknown"  # "outdoor", "indoor", "indoor-multilight"
    effective_light_direction: Optional[Tuple[float, float]] = None
    # Scene classification context
    scene_classification: Optional[SceneClassificationResult] = None
    outdoor_confidence: float = 0.0


class SceneAnalyzer:
    """
    Comprehensive scene analysis for light direction estimation
    """
    
    def __init__(self, yolo_model_path: str = "yolov8n.pt"):
        """
        Initialize the scene analyzer with YOLO model for person detection
        
        Args:
            yolo_model_path: Path to YOLO model file
        """
        self.yolo_model = YOLO(yolo_model_path)
        self.scene_classifier = SceneClassifier()
        
        # Configuration for light detection
        self.config = {
            'BILATERAL_SIGMA_SPACE': 0.15,  # * min(H,W)
            'L_PEAK_THR': 0.7,  # * max(L)
            'HALO_AREA_MIN': 0.002,  # * H * W
            'ECC_MAX': 0.95,
            'EDGE_ALIGN_DEG': 15,
            'SPECULAR_CHROMA_THR': 0.04,
            'VIRTUAL_LIGHT_MAX': 2,
            'CLUSTER_ANGLE_EPS': 10,  # degrees
            'ENABLE_TINY_MATERIAL_NET': False,
            'NMS_RADIUS': 0.03,  # * min(H,W)
            'YOLO_MIN_CONF': 0.5,
            'YOLO_MIN_AREA_FRAC': 0.01,  # 1% of image area
        }
    
    def analyze_scene(self, image_path: str) -> SceneAnalysis:
        """
        Analyze scene for light direction, indoor/outdoor classification, and multi-light detection
        Args:
            image_path: Path to input image
        Returns:
            SceneAnalysis object with comprehensive results
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        
        # Scene classification
        scene_classification = self.scene_classifier.analyze(image)
        is_outdoor = scene_classification.is_outdoor
        scene_type = scene_classification.scene_type
        
        # Detect subjects
        subjects = self._detect_subjects(image)
        subject_center = self._get_subject_center(subjects)
        
        # If no subject detected, use image center
        if subject_center is None:
            h, w = image.shape[:2]
            subject_center = (w // 2, h // 2)
        
        # Analyze light direction with comprehensive multi-light detection
        light_direction, light_source_pos, light_sources = self._estimate_light_direction_comprehensive(
            image, gray, subject_center, not is_outdoor
        )
        
        # Enhance scene type with multi-light information
        if not is_outdoor and len(light_sources) > 1:
            scene_type = "indoor-multilight"
        
        # Generate exposure map
        exposure_map = self._create_exposure_map(gray)
        
        return SceneAnalysis(
            light_direction=light_direction,
            is_outdoor=is_outdoor,
            exposure_map=exposure_map,
            subject_center=subject_center,
            light_source_position=light_source_pos,
            brightness_score=getattr(self, 'brightness_score', 0.0),
            sky_blue_ratio=getattr(self, 'sky_blue_ratio', 0.0),
            light_sources=light_sources,
            scene_type=scene_type,
            effective_light_direction=light_direction,
            scene_classification=scene_classification,
            outdoor_confidence=scene_classification.outdoor_conf
        )
    
    def _detect_subjects(self, image: np.ndarray) -> List[Dict]:
        """
        Detect people in the image using YOLO with robust filtering
        
        Args:
            image: Input image
            
        Returns:
            List of detected subjects with bounding boxes, confidence, and area
        """
        H, W = image.shape[:2]
        min_area = self.config['YOLO_MIN_AREA_FRAC'] * H * W
        conf_thr = self.config['YOLO_MIN_CONF']

        # Limit to person class (0) and silence logs
        results = self.yolo_model(image, classes=[0], verbose=False)
        subjects = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                # class check (defensive) + confidence gate
                cls_id = int(box.cls[0].item()) if hasattr(box, 'cls') else 0
                conf = float(box.conf[0].item()) if hasattr(box, 'conf') else 0.0
                if cls_id != 0 or conf < conf_thr:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                # clamp & compute area
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W-1, x2), min(H-1, y2)
                area = max(0, x2 - x1) * max(0, y2 - y1)
                if area < min_area:
                    continue

                subjects.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': conf,
                    'area': area,
                    'center': [(x1 + x2)//2, (y1 + y2)//2],
                })

        return subjects
    
    def _get_subject_center(self, subjects: List[Dict]) -> Optional[Tuple[int, int]]:
        """
        Get the center of the main subject (prefer max area, then confidence)
        
        Args:
            subjects: List of detected subjects
            
        Returns:
            Center coordinates (x, y) or None if no subjects
        """
        if not subjects:
            return None
        main = max(subjects, key=lambda s: (s.get('area', 0), s.get('confidence', 0.0)))
        return tuple(main['center'])
    
    def _illumination_map(self, gray: np.ndarray, sigma_space: float) -> np.ndarray:
        """
        Build a "big-scale illumination" map to kill tiny glints early
        
        Args:
            gray: Grayscale image (0-1)
            sigma_space: Spatial sigma for bilateral filter
            
        Returns:
            Illumination map L(x,y)
        """
        return cv2.bilateralFilter(gray, d=0, sigmaColor=0.2, sigmaSpace=sigma_space)
    
    def _candidate_peaks(self, L: np.ndarray, thr_rel: float = 0.7, nms_r: int = 24) -> List[Tuple[int, int]]:
        """
        Find candidate light peaks using non-max suppression
        
        Args:
            L: Illumination map
            thr_rel: Relative threshold (0-1)
            nms_r: Non-max suppression radius
            
        Returns:
            List of peak coordinates (y, x)
        """
        # Threshold
        thr = thr_rel * L.max()
        pts = np.argwhere(L > thr)
        
        if len(pts) == 0:
            return []
        
        # Non-max suppression
        keep = []
        for y, x in pts:
            # Check if this is a local maximum in the neighborhood
            y_min = max(0, y - nms_r)
            y_max = min(L.shape[0], y + nms_r + 1)
            x_min = max(0, x - nms_r)
            x_max = min(L.shape[1], x + nms_r + 1)
            
            neighborhood = L[y_min:y_max, x_min:x_max]
            if L[y, x] == neighborhood.max():
                keep.append((y, x))
        
        return keep
    
    def _area_halo_ok(self, L: np.ndarray, peak: Tuple[int, int], rel: float = 0.6, A_min_frac: float = 0.002) -> Tuple[bool, float, np.ndarray]:
        """
        Test if peak has sufficient area and halo (not a tiny glint)
        
        Args:
            L: Illumination map
            peak: Peak coordinates (y, x)
            rel: Relative threshold for component
            A_min_frac: Minimum area fraction
            
        Returns:
            (is_ok, area, component_mask)
        """
        H, W = L.shape
        y, x = peak
        lvl = rel * L[y, x]
        
        # Create binary mask
        mask = (L >= lvl).astype(np.uint8)
        
        # Flood fill from peak
        component = np.zeros_like(mask)
        stack = [(y, x)]
        while stack:
            cy, cx = stack.pop()
            if (0 <= cy < H and 0 <= cx < W and 
                mask[cy, cx] == 1 and component[cy, cx] == 0):
                component[cy, cx] = 1
                stack.extend([(cy+1, cx), (cy-1, cx), (cy, cx+1), (cy, cx-1)])
        
        area = component.sum()
        A_min = A_min_frac * H * W
        
        if area < A_min:
            return False, area, component
        
        # Check eccentricity (reject extremely thin components)
        if area > 0:
            # Calculate bounding box
            y_coords, x_coords = np.where(component > 0)
            if len(y_coords) > 0:
                y_min, y_max = y_coords.min(), y_coords.max()
                x_min, x_max = x_coords.min(), x_coords.max()
                width = x_max - x_min + 1
                height = y_max - y_min + 1
                
                # Simple eccentricity check
                if width > 0 and height > 0:
                    aspect_ratio = max(width, height) / min(width, height)
                    if aspect_ratio > 10:  # Very thin
                        return False, area, component
        
        return True, area, component
    
    def _radial_falloff_ok(self, gray: np.ndarray, center: Tuple[int, int], comp: np.ndarray, r_max: int = 64) -> Tuple[bool, float]:
        """
        Test radial falloff fit (reject sharp spikes)
        
        Args:
            gray: Original grayscale image
            center: Peak center (y, x)
            comp: Component mask
            r_max: Maximum radius to check
            
        Returns:
            (is_ok, R2_score)
        """
        y, x = center
        H, W = gray.shape
        
        # Sample mean intensity in concentric rings
        rings = []
        means = []
        
        for r in range(1, min(r_max, min(H, W) // 2)):
            # Create ring mask
            Y, X = np.ogrid[:H, :W]
            ring_mask = ((Y - y)**2 + (X - x)**2 >= (r-1)**2) & ((Y - y)**2 + (X - x)**2 < r**2)
            
            if ring_mask.sum() > 0:
                ring_intensity = gray[ring_mask].mean()
                rings.append(r)
                means.append(ring_intensity)
        
        if len(rings) < 3:
            return True, 0.5  # Not enough data, assume OK
        
        # Simple falloff check: intensity should decrease with distance
        if len(means) >= 2:
            # Check if intensity generally decreases
            decreasing_count = sum(1 for i in range(1, len(means)) if means[i] <= means[i-1])
            falloff_ratio = decreasing_count / (len(means) - 1)
            
            # Reject if intensity doesn't fall off (sharp spike)
            if falloff_ratio < 0.6:
                return False, falloff_ratio
        
        return True, 0.8
    
    def _specularity_score_hsv(self, bgr: np.ndarray, center: Tuple[int, int], r_in: int = 6, r_out: int = 24) -> float:
        """
        Compute specularity index (whiteness/achromatic spike)
        
        Args:
            bgr: BGR image
            center: Peak center (y, x)
            r_in: Inner radius
            r_out: Outer radius
            
        Returns:
            Specularity index
        """
        y, x = center
        H, W = bgr.shape[:2]
        
        # Convert to HSV
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
        V = hsv[..., 2]  # Value channel
        S = hsv[..., 1]  # Saturation channel
        
        # Sample inner disc
        Y, X = np.ogrid[:H, :W]
        inner_mask = (Y - y)**2 + (X - x)**2 <= r_in**2
        if inner_mask.sum() > 0:
            vin = V[inner_mask].mean()
            sin = S[inner_mask].mean()
        else:
            vin = V[y, x]
            sin = S[y, x]
        
        # Sample outer annulus
        outer_mask = ((Y - y)**2 + (X - x)**2 > r_in**2) & ((Y - y)**2 + (X - x)**2 <= r_out**2)
        if outer_mask.sum() > 0:
            vout = V[outer_mask].mean()
            sout = S[outer_mask].mean()
        else:
            vout = vin
            sout = sin
        
        # Specularity index
        SI = (vin - vout) - 0.5 * (sout - 0.2)
        return SI
    
    def _edge_locking_reject(self, gray: np.ndarray, comp: np.ndarray, angle_tol_deg: int = 15) -> bool:
        """
        Test if component aligns with edges (likely a glint)
        
        Args:
            gray: Grayscale image
            comp: Component mask
            angle_tol_deg: Angle tolerance in degrees
            
        Returns:
            True if should reject (edge-locked)
        """
        # Calculate gradients
        Gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        Gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(Gx, Gy)
        ang = np.arctan2(Gy, Gx)  # radians
        
        # Find component axis
        y_coords, x_coords = np.where(comp > 0)
        if len(y_coords) < 2:
            return False
        
        # Simple axis calculation
        y_mean, x_mean = y_coords.mean(), x_coords.mean()
        axis_angle = np.arctan2(y_coords - y_mean, x_coords - x_mean).mean()
        
        # Check alignment with edges
        agree = 0
        total = 0
        
        # Calculate 70th percentile threshold
        mag_threshold = np.percentile(mag, 70)
        
        for i in range(0, len(y_coords), 5):  # Sample every 5th point
            y, x = y_coords[i], x_coords[i]
            if mag[y, x] > mag_threshold:  # Strong edge
                angle_diff = abs(ang[y, x] - axis_angle)
                angle_diff = min(angle_diff, 2*np.pi - angle_diff)
                if angle_diff < np.deg2rad(angle_tol_deg):
                    agree += 1
                total += 1
        
        if total == 0:
            return False
        
        frac = agree / total
        return frac > 0.7  # Reject if too aligned with edges
    
    def _cluster_directions(self, directions: List[Tuple[float, float]], weights: List[float], eps_angle: float = 10) -> List[List[int]]:
        """
        Cluster light directions using simple angle-based clustering
        
        Args:
            directions: List of direction vectors
            weights: List of weights for each direction
            eps_angle: Angle threshold for clustering (degrees)
            
        Returns:
            List of cluster indices
        """
        if len(directions) == 0:
            return []
        
        # Convert to angles
        angles = [np.arctan2(dy, dx) for dx, dy in directions]
        
        # Simple clustering: group angles within threshold
        clusters = []
        used = [False] * len(angles)
        
        for i in range(len(angles)):
            if used[i]:
                continue
            
            cluster = [i]
            used[i] = True
            
            for j in range(i + 1, len(angles)):
                if used[j]:
                    continue
                
                angle_diff = abs(angles[i] - angles[j])
                angle_diff = min(angle_diff, 2*np.pi - angle_diff)
                
                if angle_diff < np.deg2rad(eps_angle):
                    cluster.append(j)
                    used[j] = True
            
            clusters.append(cluster)
        
        return clusters
    
    def _detect_multiple_lights(self, gray: np.ndarray, subject_center: Optional[Tuple[int, int]], 
                               bgr: np.ndarray = None, is_indoor: bool = True) -> List[LightSource]:
        """
        Advanced multi-light detection with anti-specular filtering
        
        Args:
            gray: Grayscale image (0-255)
            subject_center: Center of the main subject
            bgr: BGR image for color analysis
            is_indoor: Whether scene is indoor (for position prior)
            
        Returns:
            List of detected light sources
        """
        if subject_center is None:
            height, width = gray.shape
            subject_center = (width // 2, height // 2)
        
        # Normalize gray to 0-1
        gray_norm = gray.astype(np.float32) / 255.0
        H, W = gray.shape
        
        # Step 1: Build illumination map
        sigma_space = 0.15 * min(H, W)
        L = self._illumination_map(gray_norm, sigma_space)
        
        # Step 2: Find candidate peaks
        nms_r = int(0.03 * min(H, W))
        peaks = self._candidate_peaks(L, thr_rel=0.7, nms_r=nms_r)
        
        # Step 3: Anti-specular filtering
        lights = []
        specular_mask = np.zeros_like(gray_norm, dtype=np.uint8)
        
        for y, x in peaks:
            # Test A: Area & halo
            okA, area, comp = self._area_halo_ok(L, (y, x), rel=0.6, A_min_frac=0.002)
            if not okA:
                specular_mask |= comp.astype(np.uint8)
                continue
            
            # Test B: Radial falloff
            if bgr is not None:
                okR, R2 = self._radial_falloff_ok(gray_norm, (y, x), comp, r_max=64)
                if not okR:
                    specular_mask |= comp.astype(np.uint8)
                    continue
            
            # Test C: Specularity index
            if bgr is not None:
                SI = self._specularity_score_hsv(bgr, (y, x))
                if SI > 0.25 and area < 0.01 * H * W:
                    specular_mask |= comp.astype(np.uint8)
                    continue
            
            # Test D: Edge locking
            if self._edge_locking_reject(gray_norm, comp):
                specular_mask |= comp.astype(np.uint8)
                continue
            
            # Test E: Indoor position prior
            if is_indoor and (y > 0.6 * H) and area < 0.02 * H * W:
                # Low, small bright = likely glint
                specular_mask |= comp.astype(np.uint8)
                continue
            
            # Calculate vector from subject to light source
            dx = x - subject_center[0]
            dy = y - subject_center[1]
            distance = math.sqrt(dx**2 + dy**2)
            
            # Normalize vector
            if distance > 0:
                dx_norm = dx / distance
                dy_norm = dy / distance
            else:
                dx_norm, dy_norm = 0, 0
                
            lights.append({
                "center": (x, y),
                "area": area,
                "peak": L[y, x],
                "vector": (dx_norm, dy_norm),
                "distance": distance
            })
        
        # Step 4: Cluster directions with enhanced scoring
        if len(lights) > 1:
            directions = [light["vector"] for light in lights]
            weights = [light["area"] * light["peak"] for light in lights]
            clusters = self._cluster_directions(directions, weights, eps_angle=10)
            
            # Merge clusters
            merged_lights = []
            for cluster in clusters:
                if len(cluster) == 0:
                    continue
                
                # Take the brightest light from each cluster
                cluster_lights = [lights[i] for i in cluster]
                best_light = max(cluster_lights, key=lambda l: l["peak"])
                merged_lights.append(best_light)
            
            lights = merged_lights
        
        # Convert to LightSource objects
        light_sources = []
        for light in lights:
                        light_sources.append(LightSource(
                position=light["center"],
                vector=light["vector"],
                intensity=light["peak"],
                distance=light["distance"]
                        ))
        
        # Sort by intensity (brightest first)
        light_sources.sort(key=lambda x: x.intensity, reverse=True)
        
        # No hard limit - can exceed 3 when real
        return light_sources
    
    def _calculate_effective_light_direction(self, light_sources: List[LightSource]) -> Tuple[float, float]:
        """
        Calculate effective light direction as weighted average of all light sources
        
        Args:
            light_sources: List of detected light sources
            
        Returns:
            Effective light direction vector
        """
        if not light_sources:
            return (0, -1)  # Default upward direction
        
        if len(light_sources) == 1:
            return light_sources[0].vector
        
        # Calculate weighted average of all light vectors
        total_weight = 0
        weighted_dx = 0
        weighted_dy = 0
        
        for light in light_sources:
            weight = light.intensity
            total_weight += weight
            weighted_dx += light.vector[0] * weight
            weighted_dy += light.vector[1] * weight
        
        if total_weight > 0:
            effective_dx = weighted_dx / total_weight
            effective_dy = weighted_dy / total_weight
            
            # Normalize the effective vector
            magnitude = math.sqrt(effective_dx**2 + effective_dy**2)
            if magnitude > 0:
                effective_dx /= magnitude
                effective_dy /= magnitude
            
            return (effective_dx, effective_dy)
        
        return light_sources[0].vector  # Fallback to primary light
    
    def _estimate_light_direction(self, gray: np.ndarray, subject_center: Optional[Tuple[int, int]], 
                                 bgr: np.ndarray = None, is_indoor: bool = True) -> Tuple[Tuple[float, float], Optional[Tuple[int, int]], List[LightSource]]:
        """
        Estimate light direction by detecting multiple light sources
        
        Args:
            gray: Grayscale image
            subject_center: Center of the main subject
            bgr: BGR image for color analysis
            is_indoor: Whether scene is indoor (for position prior)
            
        Returns:
            Tuple of (effective_light_direction, primary_light_position, all_light_sources)
        """
        # Detect multiple light sources with anti-specular filtering
        light_sources = self._detect_multiple_lights(gray, subject_center, bgr, is_indoor)
        
        # Calculate effective light direction
        effective_direction = self._calculate_effective_light_direction(light_sources)
        
        # Get primary light position (brightest source)
        primary_position = light_sources[0].position if light_sources else None
        
        return effective_direction, primary_position, light_sources
    
    def _classify_indoor_outdoor(self, image_rgb: np.ndarray, gray: np.ndarray) -> bool:
        """
        Classify scene as indoor or outdoor based on brightness and color analysis
        
        Args:
            image_rgb: RGB image
            gray: Grayscale image
            
        Returns:
            True if outdoor, False if indoor
        """
        # Calculate overall brightness
        mean_brightness = np.mean(gray)
        
        # Count high-intensity pixels
        high_intensity_threshold = 200
        high_intensity_ratio = np.sum(gray > high_intensity_threshold) / gray.size
        
        # Check for sky-blue regions (outdoor indicator)
        sky_blue_ratio = self._detect_sky_blue_regions(image_rgb)
        
        # Decision logic
        brightness_score = mean_brightness / 255.0
        
        # Outdoor indicators:
        # - High overall brightness
        # - Many high-intensity pixels
        # - Presence of sky-blue regions
        outdoor_score = (
            brightness_score * 0.4 +
            high_intensity_ratio * 0.3 +
            sky_blue_ratio * 0.3
        )
        
        # Store the scores for later use
        self.brightness_score = brightness_score
        self.sky_blue_ratio = sky_blue_ratio
        
        return bool(outdoor_score > 0.5)
    
    def _detect_sky_blue_regions(self, image_rgb: np.ndarray) -> float:
        """
        Detect sky-blue regions in the image
        
        Args:
            image_rgb: RGB image
            
        Returns:
            Ratio of sky-blue pixels
        """
        # Define sky-blue color range in RGB
        lower_blue = np.array([100, 150, 200])
        upper_blue = np.array([180, 220, 255])
        
        # Create mask for sky-blue regions
        blue_mask = cv2.inRange(image_rgb, lower_blue, upper_blue)
        
        # Calculate ratio of sky-blue pixels
        blue_ratio = np.sum(blue_mask > 0) / blue_mask.size
        
        return blue_ratio
    
    def _estimate_light_direction_comprehensive(self, bgr: np.ndarray, gray: np.ndarray, 
                                               subject_center: Optional[Tuple[int, int]], 
                                               is_indoor: bool) -> Tuple[Tuple[float, float], 
                                                                        Optional[Tuple[int, int]], 
                                                                        List[LightSource]]:
        """
        Comprehensive light direction estimation with off-frame detection and anti-specular filtering
        """
        # For now, use the existing method but convert LightSource objects properly
        gray_uint8 = (gray * 255).astype(np.uint8)
        
        # Use existing multi-light detection
        light_sources = self._detect_multiple_lights(gray_uint8, subject_center, bgr, is_indoor)
        
        # Calculate effective light direction
        if light_sources:
            effective_direction = self._calculate_effective_light_direction(light_sources)
            primary_position = light_sources[0].position if light_sources else None
        else:
            # Fallback direction
            effective_direction = (0.0, 1.0)
            primary_position = None
        
        return effective_direction, primary_position, light_sources
    

    
    def _create_exposure_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Expect gray as float32 in [0,1]. Returns float32 in [0,1].
        """
        assert gray.dtype in (np.float32, np.float64), "gray must be float in [0,1]"
        H, W = gray.shape[:2]

        # Downsample for efficiency (keep aspect)
        scale = 0.25 if min(H, W) >= 512 else 0.5
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # Kernel ~ 3% of min side, force odd size >= 5
        k = max(5, int(0.03 * min(small.shape[:2])) | 1)
        sigma = 0.5 * k

        blurred = cv2.GaussianBlur(small, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)

        # Back to original size
        expo = cv2.resize(blurred, (W, H), interpolation=cv2.INTER_LINEAR)

        # Clamp numeric noise
        expo = np.clip(expo.astype(np.float32), 0.0, 1.0)
        return expo
    









    
    def visualize_analysis(self, image_path: str, analysis: SceneAnalysis, output_path: str = None):
        """
        Visualize the scene analysis results
        
        Args:
            image_path: Path to input image
            analysis: SceneAnalysis object
            output_path: Path to save visualization (optional)
        """
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create subplots - simplified layout without floor mask and AO mask
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Scene Analysis Results', fontsize=16)
        
        # Original image with light direction visualization
        axes[0].imshow(image_rgb)
        axes[0].set_title('Light Direction Analysis')
        axes[0].axis('off')
        
        # Light direction visualization
        # Always show subject center (use image center if no subject detected)
        subject_center = analysis.subject_center
        if subject_center is None:
            # Use image center as fallback
            h, w = image_rgb.shape[:2]
            subject_center = (w // 2, h // 2)
        
        axes[0].plot(subject_center[0], subject_center[1], 'ro', markersize=10, label='Subject')
        
        # Plot all light sources
        if hasattr(analysis, 'light_sources') and analysis.light_sources:
            colors = ['yellow', 'orange', 'red', 'green', 'blue', 'purple']
            for i, light in enumerate(analysis.light_sources):
                color = colors[i] if i < len(colors) else 'yellow'
                marker = 'o' if not light.is_virtual else 's'  # Circle for real, square for virtual
                label = f'Light {i+1}'
                if light.is_virtual:
                    label += ' (Off-Camera)'
                label += f' (I={light.intensity:.2f})'
                
                # Always plot the light source position if it's valid
                if light.position[0] >= 0 and light.position[1] >= 0:
                    axes[0].plot(light.position[0], light.position[1], marker, 
                                   color=color, markersize=10, 
                                   label=label, markeredgecolor='black', markeredgewidth=1)
                
                # Draw arrow from subject to light source
                arrow_length = 50 * light.intensity  # Longer arrow for brighter lights
                axes[0].arrow(subject_center[0], subject_center[1],
                               light.vector[0] * arrow_length, light.vector[1] * arrow_length,
                               head_width=10, head_length=10, fc=color, ec=color, alpha=0.8, linewidth=2)
            
            # Draw effective light direction (thicker, more prominent)
            if analysis.effective_light_direction:
                axes[0].arrow(subject_center[0], subject_center[1],
                               analysis.effective_light_direction[0] * 80, 
                               analysis.effective_light_direction[1] * 80,
                               head_width=15, head_length=15, fc='white', ec='white', 
                               linewidth=4, label='Effective Direction', alpha=0.9)
        
        elif analysis.light_source_position:
            # Fallback to single light source
            axes[0].plot(analysis.light_source_position[0], analysis.light_source_position[1], 'yo', markersize=12, label='Light Source', markeredgecolor='black', markeredgewidth=1)
            axes[0].arrow(subject_center[0], subject_center[1], 
                           analysis.light_direction[0] * 60, analysis.light_direction[1] * 60,
                           head_width=12, head_length=12, fc='yellow', ec='yellow', linewidth=3)
        
        axes[0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Exposure map
        axes[1].imshow(analysis.exposure_map, cmap='hot')
        axes[1].set_title('Exposure Map')
        axes[1].axis('off')
        
        # Scene classification and light direction info combined
        if hasattr(analysis, 'scene_type'):
            scene_type = analysis.scene_type.replace('-', ' ').title()
        else:
            scene_type = "Outdoor" if analysis.is_outdoor else "Indoor"
        
        # Add light source count and direction info
        light_count = len(analysis.light_sources) if hasattr(analysis, 'light_sources') and analysis.light_sources else 1
        
        if hasattr(analysis, 'light_sources') and analysis.light_sources:
            light_info = f"Effective Direction: ({analysis.effective_light_direction[0]:.2f}, {analysis.effective_light_direction[1]:.2f})"
            if len(analysis.light_sources) > 1:
                light_info += f"\nPrimary: ({analysis.light_sources[0].vector[0]:.2f}, {analysis.light_sources[0].vector[1]:.2f})"
        else:
            light_info = f"Light Direction: ({analysis.light_direction[0]:.2f}, {analysis.light_direction[1]:.2f})"
        
        combined_info = f'Scene Type: {scene_type}\nLight Sources: {light_count}\n\n{light_info}'
        
        axes[2].text(0.5, 0.5, combined_info, 
                       ha='center', va='center', transform=axes[2].transAxes, fontsize=12)
        axes[2].set_title('Scene & Light Analysis')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def save_analysis_results(self, analysis: SceneAnalysis, output_dir: str):
        """
        Save analysis results as separate files
        
        Args:
            analysis: SceneAnalysis object
            output_dir: Directory to save results
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Save exposure map
        exposure_uint8 = (analysis.exposure_map * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(output_dir, 'exposure_map.png'), exposure_uint8)
        
        # Save metadata with proper type conversion for JSON serialization
        def convert_for_json(obj):
            """Convert numpy types to JSON-serializable types"""
            if isinstance(obj, np.bool_):
                return bool(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            else:
                return obj
        
        metadata = {
            'light_direction': (float(analysis.light_direction[0]), float(analysis.light_direction[1])),
            'is_outdoor': bool(analysis.is_outdoor),
            'subject_center': (int(analysis.subject_center[0]), int(analysis.subject_center[1])) if analysis.subject_center else None,
            'light_source_position': (int(analysis.light_source_position[0]), int(analysis.light_source_position[1])) if analysis.light_source_position else None,
            'brightness_score': float(analysis.brightness_score),
            'sky_blue_ratio': float(analysis.sky_blue_ratio),
            'scene_type': str(analysis.scene_type),
            'effective_light_direction': (float(analysis.effective_light_direction[0]), float(analysis.effective_light_direction[1])) if analysis.effective_light_direction else None,
            'outdoor_confidence': float(analysis.outdoor_confidence),
            'light_sources': [
                {
                    'position': (int(light.position[0]), int(light.position[1])),
                    'vector': (float(light.vector[0]), float(light.vector[1])),
                    'intensity': float(light.intensity),
                    'distance': float(light.distance),
                    'confidence': float(light.confidence),
                    'is_virtual': bool(light.is_virtual),
                    'softness_hint': float(light.softness_hint)
                }
                for light in analysis.light_sources
            ] if analysis.light_sources else [],
            'scene_classification': {
                'scene_type': analysis.scene_classification.scene_type if analysis.scene_classification else None,
                'outdoor_conf': analysis.outdoor_confidence,
                'features': analysis.scene_classification.features if analysis.scene_classification else {}
            }
        }
        
        # Convert entire metadata for JSON serialization
        metadata = convert_for_json(metadata)
        
        import json
        with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
    

    
    def _create_exposure_map(self, gray: np.ndarray) -> np.ndarray:
        """
        Expect gray as float32 in [0,1]. Returns float32 in [0,1].
        """
        assert gray.dtype in (np.float32, np.float64), "gray must be float in [0,1]"
        H, W = gray.shape[:2]

        # Downsample for efficiency (keep aspect)
        scale = 0.25 if min(H, W) >= 512 else 0.5
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # Kernel ~ 3% of min side, force odd size >= 5
        k = max(5, int(0.03 * min(small.shape[:2])) | 1)
        sigma = 0.5 * k

        blurred = cv2.GaussianBlur(small, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)

        # Back to original size
        expo = cv2.resize(blurred, (W, H), interpolation=cv2.INTER_LINEAR)

        # Clamp numeric noise
        expo = np.clip(expo.astype(np.float32), 0.0, 1.0)
        return expo
    

