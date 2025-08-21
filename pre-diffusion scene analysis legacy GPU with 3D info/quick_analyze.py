#!/usr/bin/env python3
"""
Quick Analyze - Enhanced command line interface for custom images
Usage: python3 quick_analyze.py <image_path> [output_dir]
"""

import sys
import os
import numpy as np
from scene_analyzer import SceneAnalyzer
import cv2


def quick_analyze(image_path, output_dir=None):
    """Enhanced quick analysis of a custom image using all available modules"""
    
    # Validate image path
    if not os.path.exists(image_path):
        print(f"❌ Error: Image file not found: {image_path}")
        return False
    
    # Set default output directory
    if output_dir is None:
        from pathlib import Path
        image_name = Path(image_path).stem
        output_dir = f"quick_analysis_{image_name}"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"🔍 Analyzing: {image_path}")
    print(f"📁 Output: {output_dir}")
    
    try:
        # Initialize analyzer
        analyzer = SceneAnalyzer()
        
        # Load and validate image
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not load image: {image_path}")
            return False
        
        height, width = image.shape[:2]
        print(f"📐 Image size: {width}x{height} pixels")
        
        # Perform comprehensive scene analysis
        print("🔍 Performing comprehensive scene analysis...")
        analysis = analyzer.analyze_scene(image_path)
        
        # Display comprehensive results
        print("\n=== Comprehensive Analysis Results ===")
        
        # Scene classification
        print(f"🏠 Scene Type: {analysis.scene_type}")
        print(f"🌍 Indoor/Outdoor: {'Outdoor' if analysis.is_outdoor else 'Indoor'}")
        if hasattr(analysis, 'outdoor_confidence') and analysis.outdoor_confidence > 0:
            print(f"🎯 Outdoor Confidence: {analysis.outdoor_confidence:.2f}")
        
        # Light direction analysis
        print(f"💡 Primary Light Direction: ({analysis.light_direction[0]:.3f}, {analysis.light_direction[1]:.3f})")
        if analysis.effective_light_direction:
            print(f"⚡ Effective Light Direction: ({analysis.effective_light_direction[0]:.3f}, {analysis.effective_light_direction[1]:.3f})")
        
        # Subject information
        if analysis.subject_center:
            print(f"👤 Subject Center: {analysis.subject_center}")
        if analysis.light_source_position:
            print(f"☀️ Primary Light Source Position: {analysis.light_source_position}")
        
        # Multi-light analysis
        if hasattr(analysis, 'light_sources') and analysis.light_sources:
            print(f"\n💡 Multi-Light Analysis:")
            print(f"   • Total Light Sources Detected: {len(analysis.light_sources)}")
            
            for i, light in enumerate(analysis.light_sources[:5]):  # Show top 5
                light_type = "Virtual" if light.is_virtual else "Real"
                print(f"   • Light {i+1}: {light_type} at {light.position}")
                print(f"     - Intensity: {light.intensity:.3f}")
                print(f"     - Direction: ({light.vector[0]:.3f}, {light.vector[1]:.3f})")
                print(f"     - Distance: {light.distance:.1f}px")
                print(f"     - Confidence: {light.confidence:.3f}")
                print(f"     - Softness Hint: {light.softness_hint:.3f}")
        
        # Scene classification details
        if hasattr(analysis, 'scene_classification') and analysis.scene_classification:
            scene_class = analysis.scene_classification
            print(f"\n🏷️ Scene Classification Details:")
            print(f"   • Scene Type: {scene_class.scene_type}")
            print(f"   • Outdoor Confidence: {scene_class.outdoor_conf:.3f}")
            print(f"   • Indoor Confidence: {1.0 - scene_class.outdoor_conf:.3f}")
            if hasattr(scene_class, 'features') and scene_class.features:
                print(f"   • Features Available: {len(scene_class.features)}")
        
        # Exposure and brightness analysis
        print(f"\n📊 Exposure Analysis:")
        mean_exposure = np.mean(analysis.exposure_map)
        exposure_std = np.std(analysis.exposure_map)
        print(f"   • Mean Exposure: {mean_exposure:.3f} ± {exposure_std:.3f}")
        print(f"   • Exposure Range: [{analysis.exposure_map.min():.3f}, {analysis.exposure_map.max():.3f}]")
        
        if hasattr(analysis, 'brightness_score') and analysis.brightness_score > 0:
            print(f"   • Brightness Score: {analysis.brightness_score:.3f}")
        
        # Sky analysis (for outdoor scenes)
        if analysis.is_outdoor and hasattr(analysis, 'sky_blue_ratio'):
            print(f"   • Sky Blue Ratio: {analysis.sky_blue_ratio:.3f}")
        
        # Light direction interpretation
        print(f"\n🧭 Light Direction Interpretation:")
        dx, dy = analysis.light_direction
        if abs(dx) > abs(dy):
            direction = "horizontal"
            side = "right" if dx > 0 else "left"
        else:
            direction = "vertical"
            side = "downward" if dy > 0 else "upward"
        
        print(f"   • Primary Direction: {direction} ({side})")
        
        # Shadow generation recommendations
        print(f"\n🎨 Shadow Generation Recommendations:")
        if analysis.is_outdoor:
            print("   • Use sharp, dark shadows (high contrast)")
            print("   • Apply stronger blur for shadow edges")
            print("   • Consider time of day based on exposure map")
        else:
            print("   • Use soft, lighter shadows (low contrast)")
            print("   • Apply gentle blur for shadow edges")
            if hasattr(analysis, 'light_sources') and len(analysis.light_sources) > 1:
                print("   • Consider multiple light sources for complex shadows")
        
        print(f"   • Shadow direction: {side}")
        print(f"   • Shadow intensity: {'High' if mean_exposure > 0.6 else 'Medium' if mean_exposure > 0.4 else 'Low'}")
        
        # Save comprehensive analysis results
        print("\n💾 Saving comprehensive analysis results...")
        analyzer.save_analysis_results(analysis, output_dir)
        
        # Create enhanced visualization
        print("📊 Creating enhanced visualization...")
        viz_path = os.path.join(output_dir, "scene_analysis_visualization.png")
        analyzer.visualize_analysis(image_path, analysis, viz_path)
        
        # List generated files
        print(f"\n📄 Generated Files in '{output_dir}':")
        for file in sorted(os.listdir(output_dir)):
            file_path = os.path.join(output_dir, file)
            if os.path.isfile(file_path):
                size = os.path.getsize(file_path)
                print(f"   • {file} ({size:,} bytes)")
        
        print("\n✅ Enhanced Analysis Complete!")
        print(f"📁 All results saved in: {output_dir}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function"""
    if len(sys.argv) < 2:
        print("Usage: python3 quick_analyze.py <image_path> [output_dir]")
        print("\nExample:")
        print("  python3 quick_analyze.py my_photo.jpg")
        print("  python3 quick_analyze.py my_photo.jpg custom_output")
        return 1
    
    image_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    success = quick_analyze(image_path, output_dir)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
