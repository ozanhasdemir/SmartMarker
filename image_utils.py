from PIL import Image, ImageStat, ImageOps
import os
from typing import Tuple, Dict, Any

class ImageAnalyzer:
    """
    Handles local image analysis to generate metadata for the AI,
    and applies watermarks based on AI decisions.
    Strictly local processing - no pixel data leaves this class.
    """
    
    @staticmethod
    def analyze(image_path: str) -> Dict[str, Any]:
        """
        Analyzes an image to produce privacy-preserving metadata.
        Returns metrics like brightness, contrast, and dimensions.
        """
        try:
            with Image.open(image_path) as img:
                # Convert to RGB if needed for consistent analysis
                if img.mode != 'RGB':
                    img_analysis = img.convert('RGB')
                else:
                    img_analysis = img

                # Calculate Brightness (Perceived)
                # Standard formula: 0.299R + 0.587G + 0.114B
                stat = ImageStat.Stat(img_analysis)
                r, g, b = stat.mean
                brightness = (r * 0.299 + g * 0.587 + b * 0.114)
                
                # Calculate Contrast (Standard Deviation of pixel values)
                contrast = sum(stat.stddev) / 3

                # Simple heuristic for dominant color/tone
                brightness_desc = "Dark" if brightness < 80 else "Bright" if brightness > 170 else "Medium"
                
                # Aspect Ratio
                w, h = img.size
                aspect = w / h
                orientation = "Landscape" if aspect > 1.2 else "Portrait" if aspect < 0.8 else "Square"

                return {
                    "filename": os.path.basename(image_path),
                    "width": w,
                    "height": h,
                    "brightness_score": round(brightness, 1),
                    "contrast_score": round(contrast, 1),
                    "description": f"{brightness_desc} image, {orientation} orientation.",
                    "valid": True
                }
        except Exception as e:
            return {"valid": False, "error": str(e), "filename": os.path.basename(image_path)}

    @staticmethod
    def apply_watermark(image_path: str, watermark_path: str, output_path: str, position: str, scale: float):
        """
        Composites the watermark onto the image locally.
        """
        try:
            with Image.open(image_path) as base_img:
                with Image.open(watermark_path) as wm_img:
                    # Ensure base image has alpha channel for composition if needed, 
                    # but usually we just paste on top. converting base to RGBA is safest.
                    base_img = base_img.convert("RGBA")
                    wm_img = wm_img.convert("RGBA")

                    base_w, base_h = base_img.size
                    
                    # Calculate new watermark size based on scale (relative to image width)
                    # Scale 0.15 means 15% of image width
                    target_w = int(base_w * scale)
                    aspect_ratio = wm_img.width / wm_img.height
                    target_h = int(target_w / aspect_ratio)

                    # Resize watermark with high quality resampling
                    wm_resized = wm_img.resize((target_w, target_h), Image.Resampling.LANCZOS)

                    # Determine placement coordinates
                    padding = int(base_w * 0.02) # 2% padding
                    
                    if position == "top_left":
                        coords = (padding, padding)
                    elif position == "top_right":
                        coords = (base_w - target_w - padding, padding)
                    elif position == "bottom_left":
                        coords = (padding, base_h - target_h - padding)
                    elif position == "bottom_right":
                        coords = (base_w - target_w - padding, base_h - target_h - padding)
                    elif position == "center":
                        coords = ((base_w - target_w) // 2, (base_h - target_h) // 2)
                    else:
                        # Fallback to bottom right
                        coords = (base_w - target_w - padding, base_h - target_h - padding)

                    # Composite
                    # We use chunks of the watermark as a mask
                    base_img.paste(wm_resized, coords, wm_resized)

                    # Save result
                    # Convert back to RGB if original format doesn't support transparency (like JPEG)
                    ext = os.path.splitext(output_path)[1].lower()
                    if ext in ['.jpg', '.jpeg']:
                        base_img = base_img.convert("RGB")
                    
                    base_img.save(output_path, quality=95)
                    return True
        except Exception as e:
            print(f"Error applying watermark: {e}")
            return False
