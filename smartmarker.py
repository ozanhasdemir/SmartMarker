import os
import argparse
import sys
import time
from dotenv import load_dotenv
from image_utils import ImageAnalyzer
from ai_selector import AISelector

def main():
    # Load Environment Variables
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")

    # CLI Argument Parsing
    parser = argparse.ArgumentParser(description="SmartMarker: AI-Powered Image Watermarker")
    parser.add_argument("--images", required=True, help="Path to input images folder")
    parser.add_argument("--watermarks", required=True, help="Path to watermarks folder")
    parser.add_argument("--output", required=True, help="Path to output folder")
    
    args = parser.parse_args()
    
    # Validation
    if not api_key:
        print("Error: OPENROUTER_API_KEY not found in .env file.")
        print("Please copy .env.example to .env and add your key.")
        sys.exit(1)

    if not os.path.isdir(args.images):
        print(f"Error: Images directory '{args.images}' does not exist.")
        sys.exit(1)
        
    if not os.path.isdir(args.watermarks):
        print(f"Error: Watermarks directory '{args.watermarks}' does not exist.")
        sys.exit(1)
        
    if not os.path.exists(args.output):
        os.makedirs(args.output)

    # Initialize Components
    groq_key = os.getenv("GROQ_API_KEY")
    selector = AISelector(openrouter_key=api_key, groq_key=groq_key)
    
    # Discovery
    image_files = [f for f in os.listdir(args.images) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))]
    watermark_files = [f for f in os.listdir(args.watermarks) if f.lower().endswith(('.png'))]
    
    if not image_files:
        print("No valid images found in input directory.")
        sys.exit(0)
        
    if not watermark_files:
        print("No PNG watermarks found in watermarks directory.")
        sys.exit(1)

    print(f"Found {len(image_files)} images and {len(watermark_files)} watermarks.")
    print("Initializing AI (finding free models)...")
    
    # Pre-check AI availability
    model_id = selector.get_free_model()
    if not model_id:
        print("CRITICAL ERROR: No free AI models found on OpenRouter. Cannot proceed.")
        sys.exit(1)
    print(f"Using Free Model: {model_id}")

    # Processing Loop
    processed_count = 0
    errors_count = 0

    for idx, img_file in enumerate(image_files):
        print(f"\n[{idx+1}/{len(image_files)}] Processing {img_file}...")
        
        input_path = os.path.join(args.images, img_file)
        
        # 1. Local Analysis
        print("  - Analyzing image locally...")
        meta = ImageAnalyzer.analyze(input_path)
        if not meta["valid"]:
            print(f"  - Failed to analyze: {meta.get('error')}")
            errors_count += 1
            continue
            
        print(f"    (Brightness: {meta['brightness_score']}, Contrast: {meta['contrast_score']})")

        # 2. AI Decision
        print("  - Consulting AI for watermark placement...")
        decision = selector.decide_watermark(meta, watermark_files)
        
        if "error" in decision:
            print(f"  - AI Error: {decision['error']}")
            # Fallback strategy could go here, but per requirements we strictly log failures or retry.
            # We'll skip for now to maintain "AI-Driven" integrity, or user can implement fallback.
            errors_count += 1
            continue
            
        wm_file = decision['watermark']
        pos = decision['position']
        scale = decision['scale']
        
        print(f"    -> Selected: {wm_file} at {pos} (scale: {scale})")

        # 3. Apply Watermark
        output_path = os.path.join(args.output, img_file)
        wm_path = os.path.join(args.watermarks, wm_file)
        
        print("  - Applying watermark...")
        success = ImageAnalyzer.apply_watermark(input_path, wm_path, output_path, pos, scale)
        
        if success:
            print(f"  - Saved to {output_path}")
            processed_count += 1
        else:
            print("  - Failed to save image.")
            errors_count += 1
            
        # Rate limiting courtesy for free models
        time.sleep(1)

    print(f"\nDone! Processed: {processed_count}, Errors: {errors_count}")

if __name__ == "__main__":
    main()
