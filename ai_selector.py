import os
import requests
import json
import random
from typing import Optional, Dict, List, Any

class AISelector:
    """
    Manages communication with OpenRouter.ai and Groq to select watermarks.
    Enforces the use of free models only.
    """

    OPENROUTER_URL = "https://openrouter.ai/api/v1"
    GROQ_URL = "https://api.groq.com/openai/v1"
    
    def __init__(self, openrouter_key: Optional[str] = None, groq_key: Optional[str] = None):
        self.openrouter_key = openrouter_key
        self.groq_key = groq_key
        
        # Headers for OpenRouter
        self.or_headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "HTTP-Referer": "https://github.com/ozanhasdemir/SmartMarker",
            "X-Title": "SmartMarker",
        }
        
        # Headers for Groq
        self.groq_headers = {
            "Authorization": f"Bearer {groq_key}",
            "Content-Type": "application/json"
        }
        
        self.selected_model = None
        self.provider = None # 'groq' or 'openrouter'

    def get_free_model(self, exclude: List[str] = []) -> Optional[str]:
        """
        Selects a model. Prioritizes Groq if available, then OpenRouter free models.
        """
        # 1. Try Groq First (if key exists and not explicitly excluded/failed)
        if self.groq_key and 'groq' not in exclude:
            self.provider = 'groq'
            return "llama3-70b-8192" 

        # 2. Fallback to OpenRouter
        self.provider = 'openrouter'
        
        # If we have a selected model and it's not excluded, keep using it
        if self.selected_model and self.selected_model not in exclude:
            return self.selected_model

        if not self.openrouter_key:
            return None

        try:
            response = requests.get(f"{self.OPENROUTER_URL}/models", headers=self.or_headers, timeout=10)
            if response.status_code != 200:
                print(f"Error fetching models: {response.text}")
                return None

            data = response.json()
            models = data.get('data', [])

            # Filter for strictly free models
            free_models = [
                m for m in models 
                if float(m.get('pricing', {}).get('prompt', -1)) == 0 
                and float(m.get('pricing', {}).get('completion', -1)) == 0
            ]
            
            # Filter out excluded models
            valid_models = [m for m in free_models if m['id'] not in exclude]

            if not valid_models:
                print("No suitable free models found on OpenRouter.")
                return None
            
            # Prefer known capable models
            preferred_keywords = ["gemini", "llama", "mistral"]
            for keyword in preferred_keywords:
                for model in valid_models:
                    if keyword in model['id'].lower():
                        self.selected_model = model['id']
                        return model['id']

            self.selected_model = valid_models[0]['id']
            return self.selected_model

        except Exception as e:
            print(f"Exception during model discovery: {e}")
            return None

    def decide_watermark(self, image_meta: Dict[str, Any], available_watermarks: List[str]) -> Dict[str, Any]:
        """
        Sends image metadata to the AI. Supports Groq and OpenRouter.
        """
        max_retries = 3
        excluded_models = []
        
        for attempt in range(max_retries):
            model = self.get_free_model(exclude=excluded_models)
            if not model:
               break # Go to fallback

            prompt = self._construct_prompt(image_meta, available_watermarks)
            
            # Update headers/url based on provider
            if self.provider == 'groq':
                url = f"{self.GROQ_URL}/chat/completions"
                headers = self.groq_headers
            else:
                url = f"{self.OPENROUTER_URL}/chat/completions"
                headers = self.or_headers

            try:
                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "You are a graphic design AI assistant. Your output must be valid strict JSON only. Do not include markdown."},
                        {"role": "user", "content": prompt}
                    ],
                    "response_format": {"type": "json_object"}
                }
                
                print(f"        (Attempt {attempt+1}/{max_retries} using {self.provider}: {model})...")

                response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=20)

                if response.status_code == 429:
                    print(f"        - Rate limited on {model}. Switching...")
                    excluded_models.append(model)
                    if self.provider == 'groq': 
                        excluded_models.append('groq') # Skip groq entirely if rate limited
                    self.selected_model = None
                    continue
                
                if response.status_code != 200:
                    print(f"        - API Error: {response.text}")
                    excluded_models.append(model) # Try next model
                    continue

                result = response.json()
                content = result['choices'][0]['message']['content']
                content = content.replace("```json", "").replace("```", "").strip()
                
                decision = json.loads(content)
                
                if decision.get("watermark") not in available_watermarks:
                    decision["watermark"] = available_watermarks[0]
                
                valid_positions = ["top_left", "top_right", "bottom_left", "bottom_right", "center"]
                if decision.get("position") not in valid_positions:
                    decision["position"] = "bottom_right"

                decision["model_used"] = f"{self.provider}/{model}"
                return decision

            except Exception as e:
                print(f"        - Error: {e}")
                excluded_models.append(model)
                continue
        
        print("        - All AI attempts failed. Falling back to local heuristic.")
        return self._heuristic_fallback(image_meta, available_watermarks)

    def _heuristic_fallback(self, meta: Dict[str, Any], watermarks: List[str]) -> Dict[str, Any]:
        """
        Deterministic fallback when AI is unavailable.
        Uses brightness to pick a contrasting watermark if possible.
        """
        # 1. Select Watermark
        selected_wm = watermarks[0]
        
        # specific logic: if we have "white" or "black" in filenames, pick based on brightness
        is_bright = meta.get('brightness_score', 128) > 128
        
        if is_bright:
            # Prefer dark watermark
            for wm in watermarks:
                if "black" in wm.lower() or "dark" in wm.lower():
                    selected_wm = wm
                    break
        else:
            # Prefer light watermark
            for wm in watermarks:
                if "white" in wm.lower() or "light" in wm.lower():
                    selected_wm = wm
                    break
                    
        return {
            "watermark": selected_wm,
            "position": "bottom_right", # Safe default
            "scale": 0.15,
            "model_used": "local_heuristic (fallback)"
        }

    def _construct_prompt(self, meta: Dict[str, Any], watermarks: List[str]) -> str:
        return f"""
        I have an image with the following attributes:
        - Filename: {meta['filename']}
        - Description: {meta['description']}
        - Brightness Score: {meta['brightness_score']} (0=Black, 255=White)
        - Contrast Score: {meta['contrast_score']} (Low=Flat, High=Vibrant)
        
        Available watermarks: {json.dumps(watermarks)}
        
        Task:
        1. Select the best watermark file from the list (e.g. if image is dark, pick a light watermark).
        2. Choose the best position (top_left, top_right, bottom_left, bottom_right, center) to avoid obscuring the main subject (usually center) and to be visible.
        3. Choose a scale between 0.10 and 0.20.

        Return strictly valid JSON:
        {{
            "watermark": "selected_filename.png",
            "position": "selected_position",
            "scale": 0.15
        }}
        """
