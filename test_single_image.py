#!/usr/bin/env python3
"""
Test a single multimodal model with one image using OpenRouter API.

Usage:
    python test_single_image.py --image path/to/image.jpg --model google/gemini-2.0-flash-exp:free
"""

import requests
import json
import base64
import argparse
from pathlib import Path
from dotenv import load_dotenv
import os
from datetime import datetime

load_dotenv()

def encode_image_to_base64(image_path):
    """Convert image file to base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def get_mime_type(image_path):
    """Detect MIME type from file extension."""
    extension = Path(image_path).suffix.lower()
    mime_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
        '.bmp': 'image/bmp'
    }
    return mime_types.get(extension, 'image/jpeg')

def test_model_with_image(
    image_path, 
    prompt, 
    model="google/gemini-2.0-flash-exp:free",
    system_prompt=None,
    max_tokens=1000,
    temperature=0.7
):
    """
    Send image + prompt to OpenRouter model and get response.
    
    Args:
        image_path: Path to image file
        prompt: Text prompt/question about the image
        model: Model identifier on OpenRouter
        system_prompt: Optional system instruction
        max_tokens: Maximum response length
        temperature: Sampling temperature
        
    Returns:
        dict: API response
    """
    api_key = os.getenv('OPENROUTER_API_KEY')
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in .env file")
    
    # Encode image
    base64_image = encode_image_to_base64(image_path)
    mime_type = get_mime_type(image_path)
    
    # Build messages
    messages = []
    
    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })
    
    # Add user message with text + image
    messages.append({
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": prompt
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{base64_image}"
                }
            }
        ]
    })
    
    # Make API request
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens
            },
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    
    except requests.exceptions.RequestException as e:
        return {"error": str(e)}

def save_result(result, output_path):
    """Save result to JSON file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\n✅ Result saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Test multimodal model with single image")
    parser.add_argument('--image', required=True, help='Path to image file')
    parser.add_argument('--model', default='google/gemini-2.0-flash-exp:free', 
                       help='Model ID on OpenRouter')
    parser.add_argument('--prompt', default=None, 
                       help='Custom prompt (default: virtual try-on analysis)')
    parser.add_argument('--system-prompt', default=None, 
                       help='System prompt for context')
    parser.add_argument('--output', default=None, 
                       help='Output JSON file path')
    parser.add_argument('--max-tokens', type=int, default=1000)
    parser.add_argument('--temperature', type=float, default=0.7)
    
    args = parser.parse_args()
    
    # Default prompts for virtual try-on evaluation
    if args.system_prompt is None:
        args.system_prompt = """You are an expert fashion AI analyzing virtual try-on images. 
Provide detailed, accurate descriptions focusing on:
- Garment type, color, and style
- Fit and alignment on the body
- Fabric texture and quality indicators
- Any visible artifacts or rendering issues
Be concise but thorough."""
    
    if args.prompt is None:
        args.prompt = """Analyze this virtual try-on image in detail:

1. Garment Description: What type of clothing is shown? Describe the color, style, and any distinctive features.
2. Fit Assessment: How well does the garment fit on the body? Is it properly aligned?
3. Quality Check: Are there any visible artifacts, rendering issues, or inconsistencies?
4. Overall Rating: On a scale of 1-10, rate the quality of this virtual try-on, and explain your rating.

Be specific and objective in your analysis."""
    
    # Check image exists
    if not os.path.exists(args.image):
        print(f"❌ Error: Image file not found: {args.image}")
        return
    
    print("="*60)
    print("TESTING MULTIMODAL MODEL WITH IMAGE")
    print("="*60)
    print(f"📁 Image: {args.image}")
    print(f"🤖 Model: {args.model}")
    print(f"💬 Prompt: {args.prompt[:100]}...")
    print("="*60)
    print("\n⏳ Sending request to OpenRouter...\n")
    
    # Call API
    result = test_model_with_image(
        image_path=args.image,
        prompt=args.prompt,
        model=args.model,
        system_prompt=args.system_prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature
    )
    
    # Display results
    print("="*60)
    if 'error' in result:
        print("❌ ERROR:")
        print(result['error'])
    elif 'choices' in result and len(result['choices']) > 0:
        response_text = result['choices'][0]['message']['content']
        print("✅ MODEL RESPONSE:")
        print("-"*60)
        print(response_text)
        print("-"*60)
        
        if 'usage' in result:
            usage = result['usage']
            print(f"\n📊 Token Usage:")
            print(f"   Prompt: {usage.get('prompt_tokens', 'N/A')}")
            print(f"   Completion: {usage.get('completion_tokens', 'N/A')}")
            print(f"   Total: {usage.get('total_tokens', 'N/A')}")
    else:
        print("⚠️  Unexpected response format:")
        print(json.dumps(result, indent=2))
    
    print("="*60)
    
    # Save result
    if args.output:
        output_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"results/test_{timestamp}.json"
    
    save_result(result, output_path)

if __name__ == "__main__":
    main()
