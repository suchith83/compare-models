#!/usr/bin/env python3
"""
Vision Model Comparison Script
Compare multiple vision models on the same image and generate a detailed comparison report.
"""

import os
import time
import json
from datetime import datetime
from typing import Dict, List, Any
import base64
from pathlib import Path

# Supported vision model providers
SUPPORTED_MODELS = {
    "openai": ["gpt-4-vision-preview", "gpt-4o", "gpt-4o-mini"],
    "anthropic": ["claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"],
    "google": ["gemini-pro-vision", "gemini-1.5-pro", "gemini-1.5-flash"],
}


class VisionModelComparator:
    """Compare multiple vision models on the same image."""
    
    def __init__(self, image_path: str, prompt: str):
        """
        Initialize the comparator.
        
        Args:
            image_path: Path to the image file to analyze
            prompt: The prompt/question to ask all models
        """
        self.image_path = image_path
        self.prompt = prompt
        self.results = []
        
        # Validate image exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
    
    def _encode_image(self) -> str:
        """Encode image to base64 string."""
        with open(self.image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def _call_openai_model(self, model_name: str) -> Dict[str, Any]:
        """Call OpenAI vision model."""
        try:
            import openai
            
            client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            
            base64_image = self._encode_image()
            
            start_time = time.time()
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{base64_image}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1000
            )
            elapsed_time = time.time() - start_time
            
            return {
                "provider": "OpenAI",
                "model": model_name,
                "response": response.choices[0].message.content,
                "response_time": elapsed_time,
                "tokens_used": response.usage.total_tokens,
                "success": True,
                "error": None
            }
        except Exception as e:
            return {
                "provider": "OpenAI",
                "model": model_name,
                "response": None,
                "response_time": None,
                "tokens_used": None,
                "success": False,
                "error": str(e)
            }
    
    def _call_anthropic_model(self, model_name: str) -> Dict[str, Any]:
        """Call Anthropic Claude vision model."""
        try:
            import anthropic
            
            client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
            
            base64_image = self._encode_image()
            image_ext = Path(self.image_path).suffix.lower().replace('.', '')
            media_type = f"image/{image_ext}" if image_ext in ['jpeg', 'jpg', 'png', 'gif', 'webp'] else "image/jpeg"
            
            start_time = time.time()
            response = client.messages.create(
                model=model_name,
                max_tokens=1000,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": base64_image,
                                },
                            },
                            {
                                "type": "text",
                                "text": self.prompt
                            }
                        ],
                    }
                ],
            )
            elapsed_time = time.time() - start_time
            
            return {
                "provider": "Anthropic",
                "model": model_name,
                "response": response.content[0].text,
                "response_time": elapsed_time,
                "tokens_used": response.usage.input_tokens + response.usage.output_tokens,
                "success": True,
                "error": None
            }
        except Exception as e:
            return {
                "provider": "Anthropic",
                "model": model_name,
                "response": None,
                "response_time": None,
                "tokens_used": None,
                "success": False,
                "error": str(e)
            }
    
    def _call_google_model(self, model_name: str) -> Dict[str, Any]:
        """Call Google Gemini vision model."""
        try:
            import google.generativeai as genai
            
            genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
            
            model = genai.GenerativeModel(model_name)
            
            # Read image
            with open(self.image_path, 'rb') as f:
                image_data = f.read()
            
            start_time = time.time()
            response = model.generate_content([self.prompt, {"mime_type": "image/jpeg", "data": image_data}])
            elapsed_time = time.time() - start_time
            
            return {
                "provider": "Google",
                "model": model_name,
                "response": response.text,
                "response_time": elapsed_time,
                "tokens_used": None,  # Gemini doesn't always provide token counts
                "success": True,
                "error": None
            }
        except Exception as e:
            return {
                "provider": "Google",
                "model": model_name,
                "response": None,
                "response_time": None,
                "tokens_used": None,
                "success": False,
                "error": str(e)
            }
    
    def compare_models(self, models_to_test: List[str] = None) -> List[Dict[str, Any]]:
        """
        Compare specified models or all available models.
        
        Args:
            models_to_test: List of model names to test. If None, tests all supported models.
        
        Returns:
            List of result dictionaries
        """
        if models_to_test is None:
            # Test all models
            models_to_test = []
            for provider, models in SUPPORTED_MODELS.items():
                models_to_test.extend(models)
        
        print(f"\n{'='*80}")
        print(f"Vision Model Comparison Report")
        print(f"{'='*80}")
        print(f"Image: {self.image_path}")
        print(f"Prompt: {self.prompt}")
        print(f"Testing {len(models_to_test)} models...")
        print(f"{'='*80}\n")
        
        for model_name in models_to_test:
            print(f"Testing {model_name}...", end=" ")
            
            # Determine provider
            provider = None
            for prov, models in SUPPORTED_MODELS.items():
                if model_name in models:
                    provider = prov
                    break
            
            if provider is None:
                print(f"❌ Unknown model")
                continue
            
            # Call appropriate model
            if provider == "openai":
                result = self._call_openai_model(model_name)
            elif provider == "anthropic":
                result = self._call_anthropic_model(model_name)
            elif provider == "google":
                result = self._call_google_model(model_name)
            else:
                continue
            
            self.results.append(result)
            
            if result["success"]:
                print(f"✓ ({result['response_time']:.2f}s)")
            else:
                print(f"❌ Error: {result['error']}")
        
        return self.results
    
    def generate_report(self, output_format: str = "text") -> str:
        """
        Generate a comparison report.
        
        Args:
            output_format: Format of the report ('text', 'json', or 'markdown')
        
        Returns:
            Formatted report string
        """
        if not self.results:
            return "No results to report. Run compare_models() first."
        
        if output_format == "json":
            return json.dumps({
                "timestamp": datetime.now().isoformat(),
                "image": self.image_path,
                "prompt": self.prompt,
                "results": self.results
            }, indent=2)
        
        elif output_format == "markdown":
            report = f"# Vision Model Comparison Report\n\n"
            report += f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            report += f"**Image:** `{self.image_path}`\n\n"
            report += f"**Prompt:** {self.prompt}\n\n"
            report += f"## Results\n\n"
            
            for result in self.results:
                report += f"### {result['provider']} - {result['model']}\n\n"
                if result['success']:
                    report += f"- **Response Time:** {result['response_time']:.2f}s\n"
                    if result['tokens_used']:
                        report += f"- **Tokens Used:** {result['tokens_used']}\n"
                    report += f"\n**Response:**\n\n{result['response']}\n\n"
                    report += "---\n\n"
                else:
                    report += f"**Error:** {result['error']}\n\n---\n\n"
            
            return report
        
        else:  # text format
            report = f"\n{'='*80}\n"
            report += f"VISION MODEL COMPARISON REPORT\n"
            report += f"{'='*80}\n"
            report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            report += f"Image: {self.image_path}\n"
            report += f"Prompt: {self.prompt}\n"
            report += f"{'='*80}\n\n"
            
            successful = [r for r in self.results if r['success']]
            failed = [r for r in self.results if not r['success']]
            
            report += f"Summary: {len(successful)} successful, {len(failed)} failed\n\n"
            
            if successful:
                avg_time = sum(r['response_time'] for r in successful) / len(successful)
                report += f"Average Response Time: {avg_time:.2f}s\n\n"
            
            for result in self.results:
                report += f"{'-'*80}\n"
                report += f"Provider: {result['provider']}\n"
                report += f"Model: {result['model']}\n"
                
                if result['success']:
                    report += f"Status: ✓ Success\n"
                    report += f"Response Time: {result['response_time']:.2f}s\n"
                    if result['tokens_used']:
                        report += f"Tokens Used: {result['tokens_used']}\n"
                    report += f"\nResponse:\n{result['response']}\n"
                else:
                    report += f"Status: ✗ Failed\n"
                    report += f"Error: {result['error']}\n"
                
                report += f"\n"
            
            report += f"{'='*80}\n"
            return report
    
    def save_report(self, filename: str, output_format: str = "text"):
        """Save the comparison report to a file."""
        report = self.generate_report(output_format)
        with open(filename, 'w') as f:
            f.write(report)
        print(f"\nReport saved to: {filename}")


def main():
    """Main function to run the comparison."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Compare multiple vision models on the same image")
    parser.add_argument("image", help="Path to the image file")
    parser.add_argument("prompt", help="Prompt/question to ask the models")
    parser.add_argument("--models", nargs="+", help="Specific models to test (default: all)")
    parser.add_argument("--format", choices=["text", "json", "markdown"], default="text",
                        help="Output format for the report")
    parser.add_argument("--output", help="Save report to file")
    
    args = parser.parse_args()
    
    # Create comparator
    comparator = VisionModelComparator(args.image, args.prompt)
    
    # Run comparison
    comparator.compare_models(args.models)
    
    # Generate and display report
    report = comparator.generate_report(args.format)
    print(report)
    
    # Save report if requested
    if args.output:
        comparator.save_report(args.output, args.format)


if __name__ == "__main__":
    main()
