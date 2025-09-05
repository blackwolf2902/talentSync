# test_gemini.py (create this in your project root)
import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_gemini():
    api_key = os.getenv('GEMINI_API_KEY')
    print(f"API Key exists: {bool(api_key)}")
    print(f"API Key length: {len(api_key) if api_key else 0}")
    
    if not api_key:
        print("❌ No API key found!")
        return
    
    try:
        genai.configure(api_key=api_key)
        print("✅ API configured successfully")
        
        # List available models
        print("Available models:")
        for model in genai.list_models():
            if "generateContent" in model.supported_generation_methods:
                print(f"  - {model.name}")
        
        # Test with gemini-pro
        model = genai.GenerativeModel('gemini-2.0-flash')
        response = model.generate_content("Hello, this is a test!")
        print(f"✅ Test response: {response.text[:100]}...")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_gemini()