#!/usr/bin/env python3
"""
Simple test to verify environment variables are loaded correctly
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv('.env.local')
print("Environment variables from .env.local:")
print(f"OPENAI_API_KEY: {os.getenv('OPENAI_API_KEY', 'NOT FOUND')}")
print(f"QDRANT_URL: {os.getenv('QDRANT_URL', 'NOT FOUND')}")
print(f"QDRANT_API_KEY: {os.getenv('QDRANT_API_KEY', 'NOT FOUND')}")
print(f"QDRANT_COLLECTION: {os.getenv('QDRANT_COLLECTION', 'NOT FOUND')}")

# Also check all environment variables that might contain API keys
print("\nAll environment variables containing 'API' or 'KEY':")
for key, value in os.environ.items():
    if 'API' in key.upper() or 'KEY' in key.upper():
        print(f"{key}: {value[:20]}{'...' if len(str(value)) > 20 else ''}")