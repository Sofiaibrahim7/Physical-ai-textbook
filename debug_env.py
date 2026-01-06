#!/usr/bin/env python3
"""
Debug script to trace where environment variables are coming from
"""

import os
from dotenv import dotenv_values

print("=== System Environment Variables ===")
print(f"OPENAI_API_KEY from os.environ: {os.environ.get('OPENAI_API_KEY', 'NOT FOUND')}")
print(f"GOOGLE_API_KEY from os.environ: {os.environ.get('GOOGLE_API_KEY', 'NOT FOUND')}")

print("\n=== .env.local file variables ===")
env_local_vars = dotenv_values(".env.local")
print(f"OPENAI_API_KEY from .env.local: {env_local_vars.get('OPENAI_API_KEY', 'NOT FOUND')}")

print("\n=== .env file variables ===")
env_vars = dotenv_values(".env")
print(f"OPENAI_API_KEY from .env: {env_vars.get('OPENAI_API_KEY', 'NOT FOUND')}")

print("\n=== .env.example file variables ===")
env_example_vars = dotenv_values(".env.example")
print(f"OPENAI_API_KEY from .env.example: {env_example_vars.get('OPENAI_API_KEY', 'NOT FOUND')}")

print("\n=== .envlocal file variables ===")
envlocal_vars = dotenv_values(".envlocal")
print(f"OPENAI_API_KEY from .envlocal: {envlocal_vars.get('OPENAI_API_KEY', 'NOT FOUND')}")

print("\n=== All environment variables with 'API' or 'KEY' ===")
for key, value in os.environ.items():
    if 'API' in key.upper() or 'KEY' in key.upper():
        print(f"{key}: {value}")