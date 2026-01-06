# Test script to verify the new features
import requests
import json

# Test server URL (adjust as needed)
BASE_URL = "http://localhost:8000"

def test_new_features():
    print("Testing new features...")

    # Test 1: Check if auth endpoints exist
    print("\n1. Testing authentication endpoints:")
    try:
        response = requests.get(f"{BASE_URL}/auth/register")
        print(f"   Register endpoint: {response.status_code}")
    except:
        print("   Register endpoint: Not accessible")

    # Test 2: Check if personalization endpoints exist
    print("\n2. Testing personalization endpoints:")
    try:
        response = requests.get(f"{BASE_URL}/personalization/background")
        print(f"   Background endpoint: {response.status_code}")
    except:
        print("   Background endpoint: Not accessible")

    # Test 3: Check if Urdu content exists
    print("\n3. Testing Urdu content:")
    try:
        with open("docs/urdu-intro.md", "r", encoding="utf-8") as f:
            content = f.read()
            print(f"   Urdu intro file exists: {len(content)} characters")
    except FileNotFoundError:
        print("   Urdu intro file: Not found")

    try:
        with open("docs/urdu-robotics-fundamentals.md", "r", encoding="utf-8") as f:
            content = f.read()
            print(f"   Urdu robotics file exists: {len(content)} characters")
    except FileNotFoundError:
        print("   Urdu robotics file: Not found")

    # Test 4: Check if sidebar includes Urdu content
    print("\n4. Testing sidebar configuration:")
    try:
        with open("frontend/sidebar.js", "r", encoding="utf-8") as f:
            content = f.read()
            if "urdu-intro" in content and "urdu-robotics-fundamentals" in content:
                print("   Urdu content in sidebar: Yes")
            else:
                print("   Urdu content in sidebar: No")
    except FileNotFoundError:
        print("   Sidebar file: Not found")

    # Test 5: Check if AuthContext exists
    print("\n5. Testing auth context:")
    try:
        with open("src/context/AuthContext.js", "r", encoding="utf-8") as f:
            content = f.read()
            if "AuthProvider" in content:
                print("   AuthContext exists: Yes")
            else:
                print("   AuthContext exists: No")
    except FileNotFoundError:
        print("   AuthContext: Not found")

    print("\nTesting completed!")

if __name__ == "__main__":
    test_new_features()