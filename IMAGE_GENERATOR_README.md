# Humanoid Robotics Image Generator

This script generates 9 images representing different chapters about humanoid robotics using OpenAI's DALL-E API.

## Prerequisites

1. Python 3.7 or higher
2. An OpenAI API key

## Setup

1. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Set your OpenAI API key as an environment variable:
   - On Linux/macOS:
     ```
     export OPENAI_API_KEY='your-api-key'
     ```
   - On Windows:
     ```
     set OPENAI_API_KEY=your-api-key
     ```

## Usage

Run the script to generate all 9 images:
```
python generate_images.py
```

The generated images will be saved in the `generated_images/` directory as:
- `chapter1.png` - Humanoid robot in futuristic research lab
- `chapter2.png` - Humanoid robot demonstrating locomotion
- `chapter3.png` - Humanoid robot interacting with humans
- `chapter4.png` - Humanoid robot assembling parts
- `chapter5.png` - Humanoid robot performing AI learning tasks
- `chapter6.png` - Humanoid robot showing sensory perception
- `chapter7.png` - Humanoid robot demonstrating speech and communication
- `chapter8.png` - Humanoid robot performing complex problem solving
- `chapter9.png` - Humanoid robot in final testing

## Notes

- Each image will be 1024x1024 pixels in PNG format
- The script includes error handling for API issues and network problems
- There's a 1-second delay between image requests to avoid rate limiting
- Make sure you have sufficient credits in your OpenAI account to generate all images