import os
import openai
import requests
from pathlib import Path
import time
import sys

def check_api_key():
    """Check if the OpenAI API key is set in environment variables"""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY environment variable is not set.")
        print("Please set your OpenAI API key using: export OPENAI_API_KEY='your-api-key'")
        print("Or on Windows: set OPENAI_API_KEY=your-api-key")
        sys.exit(1)
    return api_key

# Configuration
API_KEY = check_api_key()
openai.api_key = API_KEY

# Define the image generation parameters
images_config = [
    {
        "chapter": 1,
        "prompt": "Humanoid robot standing in a futuristic research lab, surrounded by holographic AI interfaces, learning environment, ultra-realistic, detailed, cinematic lighting.",
        "filename": "chapter1.png"
    },
    {
        "chapter": 2,
        "prompt": "Humanoid robot demonstrating locomotion on uneven terrain, sensors and motors visible, realistic physics, high detail.",
        "filename": "chapter2.png"
    },
    {
        "chapter": 3,
        "prompt": "Humanoid robot interacting with humans, gestures and expressions, classroom or office environment, photorealistic style.",
        "filename": "chapter3.png"
    },
    {
        "chapter": 4,
        "prompt": "Humanoid robot assembling small robotic parts on a workbench, precision tools, highly detailed mechanical components.",
        "filename": "chapter4.png"
    },
    {
        "chapter": 5,
        "prompt": "Humanoid robot performing AI learning tasks on holographic screens, data streams around, futuristic, high-tech lab.",
        "filename": "chapter5.png"
    },
    {
        "chapter": 6,
        "prompt": "Humanoid robot showing sensory perception, with visible cameras, infrared sensors, and LIDAR scanning, realistic robotics.",
        "filename": "chapter6.png"
    },
    {
        "chapter": 7,
        "prompt": "Humanoid robot demonstrating speech and communication abilities, talking to human avatars, expressive face, cinematic lighting.",
        "filename": "chapter7.png"
    },
    {
        "chapter": 8,
        "prompt": "Humanoid robot performing complex problem solving with mechanical parts and computers around, futuristic lab, detailed, ultra-realistic.",
        "filename": "chapter8.png"
    },
    {
        "chapter": 9,
        "prompt": "Humanoid robot in final testing, interacting with environment, combining all previous skills, high-tech lab, photorealistic, cinematic style.",
        "filename": "chapter9.png"
    }
]

def generate_image(prompt, filename):
    """
    Generate an image using OpenAI's DALL-E API
    """
    try:
        print(f"Generating image for: {filename}")
        print(f"Prompt: {prompt}")

        response = openai.Image.create(
            prompt=prompt,
            n=1,  # Number of images to generate
            size="1024x1024",  # Size of the generated image
            response_format="url"  # Return URL to the generated image
        )

        # Get the URL of the generated image
        image_url = response['data'][0]['url']

        # Download the image from the URL
        image_response = requests.get(image_url)
        image_response.raise_for_status()

        # Save the image to a file
        with open(filename, 'wb') as f:
            f.write(image_response.content)

        print(f"Successfully saved image to {filename}")
        return True

    except openai.error.OpenAIError as e:
        print(f"OpenAI API error: {str(e)}")
        return False
    except requests.exceptions.RequestException as e:
        print(f"Error downloading image: {str(e)}")
        return False
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        return False

def main():
    """
    Main function to generate all images
    """
    print("Starting image generation process...")

    # Create output directory if it doesn't exist
    output_dir = Path("generated_images")
    output_dir.mkdir(exist_ok=True)

    successful_generations = 0
    total_images = len(images_config)

    for config in images_config:
        filename = output_dir / config["filename"]

        # Generate the image
        success = generate_image(config["prompt"], filename)

        if success:
            successful_generations += 1
            # Add a small delay to avoid rate limiting
            time.sleep(1)
        else:
            print(f"Failed to generate image for {config['filename']}")

        print("-" * 50)

    print(f"Image generation complete! Successfully generated {successful_generations}/{total_images} images.")

if __name__ == "__main__":
    main()