import torch
import clip
from PIL import Image
import os
import re
import matplotlib.pyplot as plt
import numpy as np

def calculate_clip_score(model, preprocess, image_path, text, orientation):
    # Load and preprocess the image
    image = Image.open(image_path).convert("RGB")
    
    # Apply orientation if needed
    if orientation == "orientation_b":
        image = image.rotate(90)  # Rotate the image for orientation_b
        
    image_input = preprocess(image).unsqueeze(0).to(device)
    
    # Tokenize the text
    text_input = clip.tokenize([text]).to(device)
    
    # Calculate features
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_input)
    
    # Compute the cosine similarity
    cosine_similarity = torch.nn.functional.cosine_similarity(image_features, text_features)
    
    return cosine_similarity.item()

def extract_number_from_filename(filename):
    # Extract the numeric part from the filename using regex
    match = re.search(r"\d+", filename)
    if match:
        return int(match.group())
    return None  # Return None if no number is found

def display_image_grid(model_name, model, preprocess, image_folder, prompt_a, prompt_b, orientation_a, orientation_b):
    # Get list of images in the folder
    image_files = [f for f in os.listdir(image_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    # Calculate CLIP scores for each configuration
    results = []
    for image_file in image_files:
        image_path = os.path.join(image_folder, image_file)
        image_number = extract_number_from_filename(image_file)
        
        # Skip if no number found in filename
        if image_number is None:
            continue
            
        # Calculate scores for all combinations
        score_a_a = calculate_clip_score(model, preprocess, image_path, prompt_a, orientation_a)
        score_b_b = calculate_clip_score(model, preprocess, image_path, prompt_b, orientation_b)
        
        results.append({
            'image_file': image_file,
            'image_number': image_number,
            'image_path': image_path,
            f'{model_name}_{prompt_a}_{orientation_a}': score_a_a,
            f'{model_name}_{prompt_b}_{orientation_b}': score_b_b
        })
    
    # Sort the results by image number
    sorted_results = sorted(results, key=lambda x: x['image_number'])
    
    # Create a grid of images (5x8)
    rows, cols = 8, 5  # 8 rows and 5 columns for 40 images
    
    # Create a figure with appropriate size
    fig = plt.figure(figsize=(20, 32))
    
    # Add a title with the model name at the top of the figure
    fig.suptitle(f'CLIP Scores using {model_name}', fontsize=20, y=0.99)
    
    # Plot each image in the grid in sorted order (by image number)
    for i, result in enumerate(sorted_results):
        if i >= rows * cols:
            break  # Stop if we've filled the grid
            
        # Load the image
        img = Image.open(result['image_path']).convert('RGB')
        
        # Add a subplot
        plt.subplot(rows, cols, i + 1)
        
        # Display the image
        plt.imshow(img)
        
        # Set the title with image number and scores
        plt.title(f"#{result['image_number']}\n"
                  f"A1: {result[f'{model_name}_{prompt_a}_{orientation_a}']:.2f} "
                  f"B2: {result[f'{model_name}_{prompt_b}_{orientation_b}']:.2f}",
                  fontsize=10)
        
        # Remove axis ticks
        plt.axis('off')
    
    # Adjust layout and save
    plt.tight_layout(rect=[0, 0, 1, 0.98])  # Make room for the title
    plt.savefig(f"visuals/clip_score_grid_{model_name.replace("/", "")}.png", dpi=300)
    
    return sorted_results

def plot_clip_scores_over_time(vit_b_results, vit_l_results, prompt_a, prompt_b, orientation_a, orientation_b):
    """Plot CLIP scores over time (image numbers) with 4 lines for different configurations"""
    plt.figure(figsize=(12, 8))
    
    # Extract data for plotting
    image_numbers = [result['image_number'] for result in vit_b_results]
    
    # Plot data for ViT-B/32
    plt.plot(image_numbers, 
             [result[f'ViT-B/32_{prompt_a}_{orientation_a}'] for result in vit_b_results], 
             'b-', label=f'ViT-B/32, "{prompt_a}", {orientation_a}')
    
    plt.plot(image_numbers, 
             [result[f'ViT-B/32_{prompt_b}_{orientation_b}'] for result in vit_b_results], 
             'b--', label=f'ViT-B/32, "{prompt_b}", {orientation_b}')
    
    # Plot data for ViT-L/14
    plt.plot(image_numbers, 
             [result[f'ViT-L/14_{prompt_a}_{orientation_a}'] for result in vit_l_results], 
             'r-', label=f'ViT-L/14, "{prompt_a}", {orientation_a}')
    
    plt.plot(image_numbers, 
             [result[f'ViT-L/14_{prompt_b}_{orientation_b}'] for result in vit_l_results], 
             'r--', label=f'ViT-L/14, "{prompt_b}", {orientation_b}')
    
    # Add labels and title
    plt.xlabel('Image Number')
    plt.ylabel('CLIP Score')
    plt.title('CLIP Scores Comparison Across Models, Prompts, and Orientations')
    plt.legend()
    plt.grid(True)
    
    # Save the plot
    plt.savefig(f"visuals/clip_scores_comparison.png", dpi=300)
    plt.show()

def main(image_folder, prompt_a, prompt_b, orientation_a="orientation_a", orientation_b="orientation_b"):
    global device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create visuals directory if it doesn't exist
    os.makedirs("visuals", exist_ok=True)
    
    # Load the ViT-B/32 model
    print("Loading ViT-B/32 model...")
    model_b, preprocess_b = clip.load("ViT-B/32", device=device)
    
    # Run analysis with ViT-B/32
    print(f"Processing images with ViT-B/32 for prompts: '{prompt_a}' and '{prompt_b}'")
    vit_b_results = display_image_grid("ViT-B/32", model_b, preprocess_b, 
                                      image_folder, prompt_a, prompt_b, 
                                      orientation_a, orientation_b)
    
    # Load the ViT-L/14 model
    print("Loading ViT-L/14 model...")
    model_l, preprocess_l = clip.load("ViT-L/14", device=device)
    
    # Run analysis with ViT-L/14
    print(f"Processing images with ViT-L/14 for prompts: '{prompt_a}' and '{prompt_b}'")
    vit_l_results = display_image_grid("ViT-L/14", model_l, preprocess_l, 
                                      image_folder, prompt_a, prompt_b, 
                                      orientation_a, orientation_b)
    
    # Plot the scores over time
    print("Generating comparison plot...")
    plot_clip_scores_over_time(vit_b_results, vit_l_results, 
                             prompt_a, prompt_b, orientation_a, orientation_b)
    
    # Print detailed results
    print("\nDetailed CLIP scores (sorted by image number):")
    for i, (b_result, l_result) in enumerate(zip(vit_b_results, vit_l_results)):
        print(f"\nImage #{b_result['image_number']} ({b_result['image_file']}):")
        print(f"  ViT-B/32, '{prompt_a}', {orientation_a}: {b_result[f'ViT-B/32_{prompt_a}_{orientation_a}']:.4f}")
        print(f"  ViT-B/32, '{prompt_b}', {orientation_b}: {b_result[f'ViT-B/32_{prompt_b}_{orientation_b}']:.4f}")
        print(f"  ViT-L/14, '{prompt_a}', {orientation_a}: {l_result[f'ViT-L/14_{prompt_a}_{orientation_a}']:.4f}")
        print(f"  ViT-L/14, '{prompt_b}', {orientation_b}: {l_result[f'ViT-L/14_{prompt_b}_{orientation_b}']:.4f}")

if __name__ == "__main__":
    # Specify the folder containing images
    image_folder = "outputs/sd3.5_medium/90/a_painting_of_mountaa_painting_of_deep_s_s40_cfg4.0_2025-02-27T16-03-31"
    
    # Define prompts and orientations
    prompt_a = "a painting of mountain climbers"
    prompt_b = "a painting of deep sea divers"
    orientation_a = "orientation_a"  # No rotation
    orientation_b = "orientation_b"  # 90-degree rotation
    
    main(image_folder, prompt_a, prompt_b, orientation_a, orientation_b)