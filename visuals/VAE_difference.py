from PIL import Image, ImageChops
import matplotlib.pyplot as plt

def subtract_images(image1_path, image2_path):
    # Open the images
    img1 = Image.open(image1_path).convert("RGB")
    img2 = Image.open(image2_path).convert("RGB")

    img2 = img2.transpose(Image.FLIP_LEFT_RIGHT)
    img2 = img2.transpose(Image.FLIP_TOP_BOTTOM)
    
    # Compute the difference
    diff = ImageChops.difference(img1, img2)
    
    # Plot the images side by side
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img1)
    axes[0].set_title("Original")
    axes[0].axis("off")
    
    axes[1].imshow(img2)
    axes[1].set_title("VAE flipped")
    axes[1].axis("off")
    
    axes[2].imshow(diff)
    axes[2].set_title("Difference Image")
    axes[2].axis("off")
    
    plt.savefig("visuals/redpanda_VAE_difference.png")

subtract_images("input_images/redpanda.jpg", "input_images/redpanda_VAE_flipped.jpg")
