import cv2
import numpy as np
import torch
import torch.nn.functional as F

def create_control_window():
    cv2.namedWindow('Controls')
    
    # Create trackbars for full affine matrix parameters
    cv2.createTrackbar('A', 'Controls', 100, 200, lambda x: None)  # -2 to 2
    cv2.createTrackbar('B', 'Controls', 100, 200, lambda x: None)  # -1 to 1
    cv2.createTrackbar('C', 'Controls', 100, 200, lambda x: None)  # -1 to 1
    cv2.createTrackbar('D', 'Controls', 100, 200, lambda x: None)  # -2 to 2
    cv2.createTrackbar('tx', 'Controls', 100, 200, lambda x: None)  # -100 to +100 pixels
    cv2.createTrackbar('ty', 'Controls', 100, 200, lambda x: None)  # -100 to +100 pixels
    
    # Create trackbars for perspective transformation parameters
    cv2.createTrackbar('p1', 'Controls', 100, 200, lambda x: None)
    cv2.createTrackbar('p2', 'Controls', 100, 200, lambda x: None)
    cv2.createTrackbar('p3', 'Controls', 100, 200, lambda x: None)

def get_transformation_matrix():
    # Get direct matrix values from trackbars
    a = (cv2.getTrackbarPos('A', 'Controls') - 50) / 50.0  # Range: -2 to 2
    b = (cv2.getTrackbarPos('B', 'Controls') - 100) / 100.0  # Range: -1 to 1
    c = (cv2.getTrackbarPos('C', 'Controls') - 100) / 100.0  # Range: -1 to 1
    d = (cv2.getTrackbarPos('D', 'Controls') - 50) / 50.0  # Range: -2 to 2
    tx = (cv2.getTrackbarPos('tx', 'Controls') - 100) * 2
    ty = (cv2.getTrackbarPos('ty', 'Controls') - 100) * 2
    
    # Get perspective parameters
    p1 = (cv2.getTrackbarPos('p1', 'Controls') - 100) / 1000.0
    p2 = (cv2.getTrackbarPos('p2', 'Controls') - 100) / 1000.0
    p3 = (cv2.getTrackbarPos('p3', 'Controls') - 100) / 1000.0
    
    # Create transformation matrix with corrected orientation
    matrix = np.array([
        [a, -b, tx],   # Negated b to correct skew direction
        [-c, d, ty],   # Negated c to correct skew direction
        [p1, p2, 1 + p3]
    ], dtype=np.float32)
    
    return matrix

def perspective_transform(image_np, perspective_matrix):
    """
    Apply a perspective transformation to an image represented as a numpy array.
    """
    # Convert the image to a PyTorch tensor
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    
    # Convert the perspective matrix to a PyTorch tensor
    perspective_matrix = torch.tensor(perspective_matrix, dtype=torch.float32)
    
    # Get the image dimensions
    _, _, height, width = image_tensor.shape
    
    # Create a grid of coordinates for the image with corrected orientation
    grid_x, grid_y = torch.meshgrid(
        torch.linspace(-1, 1, width),
        torch.linspace(-1, 1, height),
        indexing='xy'
    )
    grid = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1)
    
    # Apply the perspective transformation
    transformed_grid = torch.matmul(grid, perspective_matrix.t())
    
    # Normalize by the last coordinate (w)
    transformed_grid = transformed_grid / (transformed_grid[..., 2:3] + 1e-8)
    
    # Discard the last coordinate and reshape for grid_sample
    transformed_grid = transformed_grid[..., :2]
    transformed_grid = transformed_grid.unsqueeze(0)
    
    # Apply the transformation
    transformed_tensor = F.grid_sample(
        image_tensor, 
        transformed_grid, 
        align_corners=True,
        mode='bilinear',
        padding_mode='zeros'
    )
    
    # Convert back to numpy array
    transformed_image_np = transformed_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    transformed_image_np = (transformed_image_np * 255).astype(np.uint8)
    
    return transformed_image_np

def main():
    # Load an image
    image = cv2.imread('input_images/test.png')
    if image is None:
        # Create a test pattern if no image is available
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        cv2.putText(image, "Test Pattern", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.rectangle(image, (150, 150), (250, 250), (0, 255, 0), 2)
        cv2.circle(image, (200, 200), 100, (0, 0, 255), 2)
        # Add a grid pattern
        for i in range(0, 400, 50):
            cv2.line(image, (i, 0), (i, 400), (128, 128, 128), 1)
            cv2.line(image, (0, i), (400, i), (128, 128, 128), 1)
    
    # Create control window with trackbars
    create_control_window()
    
    while True:
        # Get the current transformation matrix
        matrix = get_transformation_matrix()
        
        # Apply the transformation
        transformed = perspective_transform(image, matrix)
        
        # Display the original and transformed images
        #cv2.imshow('Original', image)
        cv2.imshow('Transformed', transformed)
        
        # Display the current transformation matrix
        matrix_display = np.zeros((100, 400), dtype=np.uint8)
        matrix_str = f"Matrix:\n{matrix[0]}\n{matrix[1]}\n{matrix[2]}"
        y0, dy = 20, 20
        for i, line in enumerate(matrix_str.split('\n')):
            y = y0 + i * dy
            cv2.putText(matrix_display, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow('Matrix', matrix_display)
        
        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()