import pygame
import random
import json

# Constants
IMAGE_SIZE = 512  
TILE_SIZE = 128    
GRID_SIZE = IMAGE_SIZE // TILE_SIZE
WINDOW_SIZE = IMAGE_SIZE
FPS = 60

# Connector settings
CONNECTOR_WIDTH = 50  # Size of the connector protrusion
CONNECTOR_HEIGHT = 10

# Initialize Pygame
pygame.init()
screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
pygame.display.set_caption("Jigsaw Puzzle")
clock = pygame.time.Clock()

def top(x, y, t=0):
    return (x + (TILE_SIZE // 2) - CONNECTOR_WIDTH // 2), y - CONNECTOR_HEIGHT + t

def right(x, y, t=0):
    return x + TILE_SIZE - t, (y + (TILE_SIZE // 2) - CONNECTOR_WIDTH // 2)

def bottom(x, y, t=0):
    return (x + (TILE_SIZE // 2)) - CONNECTOR_WIDTH // 2, y + TILE_SIZE - t, 

def left(x, y, t=0):
    return x - CONNECTOR_HEIGHT + t, (y + (TILE_SIZE // 2)) - CONNECTOR_WIDTH // 2, 

side_mapping = {0: top, 1: right, 2: bottom, 3:left}

class ConnectorType:
    MALE = 1
    FEMALE = -1
    FLAT = 0

class TileConnector:
    def __init__(self, image, side, x, y, type=None):
        """
        :param side: The side of the tile (0: top, 1: right, 2: bottom, 3: left)
        :param type: Type of connector (male, female, or flat)
        """
        self.side = side
        self.type = type if type is not None else self.generate_random_connector()
        self.connector_rect = None

        # Generate connector rectangle if male
        if self.type == ConnectorType.MALE:
            self.generate_male_connector(image, x, y)
        elif self.type == ConnectorType.FEMALE:
            self.generate_female_connector()
    
    def generate_random_connector(self):
        """        
        :return: Connector type (male, female, or flat)
        """
        return random.choice([ConnectorType.MALE, ConnectorType.FEMALE])
    
    def make_compatible(self, other_connector):
        """        
        :param other_connector: Connector to ensure compatibility with
        :return: Adjusted connector type
        """
        if other_connector.type == self.type: 
            return -other_connector.type
        else: 
            return other_connector.type

    def generate_male_connector(self, image,  x, y):
        """        
        :param connector_size: Size of the connector
        """

        if self.side == 0:  # Top
            x, y = top(x,y)
            self.connector_rect = pygame.Rect(x, y, CONNECTOR_WIDTH, CONNECTOR_HEIGHT)
            self.connector_rect = image.subsurface(self.connector_rect).copy()

        elif self.side == 1:  # Right
            x, y = right(x,y)
            self.connector_rect = pygame.Rect(x, y, CONNECTOR_HEIGHT, CONNECTOR_WIDTH)
            self.connector_rect = image.subsurface(self.connector_rect).copy()

        elif self.side == 2:  # Bottom
            x, y = bottom(x,y)
            self.connector_rect = pygame.Rect(x, y, CONNECTOR_WIDTH, CONNECTOR_HEIGHT)
            self.connector_rect = image.subsurface(self.connector_rect).copy()

        elif self.side == 3:  # Left
            x, y = left(x,y)
            self.connector_rect = pygame.Rect(x, y, CONNECTOR_HEIGHT, CONNECTOR_WIDTH)
            self.connector_rect = image.subsurface(self.connector_rect).copy()

    def generate_female_connector(self):
        if self.side == 0 or self.side == 2:  # Top or bottom
            # Create a black surface the same size as the connector rectangle
            black_square = pygame.Surface((CONNECTOR_WIDTH, CONNECTOR_HEIGHT))
            black_square.fill((255, 255, 255))  # Fill the surface with black color
            self.connector_rect = black_square

        elif self.side == 1 or self.side == 3:  # Left or Right
            black_square = pygame.Surface((CONNECTOR_HEIGHT, CONNECTOR_WIDTH))
            black_square.fill((255, 255, 255))  # Fill the surface with black color
            self.connector_rect = black_square

# Load image
def load_image(path):
    return pygame.image.load(path).convert_alpha()

def create_tiles(image, layout=None):
    tiles = []
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            x = col * TILE_SIZE
            y = row * TILE_SIZE

            rect = pygame.Rect(x, y, TILE_SIZE, TILE_SIZE)
            tile = image.subsurface(rect).copy()

            # Create connectors for each side
            connectors = [
                # Top connector (skip for first row)
                TileConnector(image, 0, x, y, layout[row * GRID_SIZE + col]['connectors'][0] if layout else None) if row > 0 else TileConnector(image, 0, x, y, ConnectorType.FLAT),
                
                # Right connector (skip for last column)
                TileConnector(image, 1, x, y, layout[row * GRID_SIZE + col]['connectors'][1] if layout else None) if col < GRID_SIZE - 1 else TileConnector(image, 1, x, y, ConnectorType.FLAT),
                
                # Bottom connector (skip for last row)
                TileConnector(image, 2, x, y, layout[row * GRID_SIZE + col]['connectors'][2] if layout else None) if row < GRID_SIZE - 1 else TileConnector(image, 2, x, y, ConnectorType.FLAT),
                
                # Left connector (skip for first column)
                TileConnector(image, 3, x, y, layout[row * GRID_SIZE + col]['connectors'][3] if layout else None) if col > 0 else TileConnector(image, 3, x, y, ConnectorType.FLAT)
            ]

            # Ensure compatibility with tiles above and to the left
            if row > 0:
                # Make bottom connector of tile above compatible with this tile's top
                above_tile = tiles[(row - 1) * GRID_SIZE + col]
                connectors[0].type = above_tile['connectors'][2].make_compatible(connectors[0])

                # Generate connector rectangle if male
                if connectors[0].type == ConnectorType.MALE:
                    connectors[0].generate_male_connector(image, x, y)
                elif connectors[0].type == ConnectorType.FEMALE:
                    connectors[0].generate_female_connector()
            
            if col > 0:
                # Make right connector of tile to the left compatible with this tile's left
                left_tile = tiles[row * GRID_SIZE + (col - 1)]
                connectors[3].type = left_tile['connectors'][1].make_compatible(connectors[3])

                # Generate connector rectangle if male
                if connectors[3].type == ConnectorType.MALE:
                    connectors[3].generate_male_connector(image, x, y)
                elif connectors[3].type == ConnectorType.FEMALE:
                    connectors[3].generate_female_connector()

            tiles.append({
                'image': tile, 
                'original_pos': (row, col), 
                'current_pos': (row, col),
                'connectors': connectors,
                'index': row * GRID_SIZE + col  # Assign a unique index to each tile
            })

    return tiles

def shuffle_tiles(tiles):
    positions = [(row, col) for row in range(GRID_SIZE) for col in range(GRID_SIZE)]
    random.shuffle(positions)
    for i, tile in enumerate(tiles):
        tile['current_pos'] = positions[i]

def get_tile_under_mouse(tiles, mouse_pos):
    for index, tile in enumerate(tiles):
        x, y = tile['current_pos'][1] * (TILE_SIZE + 2*CONNECTOR_HEIGHT), tile['current_pos'][0] * (TILE_SIZE + 2*CONNECTOR_HEIGHT)
        rect = pygame.Rect(x, y, TILE_SIZE, TILE_SIZE)
        if rect.collidepoint(mouse_pos):
            return index
    return None

def draw_tiles(screen, tiles, dragging_tile=None):
    for index, tile in enumerate(tiles):
        x_pos = (tile['current_pos'][1] * (TILE_SIZE + 2*CONNECTOR_HEIGHT)) + CONNECTOR_HEIGHT
        y_pos = (tile['current_pos'][0] * (TILE_SIZE + 2*CONNECTOR_HEIGHT)) + CONNECTOR_HEIGHT
        x, y = x_pos, y_pos

        screen.blit(tile['image'], (x, y))

        # Draw connectors
        for connector in tile['connectors']:
            if connector.connector_rect != None:
                offset = 0
                if connector.type == ConnectorType.FEMALE:
                    offset = CONNECTOR_HEIGHT
                test = side_mapping.get(connector.side)
                screen.blit(connector.connector_rect, test(x,y,offset))

            
        # Highlight the dragging tile
        if index == dragging_tile:
            highlight_surface = pygame.Surface(tile['image'].get_size(), pygame.SRCALPHA)
            highlight_surface.fill((255, 255, 255, 100))  # Semi-transparent white
            screen.blit(highlight_surface, (x, y))

def check_puzzle_solved(tiles):
    # Check if the puzzle is in the original configuration
    original_solved = all(tile['original_pos'] == tile['current_pos'] for tile in tiles)
    
    # Check if the puzzle is in the second valid configuration
    second_solution = [
        (1, 0), (0, 1), (2, 1), (1, 2)  # Example second configuration
    ]
    second_solved = all(tile['current_pos'] == second_solution[i] for i, tile in enumerate(tiles))
    
    return original_solved or second_solved

def save_layout(tiles, filename="layout.json"):
    layout = []
    for tile in tiles:
        connectors = [connector.type for connector in tile['connectors']]
        layout.append({
            'index': tile['index'],
            'original_pos': tile['original_pos'],
            'current_pos': tile['current_pos'],
            'connectors': connectors
        })
    
    # Save the second permutation
    second_permutation = [
        (1, 0), (0, 1), (2, 1), (1, 2)  # Example second configuration
    ]
    second_layout = []
    for i, pos in enumerate(second_permutation):
        second_layout.append({
            'index': i,
            'original_pos': pos,
            'current_pos': pos,
            'connectors': layout[i]['connectors']
        })
    
    with open(filename, "w") as f:
        json.dump({'original': layout, 'second_permutation': second_layout}, f, indent=4)

def load_layout(filename="layout.json"):
    try:
        with open(filename, "r") as f:
            layout = json.load(f)
        return layout['original']  # Load the original layout
    except FileNotFoundError:
        print(f"Layout file '{filename}' not found.")
        return None

def main():
    # Load and process the image
    image_path = "input_images/houseplants.jpg"  # Replace with your image path
    image = pygame.transform.scale(load_image(image_path), (IMAGE_SIZE, IMAGE_SIZE))
    
    # Create and shuffle tiles
    layout = load_layout() if input("Load layout? (y/n): ").lower() == "y" else None
    tiles = create_tiles(image, layout)
    shuffle_tiles(tiles)

    # Adjust window size to accommodate connectors
    screen = pygame.display.set_mode(
        (((TILE_SIZE + 2*CONNECTOR_HEIGHT) * GRID_SIZE), 
         ((TILE_SIZE + 2*CONNECTOR_HEIGHT) * GRID_SIZE))
    )
    
    dragging_tile = None
    running = True
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                # Start dragging a tile
                index = get_tile_under_mouse(tiles, event.pos)
                if index is not None:
                    dragging_tile = index
            
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                # Drop the tile
                if dragging_tile is not None:
                    
                    # Find the tile at the drop position
                    drop_index = get_tile_under_mouse(tiles, event.pos)
                    
                    if drop_index is not None and drop_index != dragging_tile:
                        # Swap tile positions
                        tiles[dragging_tile]['current_pos'], tiles[drop_index]['current_pos'] = \
                        tiles[drop_index]['current_pos'], tiles[dragging_tile]['current_pos']
                    
                    dragging_tile = None
                    
                    # Check if puzzle is solved
                    if check_puzzle_solved(tiles):
                        print("Congratulations! Puzzle solved!")
        
        # Draw everything
        screen.fill((255, 255, 255))
        draw_tiles(screen, tiles, dragging_tile)
        pygame.display.flip()
        clock.tick(FPS)
    
    if input("Save layout? (y/n): ").lower() == "y":
        save_layout(tiles)
    
    pygame.quit()

if __name__ == "__main__":
    main()