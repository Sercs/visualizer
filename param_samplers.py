import numpy as np
import torch

def grid_sampler(n, config={}):

    bounds = config.get('bounds', ((-1, 1), (-1, 1)))
    shape = config.get('output_shape', (2,))
    noise_std = config.get('noise_std', 0.0)

    requires_grad = config.get('requires_grad', True)

    
    if isinstance(shape, int):
        shape = (shape,)
        
    assert np.prod(shape) == 2, f'Expected \'shape\' to be 2D, got: {np.prod(shape)}'
    
    
    if isinstance(n, int):
        assert np.sqrt(n) % 1 == 0, f'Expected \'n\' to be a square number got: {n}'
        grid_points = torch.stack(
                                torch.meshgrid(
                                            torch.linspace(bounds[0][0], 
                                                           bounds[0][1], 
                                                           int(np.sqrt(n)),
                                                           ),
                                            torch.linspace(bounds[1][0], 
                                                           bounds[1][1], 
                                                           int(np.sqrt(n))),
                                            indexing='ij',
                                            
                                     )
                            ).transpose(0, 2)
    elif isinstance(n, (tuple, list)):
        grid_points = torch.stack(
                                torch.meshgrid(
                                            torch.linspace(bounds[0][0], 
                                                           bounds[0][1], 
                                                           int(n[0])),
                                            torch.linspace(bounds[1][0], 
                                                           bounds[1][1], 
                                                           int(n[1])),
                                            indexing='ij'
                                     )
                            ).transpose(0, 2)
        n = n[0] * n[1]
    
    if noise_std > 0:
        noise = torch.randn_like(grid_points) * noise_std
        grid_points = grid_points + noise
    
    grid_points.requires_grad_(requires_grad)
    
    return grid_points.reshape(n, *shape)

def xline_sampler(x, n, config={}):

    # 1. Config and Setup
    bounds = config.get('bounds', ((-1, 1), (-1, 1)))
    noise_std = config.get('noise_std', 0.0)
    requires_grad = config.get('requires_grad', True)
    
    y_min, y_max = bounds[1]

    y_coords = torch.linspace(y_min, y_max, n)

    x_coords = torch.full_like(y_coords, fill_value=x)

    line_points = torch.stack((x_coords, y_coords), dim=1)
    
    if noise_std > 0:

        noise = torch.randn_like(line_points) * noise_std
        line_points = line_points + noise
    
    line_points.requires_grad_(requires_grad)
    
    return line_points

def yline_sampler(y, n, config = {}):

    bounds = config.get('bounds', ((-1, 1), (-1, 1)))
    noise_std = config.get('noise_std', 0.0)
    requires_grad = config.get('requires_grad', True)
    

    x_min, x_max = bounds[0]

    x_coords = torch.linspace(x_min, x_max, n)
    
    y_coords = torch.full_like(x_coords, fill_value=y)

    line_points = torch.stack((x_coords, y_coords), dim=1)
    
    if noise_std > 0:
        noise = torch.randn_like(line_points) * noise_std
        line_points = line_points + noise
    
    line_points.requires_grad_(requires_grad)
    
    return line_points

def xline_yline_sampler(x, y, n, config={}):
    """
    Generates an 'L' shaped set of points intersecting at (x, y).
    By default, draws lines from x_min -> x and y_min -> y.
    """
    # 1. Config and Setup
    bounds = config.get('bounds', ((-1, 1), (-1, 1)))
    noise_std = config.get('noise_std', 0.0)
    requires_grad = config.get('requires_grad', True)
    # origin allows you to pick which corner the L stems from. 
    # Options: 'min' (lower bound), 'max' (upper bound)
    x_origin_type = config.get('x_bound', 'min') 
    y_origin_type = config.get('y_bound', 'min')

    # Extract bounds
    x_bounds, y_bounds = bounds
    
    # Determine start points based on origin config
    x_start = x_bounds[0] if x_origin_type == 'min' else x_bounds[1]
    y_start = y_bounds[0] if y_origin_type == 'min' else y_bounds[1]

    # 2. Calculate Lengths for Uniform Density
    # We want the points to be spaced equally, so we allocate n based on line length
    h_dist = abs(x - x_start) # Length of horizontal arm
    v_dist = abs(y - y_start) # Length of vertical arm
    total_dist = h_dist + v_dist

    # Edge case: If intersection is exactly on the origin corner
    if total_dist == 0:
        # Return all points stacked at the corner
        points = torch.stack((torch.full((n,), x), torch.full((n,), y)), dim=1)
    else:
        # Calculate proportional point counts
        n_h = int(n * (h_dist / total_dist))
        n_v = n - n_h # Remainder goes to vertical to ensure sum is exactly n

        # 3. Generate Points
        # Horizontal Arm: varies x, fixed y
        # We use linspace. If n_h is 0 (x is on the bound), this creates empty tensor
        if n_h > 0:
            x_h = torch.linspace(x_start, x, n_h)
            y_h = torch.full_like(x_h, y)
            h_points = torch.stack((x_h, y_h), dim=1)
        else:
            h_points = torch.empty((0, 2))

        # Vertical Arm: fixed x, varies y
        if n_v > 0:
            x_v = torch.full((n_v,), x)
            y_v = torch.linspace(y_start, y, n_v)
            v_points = torch.stack((x_v, y_v), dim=1)
        else:
            v_points = torch.empty((0, 2))

        # Concatenate arms
        points = torch.cat((h_points, v_points), dim=0)

    # 4. Noise and Gradients
    if noise_std > 0:
        noise = torch.randn_like(points) * noise_std
        points = points + noise
    
    # Ensure float type (linspace usually does this, but good for safety)
    points = points.float()
    points.requires_grad_(requires_grad)
    
    return points

def point_sampler(x, y, n, config={}):
    """
    Initializes all n points at the exact same location (x, y).
    Useful for checking variance in optimization paths purely due to 
    stochastic batches (if noise_std=0) or initial jitter (if noise_std>0).
    """
    # 1. Config
    noise_std = config.get('noise_std', 0.0)
    requires_grad = config.get('requires_grad', True)

    # 2. Generate Points
    # Create n copies of x and n copies of y
    x_coords = torch.full((n,), x)
    y_coords = torch.full((n,), y)
    
    # Stack into (N, 2)
    points = torch.stack((x_coords, y_coords), dim=1)

    # 3. Noise and Gradients
    if noise_std > 0:
        noise = torch.randn_like(points) * noise_std
        points = points + noise
    
    points = points.float()
    points.requires_grad_(requires_grad)
    
    return points