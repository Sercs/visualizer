import torch
import torch.nn as nn

def Rosenbrock(params, func_config):
    a = func_config.get('a', 1)
    b = func_config.get('b', 100)
    
    x = params[:, 0]
    y = params[:, 1]
    
    return (a - x)**2 + b*(y - x**2)**2

def Rastrigin(params, func_config):
    A = func_config.get('A', 10)
    
    x = params[:, 0]
    y = params[:, 1]
    
    return A * 2 + (x**2 - A * torch.cos(2 * torch.pi * x)) + (y**2 - A * torch.cos(2 * torch.pi * y))

def Ackley(params, func_config):
    a = func_config.get('a', 20)
    b = func_config.get('b', 0.2)
    c = func_config.get('c', 2*torch.pi)
    
    x = params[:, 0]
    y = params[:, 1]
    
    sum_sq = x**2 + y**2
    sum_cos = torch.cos(c * x) + torch.cos(c * y)
    term1 = -a * torch.exp(-b * torch.sqrt(sum_sq / 2))
    term2 = -torch.exp(sum_cos / 2)
    return term1 + term2 + a + torch.e

def Himmelblau(params, func_config):
    
    x = params[:, 0]
    y = params[:, 1]
    
    term1 = (x**2 + y - 11)**2
    term2 = (x + y**2 - 7)**2
    return term1 + term2

def MonkeySaddle(params, func_config):
    
    x = params[:, 0]
    y = params[:, 1]
    
    return x*x*x + 3*x*y*y

def Bowl(params, func_config):

    x_offset = func_config.get('x_offset', 0.0)
    y_offset = func_config.get('y_offset', 0.0)
    c = func_config.get('c', 0.5)  # 0 = bowl, 1 = half-pipe
    theta = func_config.get('theta', 0.0)  # bowl axis rotation
    phi = func_config.get('phi', 0.0)  # space rotation
    scale = func_config.get('scale', 1.0)  # overall scaling
    aspect_ratio = func_config.get('aspect_ratio', 1.0)  # axis ratio
    
    cos_phi = torch.cos(torch.tensor(phi))
    sin_phi = torch.sin(torch.tensor(phi))
    
    x_phi = cos_phi * params[:, 0] - sin_phi * params[:, 1]
    y_phi = sin_phi * params[:, 0] + cos_phi * params[:, 1]
    

    x = x_phi - x_offset
    y = y_phi - y_offset
    

    cos_theta = torch.cos(torch.tensor(theta))
    sin_theta = torch.sin(torch.tensor(theta))
    
    x_rot = cos_theta * x - sin_theta * y
    y_rot = sin_theta * x + cos_theta * y
    

    x_scaled = x_rot
    y_scaled = y_rot / aspect_ratio
    

    term1 = x_scaled**2
    term2 = y_scaled**2 
    
    result = c * term1 + (1 - c) * term2
    
    return scale * result

### ------------------------- Loss Functions ------------------------------
class LazyLoss(nn.Module):
    def __init__(self, base_loss, boundary=0.0, mode='binary', tolerance=0.1):
        super().__init__()
        self.base_loss = base_loss
        self.boundary = boundary # the defintion of boundary will depend on target and output func.
        self.mode = mode
        self.tolerance = tolerance
        
    def forward(self, y_hat, y, idxs=None):
        if hasattr(self.base_loss, 'forward_no_reduce'):
            raw_loss = self.base_loss.forward_no_reduce(y_hat, y)
        elif hasattr(self.base_loss, 'loss_fn'):
            raw_loss = self.base_loss.loss_fn(y_hat, y)
        else:
            raise AttributeError(f"The base_loss {type(self.base_loss).__name__} must implement 'forward_no_reduce' or expose 'loss_fn' with reduction='none'.")

        if self.mode == 'binary':
            y_hat_thr = y_hat - self.boundary
            y_signed = 2 * y - 1 if y.min() == 0 else y
            is_correct = ((y_hat_thr * y_signed) > 0) # it's error surface


            
        elif self.mode == 'regression':
            diff = torch.abs(y_hat - y)
            is_correct = diff < self.tolerance
            
        else:
            raise ValueError("Mode must be 'binary' or 'regression'")

        lazy_mask = (~is_correct).float()
        
        if raw_loss.dim() != lazy_mask.dim():
            lazy_mask = lazy_mask.view_as(raw_loss)

        if idxs is not None and idxs.dim() > 1:  # Handle variable batch size
            padding_mask = (idxs != -1).float()

            if raw_loss.dim() == 3 and padding_mask.dim() == 2:
                padding_mask = padding_mask.unsqueeze(-1)
            final_mask = lazy_mask * padding_mask
            
            masked_loss = raw_loss * final_mask
            return masked_loss.sum(0) / (padding_mask.sum(0) + 1e-8)

        else:
            loss = raw_loss * lazy_mask
            return loss.mean((0, -1))

class MSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.MSELoss(reduction='none')
    
    def forward_no_reduce(self, y_hat, y):
        return self.loss_fn(y_hat, y)

    def forward(self, y_hat, y, idxs=None):
        raw = self.forward_no_reduce(y_hat, y)
        
        if idxs is not None and idxs.dim() > 1: # Handle variable batch size
            mask = (idxs != -1).float()

            if raw.dim() == 3:
                mask = mask.unsqueeze(-1)
                
            masked_loss = raw * mask
            return masked_loss.sum(0) / (mask.sum(0) + 1e-8)
            
        return raw.mean((0, -1))

class BCEWithLogitsLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward_no_reduce(self, y_hat, y):
        return self.loss_fn(y_hat, y)

    def forward(self, y_hat, y, idxs=None):
        raw = self.forward_no_reduce(y_hat, y)
        
        if idxs is not None and idxs.dim() > 1: # Handle variable batch size
            mask = (idxs != -1).float()
            if raw.dim() == 3: mask = mask.unsqueeze(-1)
            return (raw * mask).sum(0) / (mask.sum(0) + 1e-8)
            
        return raw.mean((0, -1))

# Requires Sigmoid output and doesn't compute the log-trick so it is unstable with inputs near targets
class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCELoss(reduction='none')
    
    def forward_no_reduce(self, y_hat, y):
        return self.loss_fn(y_hat, y)

    def forward(self, y_hat, y, idxs=None):
        raw = self.forward_no_reduce(y_hat, y)
        
        if idxs is not None and idxs.dim() > 1: # Handle variable batch size
            mask = (idxs != -1).float()
            if raw.dim() == 3: mask = mask.unsqueeze(-1)
            return (raw * mask).sum(0) / (mask.sum(0) + 1e-8)

        return raw.mean((0, -1))

class BinaryHingeLoss(nn.Module):
    def __init__(self, margin=1.0, func=nn.ReLU()):
        super().__init__()
        self.margin = margin
        self.func=func
    
    def forward_no_reduce(self, y_hat, y):
        t = 2 * y - 1
        return self.func(self.margin - t * y_hat)

    def forward(self, y_hat, y, idxs=None):
        raw = self.forward_no_reduce(y_hat, y)
        
        if idxs is not None and idxs.dim() > 1: # Handle variable batch size
            mask = (idxs != -1).float()
            if raw.dim() == 3: mask = mask.unsqueeze(-1)
            return (raw * mask).sum(0) / (mask.sum(0) + 1e-8)

        return raw.mean((0, -1))

class BinaryMAELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.L1Loss(reduction='none')
    
    def forward_no_reduce(self, y_hat, y):
        return self.loss_fn(y_hat, y)

    def forward(self, y_hat, y, idxs=None):
        raw = self.forward_no_reduce(y_hat, y)
        
        if idxs is not None and idxs.dim() > 1: # Handle variable batch size
            mask = (idxs != -1).float()
            if raw.dim() == 3: mask = mask.unsqueeze(-1)
            return (raw * mask).sum(0) / (mask.sum(0) + 1e-8)

        return raw.mean((0, -1))

######################### Claude 4 - AI Generated #############################
def create_rotation_matrix(angle, device='cpu'):
    """Create a 2D rotation matrix for given angle in radians.
    
    Args:
        angle: Rotation angle in radians
        device: Device to create tensor on
        
    Returns:
        2x2 rotation matrix
    """
    cos_a = torch.cos(torch.tensor(angle, device=device))
    sin_a = torch.sin(torch.tensor(angle, device=device))
    
    rotation_matrix = torch.tensor([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ], device=device, dtype=torch.float32)
    
    return rotation_matrix

def rotate_parameters(params, angle):
    """Rotate 2D parameter initializations by given angle.
    
    Args:
        params: Parameter tensor of shape (..., 2) where last dim is 2D coordinates
        angle: Rotation angle in radians
        
    Returns:
        Rotated parameters with same shape
    """
    if params.shape[-1] != 2:
        raise ValueError(f"Last dimension must be 2 for 2D rotation, got {params.shape[-1]}")
    
    rotation_matrix = create_rotation_matrix(angle, device=params.device)
    
    # Reshape for batch matrix multiplication
    original_shape = params.shape
    params_flat = params.view(-1, 2)  # (N, 2)
    
    # Apply rotation: (N, 2) @ (2, 2) -> (N, 2)
    rotated_flat = torch.matmul(params_flat, rotation_matrix.T)
    
    # Reshape back to original shape
    return rotated_flat.view(original_shape)

def rotate_function(func, angle):
    """Create a rotated version of a 2D function.
    
    The rotated function applies the inverse rotation to inputs before calling
    the original function, effectively rotating the function's coordinate system.
    
    Args:
        func: Original function that takes (params, config) where params is (..., 2)
        angle: Rotation angle in radians
        
    Returns:
        Rotated function with same signature
    """
    def rotated_func(params, config):
        if params.shape[-1] != 2:
            raise ValueError(f"Last dimension must be 2 for 2D rotation, got {params.shape[-1]}")
        
        # Apply inverse rotation to parameters before calling original function
        # This rotates the function's coordinate system
        inverse_rotated_params = rotate_parameters(params, -angle)
        return func(inverse_rotated_params, config)
    
    return rotated_func