import torch 
import numpy as np
from torch.utils.data import Dataset

def onehot(y, n_classes=10):
    return torch.zeros(n_classes, dtype=torch.float).scatter_(0, torch.tensor(y), value=1)

class DatasetWithIdx(Dataset):
    def __init__(self, dataset, task='classify'):
        super(DatasetWithIdx, self).__init__()
        self.dataset = dataset   
        self.task = task
        
    def __getitem__(self, index):
        if 'clas' in self.task or 'reg' in self.task:
            x, y = self.dataset[index]
            return x.flatten(), y, index
        elif 'auto' in self.task or 'ae' in self.task:
            x, y = self.dataset[index]
            return x.flatten(), x.flatten(), index
        else:
            raise Exception('Task not implemented!')
     
    def __len__(self):
        return(len(self.dataset))

class PointCloudDataset(Dataset):
    """
    Enhanced PointCloudDataset with flexible target generation.
    """
    def __init__(self, configs, seed=None, target_fn=None, target_config=None):
        
        assert configs, 'Configs should not be empty'
        
        if seed is not None:
            torch.manual_seed(seed)
        
        # Store target function and configuration
        self.target_fn = target_fn or self._default_onehot_target
        self.target_config = target_config or {}
        
        default_configs = {
                'noise_std' : 0.1,
                'radius' : 1.0,
                'n_points' : 100,
                'rotation' : 0.0,
                'class' : 0
            }
        
        shape_configs = {
                'circle' : {},
                'rectangle' : { 'aspect_ratio' : 1.0 },
                'torus' : { 'circle_ratio' : 0.5, 'thickness_ratio' : 0.25 },
                'triangle' : { 'skew' : 0.0 },
                'moon' : {'circle_ratio' : 0.5, 'thickness_ratio' : 0.25 }
            }
        
        self.configs = []
        self.class_mapping = {}
        
        i = 0
        for _, c in enumerate(configs):
            
            config = default_configs.copy()
            config.update(shape_configs[c['shape']])
            config.update(c)
        
            self.configs.append(config)
            if c['class'] not in list(self.class_mapping.keys()):
                self.class_mapping[c['class']] = i
                i += 1
                
        self.n_classes = len(self.class_mapping)
        
        # Generate the dataset
        self._generate_dataset()
  
    def _generate_points(self, config):
        # [Keep the existing _generate_points method unchanged]
        shape_type = config['shape']
        center = config['center']
        radius = config['radius']
        n_points = config['n_points']
        
        if shape_type == 'circle':
            angles = torch.rand(n_points) * 2 * np.pi
            r = torch.sqrt(torch.rand(n_points)) * radius
            x = center[0] + r * torch.cos(angles)
            y = center[1] + r * torch.sin(angles)
            
        elif shape_type == 'rectangle':
            aspect_ratio = config['aspect_ratio']
            x = center[0] + ((torch.rand(n_points) * 2) - 1) * radius
            y = center[1] + ((torch.rand(n_points) * 2) - 1) * radius / aspect_ratio

        elif shape_type == 'torus':
            angles = torch.rand(n_points) * 2 * np.pi
            thickness = config['thickness_ratio']
            n_oscillations = config.get('n_oscillations', 0)
            
            outer_radius = radius
            inner_radius = radius * (1 - thickness)
            
            r = torch.sqrt(
                    torch.rand(n_points) * (outer_radius**2 - inner_radius**2) + inner_radius**2
                )
            
            if n_oscillations > 0 :
                r += (r * 0.1) * torch.cos(angles * n_oscillations)
                
            x = center[0] + r * torch.cos(angles)
            y = center[1] + r * torch.sin(angles)

        elif shape_type == 'triangle':
            u = torch.rand(n_points)
            v = torch.rand(n_points)
            skew = config['skew']
            u = torch.sqrt(u)
            x = center[0] + radius * (u * (1 - v) + skew * v)
            y = center[1] + radius * u * v
            
        elif shape_type == 'moon':
            angle_range = config['circle_ratio'] * 360
            rand_angles = torch.rand(n_points) * angle_range
            angles = rand_angles * np.pi / 180
            
            thickness = config['thickness_ratio']
            radius = config['radius']
            
            inner_radius = radius
            outer_radius = radius * (1 - thickness)
            
            r = torch.sqrt(
                    torch.rand(n_points) * (outer_radius**2 - inner_radius**2) + inner_radius**2
                )
            
            x = center[0] + r * torch.cos(angles)
            y = center[1] + r * torch.sin(angles)
            
        else:
            raise Exception("Shape not implemented")
            
        points = torch.stack([x, y], dim=1)
        
        rotation = config.get('rotation', 0.0)
        if rotation != 0.0:
            theta = np.pi * rotation / 180.0
            
            rot_mat = torch.tensor([
                    [np.cos(theta), -np.sin(theta)],
                    [np.sin(theta),  np.cos(theta)]
                ], dtype=points.dtype)
            
            centered_points = points - torch.tensor(center)
            rotated_points = torch.matmul(centered_points, rot_mat.T)
            
            points = rotated_points + torch.tensor(center)
            
        noise_std = config.get('noise', 0.0)
        if noise_std > 0:
            points += torch.randn_like(points) * noise_std
            
        return points
    
    
    def _default_onehot_target(self, labels, data_points, config):
        """Default one-hot encoding target function"""
        n_classes = config.get('n_classes', self.n_classes)
        return torch.cat([onehot(int(label), n_classes) for label in labels]).reshape(-1, n_classes)
    
    def _generate_targets(self, labels, data_points):
        """Generate targets using the provided target function"""
        return self.target_fn(labels, data_points, self.target_config)
    
    def _generate_dataset(self):
        """Generate the complete dataset."""
        data_points = []
        labels = []
        
        for config in self.configs:
            points = self._generate_points(config)
            data_points.append(points)
            class_idx = self.class_mapping[config['class']]
            labels.append(torch.ones(config['n_points']) * class_idx)
            
        self.data = torch.cat(data_points, dim=0)
        self.labels = torch.cat(labels, dim=0)
        
        # Generate targets using the flexible framework
        self.targets = self._generate_targets(self.labels, self.data)
        
    def __len__(self) -> int:
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]
    
    def change_target_fn(self, target_fn, target_config=None):
        """Change the target function and regenerate targets"""
        self.target_fn = target_fn
        self.target_config = target_config or {}
        self.targets = self._generate_targets(self.labels, self.data)
        return self

    def add_point(self, new_point, class_label):
        """
        Add a new point to the dataset.
        
        Args:
            new_point: torch.Tensor of shape (2,) or list representing [x, y] coordinates
            class_label: int representing the class of the new point
        
        Returns:
            self (for method chaining)
        """
        # Convert inputs to tensors if needed
        if not isinstance(new_point, torch.Tensor):
            new_point = torch.tensor(new_point, dtype=torch.float32)
        
        # Ensure new_point is the right shape
        if new_point.dim() == 1:
            new_point = new_point.unsqueeze(0)  # Make it (1, 2)
        
        # Add the new point to the data
        self.data = torch.cat([self.data, new_point], dim=0)
        
        # Add the new label
        new_label = torch.tensor([float(class_label)], dtype=self.labels.dtype)
        self.labels = torch.cat([self.labels, new_label], dim=0)
        
        # Update class mapping if it's a new class
        if class_label not in self.class_mapping:
            self.class_mapping[class_label] = len(self.class_mapping)
            self.n_classes = len(self.class_mapping)
        
        # Regenerate targets to include the new point
        self.targets = self._generate_targets(self.labels, self.data)
        
        return self
    
    def clear_points(self):
        """
        Remove all points from the dataset.
        
        Returns:
            self (for method chaining)
        """
        self.data = torch.empty(0, 2)
        self.labels = torch.empty(0)
        self.targets = torch.empty(0, self.targets.shape[1] if len(self.targets.shape) > 1 else 0)
        
        return self
    
    def remove_point(self, index):
        """
        Remove a point from the dataset by index.
        
        Args:
            index: int, index of the point to remove
        
        Returns:
            self (for method chaining)
        """
        if index < 0 or index >= len(self.data):
            raise IndexError(f"Index {index} out of range for dataset of size {len(self.data)}")
        
        # Remove the point and label
        self.data = torch.cat([self.data[:index], self.data[index+1:]], dim=0)
        self.labels = torch.cat([self.labels[:index], self.labels[index+1:]], dim=0)
        
        # Regenerate targets
        self.targets = self._generate_targets(self.labels, self.data)
        
        return self
    
def add_point_to_dataset(dataset, new_point, class_label):
    """
    Add a new point to an existing PointCloudDataset.
    
    Args:
        dataset: PointCloudDataset instance
        new_point: torch.Tensor of shape (2,) representing [x, y] coordinates
        class_label: int representing the class of the new point
    
    Returns:
        The modified dataset (modifies in-place)
    """
    # Convert inputs to tensors if needed
    if not isinstance(new_point, torch.Tensor):
        new_point = torch.tensor(new_point, dtype=torch.float32)
    
    # Ensure new_point is the right shape
    if new_point.dim() == 1:
        new_point = new_point.unsqueeze(0)  # Make it (1, 2)
    
    # Add the new point to the data
    dataset.data = torch.cat([dataset.data, new_point], dim=0)
    
    # Add the new label
    new_label = torch.tensor([float(class_label)], dtype=dataset.labels.dtype)
    dataset.labels = torch.cat([dataset.labels, new_label], dim=0)
    
    # Update class mapping if it's a new class
    if class_label not in dataset.class_mapping:
        dataset.class_mapping[class_label] = len(dataset.class_mapping)
        dataset.n_classes = len(dataset.class_mapping)
    
    # Regenerate targets to include the new point
    dataset.targets = dataset._generate_targets(dataset.labels, dataset.data)
    
    return dataset

def onehot_target(labels, data_points, config):
    """One-hot encoding target function"""
    n_classes = config.get('n_classes', int(max(labels)) + 1)
    return torch.cat([onehot(int(label), n_classes) for label in labels]).reshape(-1, n_classes)

def binary_target(labels, data_points, config):
    """Binary classification target function"""
    positive_class = config.get('positive_class', 1)
    return torch.tensor([1.0 if int(label) == positive_class else -1.0 for label in labels])

def regression_target_fn(labels, data_points, config):
    """Regression target function"""
    noise_std = config.get('noise_std', 0.1)
    targets = torch.tensor([float(label) for label in labels])
    if noise_std > 0:
        targets += torch.randn_like(targets) * noise_std
    return targets

def neural_network_target_fn(labels, data_points, config):
    """Neural network target function"""
    model = config['model']
    with torch.no_grad():
        return torch.stack([model(point.unsqueeze(0)).squeeze(0) for point in data_points])

def distance_target_fn(labels, data_points, config):
    """Distance-based target function"""
    reference_point = config.get('reference_point', torch.tensor([0.0, 0.0]))
    return torch.tensor([torch.norm(point - reference_point) for point in data_points])

def custom_target_fn(labels, data_points, config):
    """Example custom target function"""
    # Create targets based on both position and class
    # e.g., class * distance from origin
    distances = torch.tensor([torch.norm(point) for point in data_points])
    class_weights = torch.tensor([float(label) + 1 for label in labels])  # +1 to avoid zero
    return distances * class_weights

# easy to call blobs for quick plots
@staticmethod
def blobs(n_samples=200, centers=[(-1, -1), (1, 1)], noise=0.4):
    """
    Generates Gaussian blobs for Binary Classification.
    Returns:
        x: (N, 2) FloatTensor
        y: (N, 1) FloatTensor (0.0 or 1.0)
    """
    x_list = []
    y_list = []
    
    n_per_blob = n_samples // len(centers)
    
    for i, center in enumerate(centers):
        # Generate cluster
        cluster_data = torch.randn(n_per_blob, 2) * noise + torch.tensor(center)
        x_list.append(cluster_data)
        
        # Generate labels (0.0 for first blob, 1.0 for second)
        # Note: Using Float for BCEWithLogitsLoss
        label_val = float(i % 2) 
        y_list.append(torch.full((n_per_blob, 1), label_val))
        
    x = torch.cat(x_list)
    y = torch.cat(y_list)
    
    # Shuffle
    idx = torch.randperm(x.size(0))
    return x[idx], y[idx]

def squares(n_samples=200, boundaries=[((-1, 1), (1, -1))], labels=[0, 1]):
    """
    Generates Uniformly distributed squares/rectangles.
    
    Args:
        n_samples (int): Total samples to generate.
        boundaries (list of tuples): Each tuple contains two (x, y) points:
                                     (top_left, bottom_right).
                                     Example: [((-1, 1), (0, 0))]
        labels (list): The class label (0.0 or 1.0) for each defined boundary.
                       If len(labels) < len(boundaries), it cycles.
    """
    x_list = []
    y_list = []
    
    n_per_shape = n_samples // len(boundaries)
    
    for i, (p1, p2) in enumerate(boundaries):
        # Unpack points (x1, y1), (x2, y2)
        # We use min/max to ensure it works regardless of coordinate system 
        # (Cartesian vs Screen)
        x_min, x_max = min(p1[0], p2[0]), max(p1[0], p2[0])
        y_min, y_max = min(p1[1], p2[1]), max(p1[1], p2[1])
        
        width = x_max - x_min
        height = y_max - y_min
        
        # Generate Uniform distribution [0, 1) -> Scale -> Shift
        x_data = torch.rand(n_per_shape) * width + x_min
        y_data = torch.rand(n_per_shape) * height + y_min
        
        # Stack into (N, 2)
        cluster_data = torch.stack([x_data, y_data], dim=1)
        x_list.append(cluster_data)
        
        # Generate Labels
        label_val = float(labels[i % len(labels)])
        y_list.append(torch.full((n_per_shape, 1), label_val))

    x = torch.cat(x_list)
    y = torch.cat(y_list)
    
    # Shuffle
    idx = torch.randperm(x.size(0))
    return x[idx], y[idx]

def lines(n_samples=200, configs=[(0.5, (-1, 1))], labels=[0], noise=0.05):
    """
    Generates horizontal lines with Gaussian noise on the Y-axis.
    
    Args:
        configs (list of tuples): (y_level, (x_min, x_max))
                                  Example: [(0.5, (-1, 0)), (-0.5, (0, 1))]
        noise (float): Standard deviation of y-axis jitter (thickness of line).
    """
    x_list = []
    y_list = []
    
    n_per_line = n_samples // len(configs)
    
    for i, (y_level, (x_min, x_max)) in enumerate(configs):
        # X is Uniformly distributed along the length of the line
        line_width = x_max - x_min
        x_data = torch.rand(n_per_line) * line_width + x_min
        
        # Y is fixed level + Gaussian noise
        y_data = torch.randn(n_per_line) * noise + y_level
        
        cluster_data = torch.stack([x_data, y_data], dim=1)
        x_list.append(cluster_data)
        
        label_val = float(labels[i % len(labels)])
        y_list.append(torch.full((n_per_line, 1), label_val))
        
    x = torch.cat(x_list)
    y = torch.cat(y_list)
    
    idx = torch.randperm(x.size(0))
    return x[idx], y[idx]


class DataBuilder:
    """
    A class to chain multiple dataset shapes together into one dataset.
    
    Usage:
        x, y = (DataBuilder()
                .add_blobs(n=100, centers=[(-1, -1)])
                .add_squares(n=100, boundaries=[((-0.5, 0.5), (0.5, -0.5))])
                .build())
    """
    def __init__(self):
        self.x_parts = []
        self.y_parts = []
        
    def add_point(self, p=(0, 0), label=0.0):
        """Adds n copies of a single specific point."""
        # Create n copies of the point p
        point_tensor = torch.tensor(p, dtype=torch.float32)
        # Reshape to (1, 2) and repeat n times to get (n, 2)
        x_data = point_tensor.view(1, 2)
        
        self.x_parts.append(x_data)
        self.y_parts.append(torch.full((1, 1), float(label)))
        return self
        
    def add_blobs(self, n=100, centers=[(-1, -1)], noise=0.4, label=0.0):
        """Adds Gaussian blobs."""
        n_per_blob = n // len(centers)
        for center in centers:
            cluster_data = torch.randn(n_per_blob, 2) * noise + torch.tensor(center)
            self.x_parts.append(cluster_data)
            self.y_parts.append(torch.full((n_per_blob, 1), float(label)))
        return self # Return self to allow chaining

    def add_squares(self, n=100, boundaries=[((-1, 1), (1, -1))], label=1.0):
        """Adds Uniform squares."""
        n_per_shape = n // len(boundaries)
        for (p1, p2) in boundaries:
            x_min, x_max = min(p1[0], p2[0]), max(p1[0], p2[0])
            y_min, y_max = min(p1[1], p2[1]), max(p1[1], p2[1])
            
            x_data = torch.rand(n_per_shape) * (x_max - x_min) + x_min
            y_data = torch.rand(n_per_shape) * (y_max - y_min) + y_min
            
            self.x_parts.append(torch.stack([x_data, y_data], dim=1))
            self.y_parts.append(torch.full((n_per_shape, 1), float(label)))
        return self

    def add_lines(self, n=100, y=0.0, xlim=(-1, 1), noise=0.05, label=0.0):
        """Adds a Noisy Line."""
        x_min, x_max = xlim
        x_data = torch.rand(n) * (x_max - x_min) + x_min
        y_data = torch.randn(n) * noise + y
        
        self.x_parts.append(torch.stack([x_data, y_data], dim=1))
        self.y_parts.append(torch.full((n, 1), float(label)))
        return self

    def build(self, shuffle=True):
        """Concatenates all parts and shuffles."""
        if not self.x_parts:
            return torch.empty(0, 2), torch.empty(0, 1)
            
        x = torch.cat(self.x_parts)
        y = torch.cat(self.y_parts)
        
        # Shuffle
        if shuffle:
            idx = torch.randperm(x.size(0))
            return x[idx], y[idx]
        else:
            return x, y