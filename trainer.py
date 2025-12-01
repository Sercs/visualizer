import torch
import torch.nn.functional as F
import numpy as np

class Trainer():
    def __init__(self, trainable, optimizer=None, dataset=None, loss_fn=None, interceptors=[]):
        self.trainable = trainable
        self.optimizer = optimizer
        self.dataset = dataset
        
        if self.dataset:
            self.x, self.y = self.dataset
            self.n_samples = self.dataset[0].shape[0]
            
        self.loss_fn = loss_fn
        self.n = self.trainable.n
        
        self.state = {'step' : 0,
                      'trainable' : self.trainable,
                      'optimizer' : self.optimizer,
                      'loss_fn' : self.loss_fn,
                      'dataset' : self.dataset,
                      'n' : self.trainable.n,
                      'data' : {},
                      'device' : list(self.trainable.parameters())[0].device}
        
        self.interceptors = interceptors
        self._fire_event('on_init')
        
    def _fire_event(self, event_name):
        for interceptor in self.interceptors:
            handler = getattr(interceptor, event_name, None)
            if handler:
                handler(self.state, self)
            
    def attach(self, interceptor):
        self.interceptors.append(interceptor)
        handler = getattr(interceptor, 'on_init', None)
        if handler:
            handler(self.state, self)

    def format_data(self):
        for interceptor in self.interceptors:
            handler = getattr(interceptor, 'on_format_data', None)
            if handler:
                handler(self.state, self)
        
    def get_data(self):
        return self.dataset

    def _sanitize_batch_sizes(self, batch_size):
        """
        Converts int, list, tuple, or np.ndarray into a Tensor of shape (N,)
        Returns: (is_variable_batch, batch_sizes_tensor, max_batch_size)
        """
        if batch_size is None:
            return False, None, None

        if isinstance(batch_size, int):
            return False, batch_size, batch_size
        
        if isinstance(batch_size, (list, tuple, np.ndarray)):
            bs_tensor = torch.tensor(batch_size, dtype=torch.long, device=self.state['device'])
        elif isinstance(batch_size, torch.Tensor):
            bs_tensor = batch_size.to(self.state['device'])
        else:
            raise ValueError(f"Unsupported batch_size type: {type(batch_size)}")
            
        if bs_tensor.shape[0] != self.n:
            raise ValueError(f"Length of batch_sizes ({bs_tensor.shape[0]}) must match number of networks ({self.n})")
            
        return True, bs_tensor, bs_tensor.max().item()

    def compute_loss(self, batch_size=None, random_batches=False, sample_idxs=None):
        d = self.state['device']
        if self.dataset is None:
            self._fire_event('before_forward')
            return self.trainable()
        else:
            idx = None
            is_variable = False
            
            if sample_idxs is not None:
                if not isinstance(sample_idxs, torch.Tensor):
                    idx = torch.tensor(sample_idxs, dtype=torch.long)
                else:
                    idx = sample_idxs
                
                idx = idx.to(self.x.device)
                if idx.dim() > 1:
                    is_variable = True
                    x_b, y_b = self.x[idx], self.y[idx] # (B, N, D)
                else:
                    x_b, y_b = self.x[idx], self.y[idx]
            
            elif batch_size is None:
                # Full dataset
                idx = torch.arange(0, self.n_samples)
                x_b, y_b = self.x, self.y
            
            else:
                is_variable, bs_val, max_b = self._sanitize_batch_sizes(batch_size)
                
                if not is_variable:

                    if random_batches:
                        idx = torch.randint(0, self.n_samples, (bs_val, self.n), device=self.x.device)
                        x_b, y_b = self.x[idx], self.y[idx]
                    else:
                        idx = torch.randint(0, self.n_samples, (bs_val,), device=self.x.device)
                        x_b, y_b = self.x[idx], self.y[idx]

                else:
                    row_indices = torch.arange(max_b, device=self.x.device).unsqueeze(1)
                    mask = row_indices < bs_val.to(self.x.device).unsqueeze(0)
                    
                    raw_idxs = torch.randint(0, self.n_samples, (max_b, self.n), device=self.x.device)

                    idx = torch.full_like(raw_idxs, -1)
                    idx[mask] = raw_idxs[mask]
                    
                    x_b = self.x[raw_idxs]
                    y_b = self.y[raw_idxs]

            #print(batch_size)
            if not is_variable:
                if x_b.dim() == 2:
                    x_b = x_b.unsqueeze(1)
                if y_b.dim() == 2:
                    y_b = y_b.unsqueeze(1).repeat((1, self.n, 1))  
            if idx is not None:

                if idx.dim() == 1:
                     idx_expanded = idx.unsqueeze(1).repeat(1, self.n)
                     self.state['idxs'] = idx_expanded
                else:
                     self.state['idxs'] = idx
            x_b, y_b, idx = x_b.to(d), y_b.to(d), idx.to(d)
            
            self.state['x'], self.state['y'] = x_b, y_b 
            
            self._fire_event('before_forward')
            
            y_hat = self.trainable(x_b)

            loss = self.loss_fn(y_hat, y_b, idxs=idx)
            
            self.state['loss'] = loss.clone().detach()
            return loss
    
    # though technically error
    def compute_accuracy(self, batch_size=None, boundary=0.5, prob=False, sample_idxs=None):
        d = self.state['device']
        with torch.no_grad():

            idx = None
            is_variable = False
            
            if sample_idxs is not None:
                if not isinstance(sample_idxs, torch.Tensor):
                    idx = torch.tensor(sample_idxs, dtype=torch.long)
                else:
                    idx = sample_idxs
                idx = idx.to(self.x.device)
                if idx.dim() > 1:
                    is_variable = True
                    x_b, y_b = self.x[idx], self.y[idx]
                else:
                    x_b, y_b = self.x[idx], self.y[idx]

            elif batch_size is None:
                # Full dataset
                idx = torch.arange(0, self.n_samples)
                x_b, y_b = self.x, self.y

            else:
                is_variable, bs_val, max_b = self._sanitize_batch_sizes(batch_size)
                if not is_variable:
                    idx = torch.randint(0, self.n_samples, (bs_val,), device=self.x.device)
                    x_b, y_b = self.x[idx], self.y[idx]
                else:
                    row_indices = torch.arange(max_b, device=self.x.device).unsqueeze(1)
                    mask = row_indices < bs_val.unsqueeze(0)
                    raw_idxs = torch.randint(0, self.n_samples, (max_b, self.n), device=self.x.device)
                    idx = torch.full_like(raw_idxs, -1)
                    idx[mask] = raw_idxs[mask]
                    x_b, y_b = self.x[raw_idxs], self.y[raw_idxs]

            if not is_variable:
                x_b = x_b.unsqueeze(1)
                y_b = y_b.unsqueeze(1).repeat((1, self.n, 1))
                
            x_b, y_b, idx = x_b.to(d), y_b.to(d), idx.to(d)
            if prob: 
                y_hat = F.sigmoid(self.trainable(x_b))
            else:
                y_hat = self.trainable(x_b)
                
            y_hat_thr = y_hat - boundary
            y_signed = 2 * y_b - 1 #if y_b.min() == 0 else y_b
            raw_acc = (~((y_hat_thr * y_signed) > 0)).float() # it's error surface

            if idx is not None and idx.dim() > 1:
                
                mask = (idx != -1).float().unsqueeze(-1)

                accuracy = (raw_acc * mask).sum(0) / (mask.sum(0) + 1e-8)
                accuracy = accuracy.squeeze(1)
            else:
                accuracy = raw_acc.mean(0).squeeze(1)
                
        return accuracy

    def _get_coords(self, param_idx=None):
        if hasattr(self.trainable, 'weights'):

            if param_idx is None:
                param_idx = (slice(None), 0)

            w = self.trainable.weights
            return w[param_idx + (0,)].clone().cpu().detach().numpy(), w[param_idx + (1,)].clone().cpu().detach().numpy()

        else:
            p = self.trainable.params
            return p[:, 0].clone().detach().numpy(), p[:, 1].clone().detach().numpy()
        
    def step(self, batch_size=None, random_batches=False):
        self.optimizer.zero_grad()
        loss = self.compute_loss(batch_size=batch_size, random_batches=random_batches)
        
        self._fire_event('after_forward')
        
        loss.sum().backward()
        
        self._fire_event('before_step')
        self.optimizer.step()
        self._fire_event('after_step')        

    def accuracy(self, batch_size=None, param_idx=None, boundary=0.5, prob=False, sample_idxs=None):
        x, y = self._get_coords(param_idx)
        with torch.no_grad():
            z = self.compute_accuracy(batch_size, boundary, prob, sample_idxs=sample_idxs).cpu().detach().numpy()
        return x, y, z

    def surface(self, batch_size=None, param_idx=None, sample_idxs=None):
        x, y = self._get_coords(param_idx)
        with torch.no_grad():
            z = self.compute_loss(batch_size=batch_size, sample_idxs=sample_idxs).cpu().detach().numpy()
            
        return x, y, z
                
    def trajectories(self, n_steps, batch_size=None, param_idx=None, sample_idxs=None):
        xs = np.zeros((n_steps+1, self.n))
        ys = np.zeros((n_steps+1, self.n))
        zs = np.zeros((n_steps+1, self.n))
        
        # Initial State
        x, y, z = self.surface(batch_size=None, param_idx=param_idx, sample_idxs=sample_idxs)
        xs[0], ys[0], zs[0] = x, y, z
        
        for step in range(1, n_steps+1):
            self.step(batch_size)
            
            # Record State (Always evaluate Z on full dataset for visual consistency)
            x, y, z = self.surface(batch_size=None, param_idx=param_idx, sample_idxs=sample_idxs)
            xs[step], ys[step], zs[step] = x, y, z
            
        return xs.T, ys.T, zs.T
    
    def fit(self, n_steps, batch_size=None, random_batches=False, format_on_finish=True):
        self._fire_event('before_train')
        for _ in range(n_steps):
            self.step(batch_size, random_batches)
            self.state['step'] += 1
        self._fire_event('after_train')
        if format_on_finish:
            self._fire_event('on_format_data')
        return self.state
    
    def get_dataset_points(self, split_by_class=True, sample_idxs=None, invert_idxs=False):
            """
            Returns training data formatted for scatter plotting.
            Handles single-sample cases correctly.
            """
            if self.dataset is None: 
                return None if not split_by_class else {}
    
            if sample_idxs is not None:
                if not isinstance(sample_idxs, torch.Tensor):
                    idxs = torch.tensor(sample_idxs, dtype=torch.long, device=self.x.device)
                    if idxs.ndim == 0: idxs = idxs.unsqueeze(0)
                else:
                    idxs = sample_idxs.to(self.x.device)
    
                if (idxs == -1).any():
                    idxs = idxs[idxs != -1]
    
                if invert_idxs:
                    mask = torch.ones(self.n_samples, dtype=torch.bool, device=self.x.device)
                    mask[idxs] = False
                    x_subset, y_subset = self.x[mask], self.y[mask]
                else:
                    x_subset, y_subset = self.x[idxs], self.y[idxs]
            else:
                x_subset, y_subset = self.x, self.y
    

            x_np = x_subset.detach().cpu().numpy()

            if x_np.ndim == 1:
                x_np = x_np.reshape(1, -1)

            y_np = y_subset.detach().cpu().numpy().reshape(-1)
            
            if x_np.size == 0:
                 return None if not split_by_class else {}
    

            if x_np.shape[1] == 1:
                if split_by_class:
                    return {'data': (x_np.flatten(), y_np.flatten())}
                return x_np.flatten(), y_np.flatten(), None
                
            elif x_np.shape[1] == 2:
                if split_by_class:
                    classes = np.unique(y_np)
                    points_by_class = {}
                    for c in classes:
                        mask = (y_np == c)

                        points_by_class[c] = (x_np[mask, 0], x_np[mask, 1])
                    return points_by_class
                    
                return x_np[:, 0], x_np[:, 1], y_np
                
            return None if not split_by_class else {}
        
    def evaluate_grid(self, bounds, resolution=50, probs=True):
            device = next(self.trainable.parameters()).device
            
            x_r = torch.linspace(bounds[0][0], bounds[0][1], resolution, device=device)
            y_r = torch.linspace(bounds[1][0], bounds[1][1], resolution, device=device)
            grid_x, grid_y = torch.meshgrid(x_r, y_r, indexing='xy')
            
            flat_inputs = torch.stack((grid_x.flatten(), grid_y.flatten()), dim=1)
            model_inputs = flat_inputs.unsqueeze(1).expand(-1, self.trainable.n, -1)
            
            with torch.no_grad():
                output = self.trainable(model_inputs).squeeze(-1) # (Pixels, N)
                
                if probs:
                    output = torch.sigmoid(output)
                    
                preds = output.cpu()
    
            Z = preds.T.reshape(self.trainable.n, resolution, resolution)
            
            return grid_x.cpu().numpy(), grid_y.cpu().numpy(), Z.numpy()