import torch
import torch.nn as nn
import numpy as np

class Interceptor():
    def on_init(self, state, trainer): pass
    def on_format_data(self, state, trainer): pass
    def before_train(self, state, trainer): pass # mostly init stuff
    def before_epoch(self, state, trainer): pass
    def before_forward(self, state, trainer): pass
    def after_forward(self, state, trainer): pass
    def before_step(self, state, trainer): pass # modifying or record x, y
    def after_step(self, state, trainer): pass  # stats
    def after_epoch(self, state, trainer): pass

class TrajectoryTracker(Interceptor):
    def __init__(self, surface='loss', key=None, sample_idxs=None, boundary=0.5, prob=False):
        assert surface in ['loss', 'accuracy', 'acc'], f"Expected surface as either 'loss', 'accuracy' or 'acc', got: {surface}"
        self.surface = surface
        if key is None:
            self.key = surface
        else:
            self.key = key
        self.sample_idxs = sample_idxs
        self.boundary = boundary
        self.prob = prob

    def _record(self, state, trainer):
        x, y = trainer._get_coords()
        with torch.no_grad():
            if self.surface == 'loss':
                z = trainer.compute_loss(batch_size=None, sample_idxs=self.sample_idxs).detach().cpu().numpy()
            else:
                z = trainer.compute_accuracy(batch_size=None, sample_idxs=self.sample_idxs, boundary=self.boundary, prob=self.prob).detach().cpu().numpy()
        state['data'][self.key].append((x, y, z))

    def on_init(self, state, trainer):
        state['data'][self.key] = []
        self._record(state, trainer)
    # deprecated in favour of on_format_data
    # on_format_data allows for tracking over multiple fits and then calling trainer.format_data for easy plotting
    # def after_train(self, state, trainer):
    #     state['data'][self.key] = np.array(state['data'][self.key]).transpose(2, 1, 0) # easy to plot shape
    
    def on_format_data(self, state, trainer):
        state['data'][self.key] = np.array(state['data'][self.key]).transpose(2, 1, 0) # easy to plot shape
    
    def after_step(self, state, trainer):
        self._record(state, trainer)
        
class LpMetric(Interceptor):
    def __init__(self, p=2, accumulate=True, key=None, eps=1e-8):
        self.p = p
        
        buf = 'step'
        if accumulate:
            buf = 'path'
        
        if key is None:
            self.key = f'l{p}_'+buf
        else:
            self.key = key
        
        self.eps = eps
        self.prev_params = None
        self.accumulate = accumulate

    def _get_flat_params(self, trainer):
        tensors = []
        for name, param in trainer.trainable.named_parameters():
            flat = param.detach().reshape(param.shape[0], -1)
            tensors.append(flat)
        return torch.cat(tensors, dim=1)
        
    def on_init(self, state, trainer):
        state['data'][self.key] = [np.zeros(trainer.n)]
        self.prev_params = self._get_flat_params(trainer)
    
    def after_step(self, state, trainer):
        curr_params = self._get_flat_params(trainer)
        
        diff = curr_params - self.prev_params
        if self.p == 0:
            dist = (diff.abs() > self.eps).sum(dim=1).float()
        elif self.p == float('inf') or self.p == 'inf':
            dist = diff.abs().max(dim=1).values
        else:
            dist = torch.norm(diff, p=self.p, dim=1)
            
        if not self.accumulate:
            state['data'][self.key].append(dist.cpu().numpy())
        else:
            prev =  state['data'][self.key][-1]
            state['data'][self.key].append(np.asarray(prev)+dist.cpu().numpy())

        self.prev_params = curr_params
        
    def on_format_data(self, state, trainer):
        state['data'][self.key] = np.array(state['data'][self.key]).T
        
class LpMinMetric(Interceptor):
    def __init__(self, p=2, key=None, eps=1e-8):
        self.p = p
        
        buf = 'min'
        
        if key is None:
            self.key = f'l{p}_'+buf
        else:
            self.key = key
        
        self.eps = eps
        self.init_params = None


    def _get_flat_params(self, trainer):
        tensors = []
        for name, param in trainer.trainable.named_parameters():
            flat = param.detach().reshape(param.shape[0], -1)
            tensors.append(flat)
        return torch.cat(tensors, dim=1)
        
    def on_init(self, state, trainer):
        state['data'][self.key] = [np.ones(trainer.n)*self.eps] # avoid division by 0 error when calc ineff
        self.init_params = self._get_flat_params(trainer)
    
    def after_step(self, state, trainer):
        curr_params = self._get_flat_params(trainer)
        
        diff = curr_params - self.init_params
        if self.p == 0:
            dist = (diff.abs() > self.eps).sum(dim=1).float()
        elif self.p == float('inf') or self.p == 'inf':
            dist = diff.abs().max(dim=1).values
        else:
            dist = torch.norm(diff, p=self.p, dim=1)

        state['data'][self.key].append(dist.cpu().numpy())
        
    def on_format_data(self, state, trainer):
        state['data'][self.key] = np.array(state['data'][self.key]).T
        
class SampleLpMetric(Interceptor):
    def __init__(self, n_samples, p=2, accumulate=True, key='investment', eps=1e-8):
        self.n_samples = n_samples
        self.p = p
        self.key = key
        self.eps = eps # Added missing eps definition

        self.prev_params = None
        self.accumulate = accumulate
        
    def _get_flat_params(self, trainer):
        tensors = []
        for name, param in trainer.trainable.named_parameters():
            flat = param.detach().reshape(param.shape[0], -1)
            tensors.append(flat)
        return torch.cat(tensors, dim=1)
    
    def on_init(self, state, trainer):
        state['data'][self.key] = [np.zeros((trainer.n, trainer.n_samples))]
        self.prev_params = self._get_flat_params(trainer)
        
    def after_step(self, state, trainer):
        curr_params = self._get_flat_params(trainer)      
        diff = curr_params - self.prev_params
        
        if self.p == 0:
            dist = (diff.abs() > self.eps).sum(dim=1).float()
        elif self.p == float('inf') or self.p == 'inf':
            dist = diff.abs().max(dim=1).values
        else:
            dist = torch.norm(diff, p=self.p, dim=1)

        samplewise_dist = torch.zeros((trainer.n, trainer.n_samples), device=state['device'])
        
        idxs = state.get('idxs')

        if idxs is not None:
            if idxs.dim() == 1:
                idxs = idxs.unsqueeze(1).repeat(1, trainer.n)
            
            for i in range(trainer.n):
                network_idxs = idxs[:, i]
            
                valid_mask = network_idxs != -1
                valid_samples = network_idxs[valid_mask]
                

                if len(valid_samples) > 0:
                    samplewise_dist[i, valid_samples] += dist[i]
        
        current_val = samplewise_dist.cpu().numpy()

        if not self.accumulate:
            state['data'][self.key].append(current_val)
        else:
            prev = state['data'][self.key][-1]
            state['data'][self.key].append(np.asarray(prev) + current_val)

        self.prev_params = curr_params
        
    def on_format_data(self, state, trainer):
        state['data'][self.key] = np.array(state['data'][self.key]).transpose(1, 0, 2)