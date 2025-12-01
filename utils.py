import numpy as np
import torch
import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

def plot_hard_boundary(ax, grid_x, grid_y, Z, cmaps, alpha=0.8):
    if Z.ndim == 2:

        p1 = Z
        p0 = 1.0 - p1

        Z = np.stack([p0, p1], axis=-1)
    elif Z.shape[-1] == 1:

        p1 = Z.squeeze(-1)
        p0 = 1.0 - p1
        Z = np.stack([p0, p1], axis=-1)

    winner_idx = np.argmax(Z, axis=-1)
    confidence = np.max(Z, axis=-1)

    n_classes = Z.shape[-1]
    min_conf = 1.0 / n_classes

    norm_conf = (confidence - min_conf) / (1.0 - min_conf)
    norm_conf = np.clip(norm_conf, 0, 1)

    img_rgba = np.zeros((Z.shape[0], Z.shape[1], 4))
    
    for c in range(n_classes):
        mask = (winner_idx == c)
        if not np.any(mask): continue

        if c < len(cmaps):
            cmap = plt.get_cmap(cmaps[c])
        else:
            cmap = plt.get_cmap('gray') # Fallback

        class_conf = norm_conf[mask]
        img_rgba[mask] = cmap(class_conf)


    extent = [grid_x.min(), grid_x.max(), grid_y.min(), grid_y.max()]
    
    ax.imshow(
        img_rgba,
        extent=extent, 
        origin='lower', 
        aspect='auto',
        alpha=alpha,
        interpolation='bilinear'
    )
    
def plot_decision(ax, grid_x, grid_y, Z, color='k', alpha=1.0):
    """
    Plots the decision space for a SINGLE particle.
    
    Args:
        ax: Matplotlib axis
        grid_x, grid_y, Z: Outputs from evaluate_grid (Z is 2D: Res x Res)
        color: Color of the boundary line
        alpha: Transparency of the decision region
    """
    # 1. The Decision REGION (Color)
    # We use contourf to fill the space. 
    # levels=100 gives a smooth gradient.
    # vmin=0, vmax=1 ensures the colormap is fixed to probability range.
    # cmap='bwr' (Blue-White-Red) is standard for binary classification.
    ax.contourf(grid_x, grid_y, Z, levels=1000, cmap='coolwarm', alpha=alpha, vmin=0, vmax=1)

    # 2. The Decision BOUNDARY (Line)
    # We draw a single line where Z == 0.5 (Probability) or Z == 0 (Logits)
    # If Z is probabilities (0-1), threshold is 0.5
    # If Z is logits (-inf to inf), threshold is 0.0
    threshold = 0.5 if (Z.min() >= 0 and Z.max() <= 1) else 0.0
    
    ax.contour(grid_x, grid_y, Z, levels=[threshold], colors='k', linewidths=2)
    
def normalize_metric(data, dim=None):
    """(Same helper as before)"""
    eps = 1e-8
    if dim == None:
        return (data - data.min()) / (data.max() - data.min() + eps)
    else:
        mn = data.min(axis=dim, keepdims=True)
        mx = data.max(axis=dim, keepdims=True)
        return (data - mn) / (mx - mn + eps)
    return data
    
def plot_metric_segments(ax, trajectories, metric_values, dim=None, cmap=None, linewidth=2, alpha=1.0):
    """
    Plots trajectories colored by a metric.
    
    Args:
        ax: Matplotlib axis
        trajectories: (N, 2, T_Points)
        metric_values: (N, T_Metric_Values)
        cmap: A matplotlib Colormap object (e.g. plt.get_cmap('plasma')) 
              OR a list/tuple of Colormap objects with length N.
    """

    if cmap is None:
        cmap = plt.get_cmap('plasma')

    n_particles = trajectories.shape[0]

    if isinstance(cmap, (list, tuple, np.ndarray)):
        if len(cmap) != n_particles:
            raise ValueError(f"Colormap list length ({len(cmap)}) must match n_particles ({n_particles})")
        cmaps = cmap
    else:
        cmaps = [cmap] * n_particles

    n_segments = trajectories.shape[2] - 1
    
    # metrics are initialized with zeros
    aligned_metric = metric_values[:, 1:]
    

    if aligned_metric.shape[1] < n_segments:
         raise ValueError(f"Data Starvation: Traj has {n_segments} segments, but metric only has {aligned_metric.shape[1]} values after shift.")

    c_vals = aligned_metric[:, :n_segments]

    c_norm = normalize_metric(c_vals, dim=dim)
    
    lines = []
    
    for i in range(n_particles):
        x = trajectories[i, 0, :]
        y = trajectories[i, 1, :]
        

        points = np.array([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        

        lc = LineCollection(segments, cmap=cmaps[i], norm=plt.Normalize(0, 1))
        lc.set_array(c_norm[i])
        lc.set_linewidth(linewidth)
        lc.set_alpha(alpha)
        
        ax.add_collection(lc)
        lines.append(lc)
        
    return lines

# Gemini 2.5 pro based on above
def plot_metric_segments_3d(ax, trajectories, metric_values, dim=None, cmap=None, linewidth=2, alpha=1.0, **kwargs):
    """
    Plots 3D trajectories colored by a metric.
    
    Args:
        ax: Matplotlib 3D axis
        trajectories: (N, 3, T_Points)  <-- Changed to 3 dimensions
        metric_values: (N, T_Metric_Values)
        cmap: A matplotlib Colormap object OR a list/tuple of Colormaps with length N.
        **kwargs: Passed to Line3DCollection (e.g., rasterized=True)
    """
    
    # Default fallback
    if cmap is None:
        cmap = plt.get_cmap('plasma')

    n_particles = trajectories.shape[0]

    # 1. Handle Colormap Input (Same logic as 2D)
    if isinstance(cmap, (list, tuple, np.ndarray)):
        if len(cmap) != n_particles:
            raise ValueError(f"Colormap list length ({len(cmap)}) must match n_particles ({n_particles})")
        cmaps = cmap
    else:
        cmaps = [cmap] * n_particles

    # 2. Align Metric with Segments (Same logic as 2D)
    n_segments = trajectories.shape[2] - 1
    
    aligned_metric = metric_values[:, 1:]
    
    if aligned_metric.shape[1] < n_segments:
         raise ValueError(f"Data Starvation: Traj has {n_segments} segments, but metric has {aligned_metric.shape[1]}")

    c_vals = aligned_metric[:, :n_segments]

    # 3. Normalize (Assumes external function 'normalize_metric' exists)
    # If you don't have this function, replace with simple min/max normalization
    c_norm = normalize_metric(c_vals, dim=dim) 
    
    # 4. Plot Loop
    lines = []
    
    for i in range(n_particles):
        x = trajectories[i, 0, :]
        y = trajectories[i, 1, :]
        z = trajectories[i, 2, :] # <--- Extract Z
        
        # Create segments (x0,y0,z0) -> (x1,y1,z1)
        # Reshape to (-1, 1, 3) for 3D coords
        points = np.array([x, y, z]).T.reshape(-1, 1, 3) 
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        
        # Use Line3DCollection
        lc = Line3DCollection(segments, cmap=cmaps[i], norm=plt.Normalize(0, 1), **kwargs)
        
        lc.set_array(c_norm[i])
        lc.set_linewidth(linewidth)
        lc.set_alpha(alpha)
        
        ax.add_collection3d(lc) # <--- 3D specific add
        lines.append(lc)
        
    return lines

def plot_binary_boundaries(ax, x, y, z, cmaps={}, extent=None, boundary=0.5, boundary_width=0.5, prob=False, alpha=0.95):
    if not cmaps:
        cmaps = [plt.get_cmap('Reds'), 
                 plt.get_cmap('Blues')]
    img = np.zeros((*(z.shape), 4))
    
    if prob:
        z = 1 / (1 + np.exp(-z))
    # if normalization == 'global':
    #     class_1_max = conf[]

    mask = z < boundary
    conf = (z*mask) - boundary
    norm = plt.Normalize(0., np.abs(conf[mask]).max())
    img[mask] = cmaps[0](norm(np.abs(conf[mask])))
    
    mask = z >= boundary
    conf = z*mask - boundary
    norm = plt.Normalize(0., np.abs(conf[mask]).max())
    img[mask] = cmaps[1](norm(conf[mask]))
    
    if extent is None:
        extent = [x.min(), x.max(), y.min(), y.max()]
    else:
        extent_x = np.asarray(extent[0])
        extent_y = np.asarray(extent[1])
        extent = [extent_x.min(), extent_x.max(), 
                  extent_y.min(), extent_y.max()]
    threshold = boundary
    ax.contour(x, y, z, levels=[threshold], colors='k', linewidths=boundary_width)
    ax.imshow(
        img,
        extent=extent, 
        origin='lower', 
        aspect='auto',
        alpha=alpha,
        interpolation='bicubic'
    )
    return img

### Gemini-2.5 Pro ##
def plot_shaded_classes(ax, x, y, investment=None, cmaps=None, normalization='global', 
                        c_min=0.0, c_max=1.0, hide_min=False, s=10, 
                        edgewidth=None, edgecolor=None,
                        # --- NEW ARGUMENTS ---
                        min_alpha=0.0,
                        base_alpha=1.0,
                        min_linewidth=0.0,
                        rasterized=False): 
    """
    Plots scatter points colored by class. 
    If 'investment' is provided, shades points by intensity and allows 
    conditioning alpha/linewidth based on the investment magnitude.
    """
    # 1. Sanitization
    if isinstance(x, torch.Tensor): x = x.detach().cpu().numpy()
    if isinstance(y, torch.Tensor): y = y.detach().cpu().numpy().squeeze()
    if investment is not None and isinstance(investment, torch.Tensor): 
        investment = investment.detach().cpu().numpy()
    
    classes = np.unique(y)
    
    # 2. Global Bounds
    if investment is not None and normalization == 'global':
        d_min, d_max = np.min(investment), np.max(investment)
    
    for i, c in enumerate(classes):
        mask = (y == c)
        x_curr = x[mask]
        
        if len(x_curr) == 0: continue

        # --- MODE A: SOLID COLOR (No Investment Metric) ---
        if investment is None:
            color = cmaps[i](c_max)
            # Apply base_alpha to solid mode as well for consistency
            color = list(color) 
            color[3] = base_alpha
            
            ax.scatter(x_curr[:, 0], x_curr[:, 1], 
                       color=color,
                       label=f'Class {int(c)}', 
                       s=s, 
                       edgecolor=edgecolor,
                       linewidth=edgewidth,
                       rasterized=rasterized)
            
        # --- MODE B: SHADED (Investment Metric) ---
        else:
            inv_curr = investment[mask]
            
            # Determine data bounds
            if normalization == 'global':
                batch_min, batch_max = d_min, d_max
            else: # per_class
                batch_min, batch_max = np.min(inv_curr), np.max(inv_curr)

            # Normalize Data (0.0 - 1.0)
            denom = (batch_max - batch_min) if (batch_max - batch_min) > 1e-8 else 1.0
            data_norm = (inv_curr - batch_min) / denom
            data_norm = np.clip(data_norm, 0.0, 1.0)
            
            # Re-Map to Colormap Range [c_min, c_max]
            color_indices = data_norm * (c_max - c_min) + c_min
            
            # Get Colors
            colors = cmaps[i](color_indices) 
            
            # --- UPDATED LOGIC START ---
            
            # 1. Apply Base Alpha (for the 'visible' points)
            colors[:, 3] = base_alpha 

            # 2. Initialize Linewidths
            # If edgewidth is None, we pick a standard default (1.0) for the array calculation
            default_lw = edgewidth if edgewidth is not None else 1.0
            lw_array = np.full(len(x_curr), default_lw)

            # 3. Apply Conditional Styling (The "Invisible" Logic)
            if hide_min:
                # Define the condition for "low investment/invisible"
                invisible_mask = data_norm <= 1e-4
                
                # Apply conditioned alpha
                colors[invisible_mask, 3] = min_alpha
                
                # Apply conditioned linewidth
                # This helps reduce visual clutter from faint points
                lw_array[invisible_mask] = min_linewidth
            
            # --- UPDATED LOGIC END ---

            ax.scatter(x_curr[:, 0], x_curr[:, 1], 
                       c=colors, 
                       label=f'Class {int(c)}', 
                       s=s, 
                       edgecolor=edgecolor,
                       linewidths=lw_array,
                       rasterized=rasterized) # Note: changed from linewidth to linewidths

# Gemini 2.5 Pro
def plot_classified_points(
    ax,
    points=None,
    highlighted_points=None,
    cmaps=None,
    shades=[2, 8],
    n_bins=10,
    s=10,
    edgewidth=None,
    edgecolor=None,
    alpha_p=0.8,
    edgewidth_h=None,
):
    """
    Args:
        ax: Matplotlib axis.
        points (dict): {class: (x, y)} generic data.
        highlighted_points (dict): {class: (x, y)} emphasized data.
        cmaps (list): List of cmap objects or strings (e.g., ['Blues', 'Reds']).
        shades (dict): Integer indices to select specific saturation from the bins.
        n_bins (int): How many discrete steps to break the colormap into.
        s (int): Marker size.
    """
    points = points if points is not None else {}
    highlighted_points = highlighted_points if highlighted_points is not None else {}
    
    # 1. Default Colormaps if user provides None
    if cmaps is None:
        cmaps = ['Blues', 'Oranges', 'Greens', 'Purples', 'Greys']

    # 2. Get union of all classes to ensure consistent color assignment
    all_classes = sorted(list(set(points.keys()) | set(highlighted_points.keys())))

    for i, c in enumerate(all_classes):
        # 3. Cycle through the provided cmaps
        raw_cmap = cmaps[i % len(cmaps)]
        
        # If string, convert to object; if object, use as is
        if isinstance(raw_cmap, str):
            raw_cmap = plt.get_cmap(raw_cmap)
            
        # 4. Discretize the colormap to n_bins (The 'Control' Step)
        # This ensures 'Blues' becomes a bucket of 10 distinct colors
        # equivalent to plt.get_cmap('Blues', 10)
        cmap_discrete = raw_cmap.resampled(n_bins)

        # 5. Select specific shades
        c_reg = cmap_discrete(shades[0])
        c_high = cmap_discrete(shades[1])

        # --- Plot Regular Points ---
        if c in points and points[c] is not None:
            x, y = points[c]
            # Handle scalars (x=1.0) vs Arrays (x=[1,2])
            x = np.atleast_1d(x)
            y = np.atleast_1d(y)
            
            if x.size > 0:
                ax.scatter(x, y, color=c_reg, 
                           edgecolors=edgecolor,
                           linewidth=edgewidth, 
                           alpha=alpha_p,
                           label=f'Class {c}', s=s)

        # --- Plot Highlighted Points ---
        if c in highlighted_points and highlighted_points[c] is not None:
            x, y = highlighted_points[c]
            x = np.atleast_1d(x)
            y = np.atleast_1d(y)
            
            if x.size > 0:
                # Added edgecolors to make highlighted points pop distinctively
                ax.scatter(x, y, color=c_high, s=s, 
                           edgecolors=edgecolor,
                           linewidth=edgewidth_h, 
                           label=f'_Class {c} High')


# Gemini-2.5 Pro
def add_custom_legend(ax, labels, colors, markers=None, linestyles=None, linewidth=1, markersize=5, title=None, loc='best'):
    """
    Creates a custom legend with specific colors/markers that are independent of the plotted data.
    
    Args:
        ax: The axis to add the legend to.
        labels: List of string labels.
        colors: List of colors (hex, string, or rgba).
        markers: String or List of marker styles (e.g., 'o', 'x', 's'). 
                 If 'None', it creates a line or patch.
        linestyles: String or List of linestyles (e.g., '-', '--'). 
                    Use 'None' for scatter points.
        title: Legend title.
        loc: Location string.
    """
    handles = []
    
    if linestyles is None:
        linewidth = 0
    if markers is None:
        markersize = 0
    
    # Ensure markers/linestyles are lists for iteration if single values provided
    if not isinstance(markers, list): markers = [markers] * len(labels)
    if not isinstance(linestyles, list): linestyles = [linestyles] * len(labels)
    
    for label, color, marker, ls in zip(labels, colors, markers, linestyles):
        
        # Create the Proxy Artist
        # This creates a Line2D object in memory, but doesn't add it to the axes data.
        handle = Line2D([0], [0], 
                        color=color,         # The solid color
                        marker=marker,       # The shape
                        linestyle=ls,        # Line style
                        linewidth=linewidth,
                        label=label, 
                        markersize=markersize)
        handles.append(handle)
        
    # Add to legend
    ax.legend(handles=handles, title=title, loc=loc)