"""
Explainable AI (XAI) - Grad-CAM Implementation for PyTorch Models
Extracts gradient-weighted class activation maps from convolutional layers.
"""

from typing import Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping)
    Visualizes regions of the input image that heavily influenced the neural network's decision.
    """
    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()

        # If target layer is not explicitly provided, find the last Conv2d layer
        if target_layer is None:
            target_layer = self._find_last_conv_layer(model)
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _find_last_conv_layer(self, model: nn.Module) -> nn.Module:
        """Finds the last Conv2d layer in the model hierarchy."""
        for module in reversed(list(model.modules())):
            if isinstance(module, nn.Conv2d):
                return module
        raise ValueError("Could not automatically locate a Conv2d layer in the model.")

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generates Grad-CAM heatmap for a single input image tensor.
        input_tensor: shape (1, 3, H, W)
        Returns:
            heatmap: 2D float array in [0, 1] matching (H, W)
            predicted_class_idx: int
            confidence: float
        """
        self.model.zero_grad()
        output = self.model(input_tensor)
        probabilities = F.softmax(output, dim=1).squeeze(0)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(probabilities).item())
        confidence = float(probabilities[target_class_idx].item())

        score = output[0, target_class_idx]
        score.backward(retain_graph=True)

        # Global average pooling of gradients
        # Gradients shape: (1, C, H', W')
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        # Weighted combination of forward activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        # Apply ReLU to focus only on positive contributions
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        # Resize heatmap to match input tensor resolution
        _, _, H, W = input_tensor.shape
        heatmap = cv2.resize(cam, (W, H), interpolation=cv2.INTER_LINEAR)
        return heatmap, target_class_idx, confidence

    @staticmethod
    def overlay_heatmap(
        original_image: Image.Image,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Overlays the normalized heatmap onto the original image.
        Returns:
            color_heatmap: PIL Image of the heatmap
            overlay_image: PIL Image of the original image blended with the heatmap
        """
        # Ensure original image is RGB and matches heatmap size
        W, H = heatmap.shape[1], heatmap.shape[0]
        orig_resized = original_image.convert("RGB").resize((W, H))
        orig_np = np.array(orig_resized)

        # Generate color heatmap using OpenCV colormap
        heatmap_uint8 = np.uint8(255 * heatmap)
        color_heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
        color_heatmap_rgb = cv2.cvtColor(color_heatmap_bgr, cv2.COLOR_BGR2RGB)

        # Weighted blend
        overlay = np.float32(color_heatmap_rgb) * alpha + np.float32(orig_np) * (1.0 - alpha)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        return Image.fromarray(color_heatmap_rgb), Image.fromarray(overlay)
