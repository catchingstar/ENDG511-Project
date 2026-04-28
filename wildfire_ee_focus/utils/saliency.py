"""Convert saliency heatmaps into crop coordinates for focus mode."""

import torch


def get_crop_from_heatmap(heatmap, original_img, crop_size=96):
    """
    Input: heatmap (B, 1, H, W)
    Returns: Cropped tensor (B, 3, crop_size, crop_size)
    """
    B, _, H, W = original_img.shape
    # Find max activation coordinates
    flat_hm = heatmap.view(B, -1)
    max_idx = torch.argmax(flat_hm, dim=1)
    
    hm_h, hm_w = heatmap.shape[2:]
    y_idx = (max_idx // hm_w).float()
    x_idx = (max_idx % hm_w).float()
    
    # Scale to original dimensions
    center_y = (y_idx / hm_h) * H
    center_x = (x_idx / hm_w) * W
    
    crops = []
    for i in range(B):
        y1 = int(torch.clamp(center_y[i] - crop_size//2, 0, H - crop_size))
        x1 = int(torch.clamp(center_x[i] - crop_size//2, 0, W - crop_size))
        crops.append(original_img[i, :, y1:y1+crop_size, x1:x1+crop_size])
        
    return torch.stack(crops)


def _main() -> None:
    b, _, h, w = 2, 3, 64, 64
    hm = torch.rand(b, 1, 16, 16)
    img = torch.rand(b, 3, h, w)
    crops = get_crop_from_heatmap(hm, img, crop_size=32)
    print("crops:", tuple(crops.shape))


if __name__ == "__main__":
    _main()
