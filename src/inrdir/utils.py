from pathlib import Path

import scipy.ndimage as ndi
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import yaml


def pixel_coords_to_norm(pixel_coords, img_shape: tuple):
    if isinstance(pixel_coords, np.ndarray):
        img_shape = np.array(img_shape)
    elif isinstance(pixel_coords, torch.Tensor):
        img_shape = torch.tensor(img_shape).to(pixel_coords.device)
    else:
        raise TypeError("pixel_coords must be a numpy array or a torch tensor")

    normalized_coords = pixel_coords / (img_shape - 1) * 2 - 1
    return normalized_coords


def norm_to_voxel_coords(normalized_coords, img_shape: tuple):
    if isinstance(normalized_coords, np.ndarray):
        img_shape = np.array(img_shape)
    elif isinstance(normalized_coords, torch.Tensor):
        img_shape = torch.tensor(img_shape).to(normalized_coords.device)
    else:
        raise TypeError("normalized_coords must be a numpy array or a torch tensor")

    voxel_coords = (normalized_coords + 1) / 2 * (img_shape - 1)
    return voxel_coords


def compute_landmark_distance(
    predicted_landmarks: torch.Tensor,
    gt_landmarks: torch.Tensor,
    img_shape: tuple,
    img_spacing: tuple,
    snap_to_voxel: bool = True,
):
    pred_voxel_coords = norm_to_voxel_coords(predicted_landmarks, img_shape)
    gt_voxel_coords = norm_to_voxel_coords(gt_landmarks, img_shape)

    if snap_to_voxel:
        pred_voxel_coords = torch.round(pred_voxel_coords)
        gt_voxel_coords = torch.round(gt_voxel_coords)

    img_spacing = torch.tensor(img_spacing).to(predicted_landmarks.device)

    pred_mm = pred_voxel_coords * img_spacing
    gt_mm = gt_voxel_coords * img_spacing

    dists = torch.norm(pred_mm - gt_mm, dim=-1)

    return dists.mean(), dists.std()


def make_coordinate_tensor(dims=(28, 28, 28), flatten=True):
    """Make a coordinate tensor."""

    coordinate_tensor = [torch.linspace(-1, 1, dims[i]) for i in range(3)]
    coordinate_tensor = torch.meshgrid(*coordinate_tensor, indexing="ij")
    coordinate_tensor = torch.stack(coordinate_tensor, dim=3)
    if flatten:
        coordinate_tensor = coordinate_tensor.view([np.prod(dims), 3])

    return coordinate_tensor


def inr_to_dense_dvf(
    model: torch.nn.Module,
    image_shape: tuple[int, int, int],
    device: str | int,
    chunks: int = 10,
) -> np.ndarray:
    was_training = model.training
    if isinstance(device, int):
        device_t = torch.device(f"cuda:{device}")
    else:
        device_t = torch.device(device)

    model = model.to(device_t)
    model.eval()
    grid = make_coordinate_tensor(dims=image_shape, flatten=True).to(device_t)

    deformations = []
    for chunk in torch.chunk(grid, chunks=chunks, dim=0):
        with torch.no_grad():
            deformations.append(model(chunk))

    dense_dvf = torch.cat(deformations, dim=0)
    dense_dvf = dense_dvf.view(image_shape + (3,))

    for i in range(3):
        dense_dvf[..., i] = dense_dvf[..., i] * (image_shape[i] - 1) / 2

    if was_training:
        model.train()

    return dense_dvf.detach().cpu().numpy()


def read_image(
    filepath, normalize=False, clip=None
):  # new_spacing=(1.0, 1.0, 1.0)) -> np.ndarray:
    image = sitk.ReadImage(str(filepath))
    # image = resample_image_spacing(
    #    image, new_spacing=new_spacing, resampler=sitk.sitkNearestNeighbor
    # )
    image = sitk.GetArrayFromImage(image)
    image = np.swapaxes(image, 0, 2)
    if clip is not None:
        image = np.clip(image, clip[0], clip[1])
    if normalize:
        image = (image - image.min()) / (image.max() - image.min())
    return image


def read_landmarks(filepath, delimiter=","):
    landmarks = np.loadtxt(filepath, delimiter=delimiter)
    return landmarks


def _path_constructor(loader, node):
    parts = loader.construct_sequence(node)
    return Path(*parts)


def load_config(path):
    path = Path(path)
    loader = yaml.FullLoader
    loader.add_constructor(
        "tag:yaml.org,2002:python/object/apply:pathlib.PosixPath", _path_constructor
    )
    loader.add_constructor(
        "tag:yaml.org,2002:python/object/apply:pathlib.WindowsPath", _path_constructor
    )
    with open(path, "r") as f:
        cfg = yaml.load(f, Loader=loader)
    return cfg


def save_config(path, cfg):
    path = Path(path)
    with open(path, "w") as f:
        yaml.safe_dump(serialize_config(cfg), f)


def crop_landmarks_to_bbox(landmarks, bbox):
    landmarks[..., 0] = landmarks[..., 0] - bbox[0].start
    landmarks[..., 1] = landmarks[..., 1] - bbox[1].start
    landmarks[..., 2] = landmarks[..., 2] - bbox[2].start

    return landmarks


def load_full_dirlab(case_folder, phases):
    images = {}
    total_seg_masks = {}
    extreme_landmarks = {}

    for k, phase in phases.items():
        total_seg_mask = read_image(case_folder / f"segmentations_{phase:02d}.nii")

        image = read_image(
            case_folder / "images" / f"phase_{phase:02d}.nii",
            normalize=True,
        )

        image_spacing = sitk.ReadImage(
            case_folder / "images" / f"phase_{phase:02d}.nii"
        ).GetSpacing()

        extreme_landmarks_path = (
            case_folder / "landmarks_raw" / f"extreme_landmarks_{phase}.csv"
        )
        if extreme_landmarks_path.exists():
            extreme_landmarks[k] = read_landmarks(extreme_landmarks_path)
        else:
            raise ValueError(f"Phase {phase} not an extreme phase")

        images[k] = image
        total_seg_masks[k] = total_seg_mask

    return {
        "images": images,
        "total_seg_masks": total_seg_masks,
        "image_spacing": image_spacing,
        "extreme_landmarks": extreme_landmarks,
    }


def load_and_crop_full_dirlab(
    case_folder: Path,
    fixed_phase: int,
    moving_phase: int,
    lung_classes: tuple[int, ...] = (10, 11, 12, 13, 14),
    padding: int = 2,
    crop: bool = True,
) -> dict:
    data = load_full_dirlab(case_folder, {"fixed": fixed_phase, "moving": moving_phase})

    images = data["images"]
    original_shape = images["fixed"].shape
    total_seg_masks = data["total_seg_masks"]
    extreme_landmarks = data["extreme_landmarks"]

    lung_classes_masks = {
        k: np.stack(
            [(mask == lung_class).astype(np.float32) for lung_class in lung_classes],
            axis=0,
        )
        for k, mask in total_seg_masks.items()
    }
    binary_lung_masks = [
        np.any(mask > 0, axis=0).astype(np.uint8)
        for mask in lung_classes_masks.values()
    ]

    union_lung_mask = np.where(
        np.sum(np.stack(binary_lung_masks, axis=0), axis=0) > 0,
        1,
        0,
    )

    if crop:
        bbox = get_bounding_box(torch.from_numpy(union_lung_mask), padding=padding)

        images = {k: image[bbox] for k, image in images.items()}
        lung_classes_masks = {
            k: lung_mask[(slice(None),) + bbox]
            for k, lung_mask in lung_classes_masks.items()
        }

        extreme_landmarks = {
            k: crop_landmarks_to_bbox(lm.copy(), bbox)
            for k, lm in extreme_landmarks.items()
        }
    else:
        bbox = None

    return {
        "images": images,
        "original_shape": original_shape,
        "lung_classes_masks": lung_classes_masks,
        "bbox": bbox,
        "extreme_landmarks": extreme_landmarks,
        "image_spacing": data["image_spacing"],
    }


def gaussian_blur_3d(img, sigma):
    """
    img: (1, 1, Dx, Dy, Dz) float32 or float16
    sigma: float (0 = no blur)
    returns: same shape tensor
    """
    if sigma <= 0:
        return img

    # Kernel size = 6σ + 1 (odd)
    size = 2 * sigma + 1
    if size < 3:
        size = 3
    if size % 2 == 0:
        size += 1

    size = int(size)

    # Create 1D gaussian kernel
    coords = torch.arange(size, device=img.device, dtype=img.dtype) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = g / g.sum()

    # Reshape into separable 3D kernels
    gX = g.view(1, 1, size, 1, 1)
    gY = g.view(1, 1, 1, size, 1)
    gZ = g.view(1, 1, 1, 1, size)

    # Apply 3 separable convolutions (VERY fast)
    out = F.conv3d(img, gX, padding=(size // 2, 0, 0), groups=1)
    out = F.conv3d(out, gY, padding=(0, size // 2, 0), groups=1)
    out = F.conv3d(out, gZ, padding=(0, 0, size // 2), groups=1)

    return out


def get_interpolation_coords(coords, image_shape):
    """
    coords: (N, 3) normalized in [-1, 1]
    returns: (N)
    """
    N, _ = coords.shape
    Dx, Dy, Dz = image_shape

    # -----------------------------
    # 1. Convert normalized coords to voxel indices
    # -----------------------------
    x = (coords[..., 0] + 1) * 0.5 * (Dx - 1)
    y = (coords[..., 1] + 1) * 0.5 * (Dy - 1)
    z = (coords[..., 2] + 1) * 0.5 * (Dz - 1)

    # Integer voxel corners
    x0 = torch.floor(x).long()
    y0 = torch.floor(y).long()
    z0 = torch.floor(z).long()

    x1 = x0 + 1
    y1 = y0 + 1
    z1 = z0 + 1

    # Clamp
    x0 = torch.clamp(x0, 0, Dx - 1)
    y0 = torch.clamp(y0, 0, Dy - 1)
    z0 = torch.clamp(z0, 0, Dz - 1)
    x1 = torch.clamp(x1, 0, Dx - 1)
    y1 = torch.clamp(y1, 0, Dy - 1)
    z1 = torch.clamp(z1, 0, Dz - 1)

    # Distances (fractional part)
    xd = x - x0.float()
    yd = y - y0.float()
    zd = z - z0.float()

    return x0, x1, y0, y1, z0, z1, xd, yd, zd


def trilinear_interpolation(img, x0, x1, y0, y1, z0, z1, xd, yd, zd):
    if img.ndim == 3:
        c000 = img[x0, y0, z0]
        c100 = img[x1, y0, z0]
        c010 = img[x0, y1, z0]
        c001 = img[x0, y0, z1]
        c101 = img[x1, y0, z1]
        c011 = img[x0, y1, z1]
        c110 = img[x1, y1, z0]
        c111 = img[x1, y1, z1]
    elif img.ndim == 4:
        c000 = img[:, x0, y0, z0]
        c100 = img[:, x1, y0, z0]
        c010 = img[:, x0, y1, z0]
        c001 = img[:, x0, y0, z1]
        c101 = img[:, x1, y0, z1]
        c011 = img[:, x0, y1, z1]
        c110 = img[:, x1, y1, z0]
        c111 = img[:, x1, y1, z1]
        xd = xd.unsqueeze(0)
        yd = yd.unsqueeze(0)
        zd = zd.unsqueeze(0)
    else:
        raise ValueError(
            f"trilinear_interpolation expects a 3D or 4D tensor, but got shape {tuple(img.shape)}"
        )

    # -----------------------------
    # 3. Trilinear interpolation
    # -----------------------------
    c00 = c000 * (1 - xd) + c100 * xd
    c01 = c001 * (1 - xd) + c101 * xd
    c10 = c010 * (1 - xd) + c110 * xd
    c11 = c011 * (1 - xd) + c111 * xd

    c0 = c00 * (1 - yd) + c10 * yd
    c1 = c01 * (1 - yd) + c11 * yd

    out = c0 * (1 - zd) + c1 * zd

    return out


def serialize_config(obj):
    if isinstance(obj, Path):
        return str(obj)
    elif isinstance(obj, dict):
        return {k: serialize_config(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [serialize_config(v) for v in obj]
    else:
        return obj


def compute_tre_dense_dvf(
    moving_landmarks: np.ndarray,
    fixed_landmarks: np.ndarray,
    vector_field: np.ndarray | None = None,
    image_spacing=(1.0, 1.0, 1.0),
    snap_to_voxel: bool = False,
    axis: int | None = None,
) -> (np.ndarray | None, np.ndarray | None):
    if vector_field is not None:
        # order 1: linear interpolation if vector field at fixed landmarks
        displacement_x = ndi.map_coordinates(
            vector_field[0], fixed_landmarks.T, order=1
        )
        displacement_y = ndi.map_coordinates(
            vector_field[1], fixed_landmarks.T, order=1
        )
        displacement_z = ndi.map_coordinates(
            vector_field[2], fixed_landmarks.T, order=1
        )
        displacement = np.array((displacement_x, displacement_y, displacement_z)).T
        fixed_landmarks_warped = fixed_landmarks + displacement
    else:
        fixed_landmarks_warped = fixed_landmarks
    if snap_to_voxel:
        fixed_landmarks_warped = np.round(fixed_landmarks_warped)

    if axis is not None:
        axis_slicing = np.index_exp[:, axis : axis + 1]
        fixed_landmarks_warped = fixed_landmarks_warped[axis_slicing]
        moving_landmarks = moving_landmarks[axis_slicing]
        image_spacing = image_spacing[axis]

    tre = np.linalg.norm(
        (fixed_landmarks_warped - moving_landmarks) * image_spacing, axis=1
    )
    return tre, fixed_landmarks_warped


def get_bounding_box(mask, padding=0):
    def get_axis_bbox(mask, axis, padding=0):
        mask_shape = mask.shape
        for i_axis in range(mask.ndim):
            if i_axis == axis:
                continue
            mask = mask.any(dim=i_axis, keepdim=True)

        mask = mask.squeeze()
        mask = torch.where(mask)

        bbox_min = int(mask[0][0])
        bbox_max = int(mask[0][-1])

        bbox_min = max(bbox_min - padding, 0)
        bbox_max = min(bbox_max + padding + 1, mask_shape[axis])

        return slice(bbox_min, bbox_max)

    if isinstance(padding, int):
        padding = (padding,) * mask.ndim

    return tuple(
        get_axis_bbox(mask, axis=i, padding=padding[i]) for i in range(mask.ndim)
    )
