"""
obs_transforms.py

Contains observation-level transforms used in the orca data pipeline.

These transforms operate on the "observation" dictionary, and are applied at a per-frame level.
"""

from typing import Dict, Tuple, Union

import dlimp as dl
import tensorflow as tf
from absl import logging


def _cache_crop_box(seed: tf.Tensor, kwargs: Dict) -> tf.Tensor:
    """Reproduce dlimp's random_resized_crop box without changing its RNG stream."""
    full_box = tf.constant([0.0, 0.0, 1.0, 1.0], dtype=tf.float32)
    if "random_resized_crop" not in kwargs.get("augment_order", []):
        return full_box
    crop_seed = seed
    for op in kwargs["augment_order"]:
        crop_seed = tf.random.stateless_uniform([2], crop_seed, maxval=tf.dtypes.int32.max, dtype=tf.int32)
        if op == "random_resized_crop":
            break
    crop_kwargs = kwargs["random_resized_crop"]
    scale, ratio = crop_kwargs["scale"], crop_kwargs["ratio"]
    # Keep dlimp's original batch-of-one tensor shapes exactly: RNG values can
    # depend on requested shape, not just on the seed.
    random_scale = tf.random.stateless_uniform((1,), crop_seed, scale[0], scale[1])
    log_ratio = (tf.math.log(ratio[0]), tf.math.log(ratio[1]))
    random_ratio = tf.exp(tf.random.stateless_uniform((1,), crop_seed, log_ratio[0], log_ratio[1]))
    new_height = tf.clip_by_value(tf.sqrt(random_scale / random_ratio), 0, 1)
    new_width = tf.clip_by_value(tf.sqrt(random_scale * random_ratio), 0, 1)
    height_offset = tf.random.stateless_uniform((1,), crop_seed, 0, 1 - new_height)
    width_offset = tf.random.stateless_uniform((1,), crop_seed, 0, 1 - new_width)
    boxes = tf.stack(
        [height_offset, width_offset, height_offset + new_height, width_offset + new_width], axis=1
    )
    return boxes[0]


# ruff: noqa: B023
def augment(obs: Dict, seed: tf.Tensor, augment_kwargs: Union[Dict, Dict[str, Dict]]) -> Dict:
    """Augments images, skipping padding images, and records cache-space crop boxes."""
    image_names = {key[6:] for key in obs if key.startswith("image_")}

    if "augment_order" in augment_kwargs:
        augment_kwargs = {name: augment_kwargs for name in image_names}

    for i, name in enumerate(image_names):
        if name not in augment_kwargs:
            continue
        kwargs = augment_kwargs[name]
        logging.debug(f"Augmenting image_{name} with kwargs {kwargs}")
        if "cache_episode_index" in obs:
            obs[f"cache_crop_{name}"] = _cache_crop_box(seed + i, kwargs)
        obs[f"image_{name}"] = tf.cond(
            obs["pad_mask_dict"][f"image_{name}"],
            lambda: dl.transforms.augment_image(
                obs[f"image_{name}"],
                **kwargs,
                seed=seed + i,  # augment each image differently
            ),
            lambda: obs[f"image_{name}"],  # skip padding images
        )

    return obs


def decode_and_resize(
    obs: Dict,
    resize_size: Union[Tuple[int, int], Dict[str, Tuple[int, int]]],
    depth_resize_size: Union[Tuple[int, int], Dict[str, Tuple[int, int]]],
) -> Dict:
    """Decodes images and depth images, and then optionally resizes them."""
    image_names = {key[6:] for key in obs if key.startswith("image_")}
    depth_names = {key[6:] for key in obs if key.startswith("depth_")}

    if isinstance(resize_size, tuple):
        resize_size = {name: resize_size for name in image_names}
    if isinstance(depth_resize_size, tuple):
        depth_resize_size = {name: depth_resize_size for name in depth_names}

    for name in image_names:
        if name not in resize_size:
            logging.warning(
                f"No resize_size was provided for image_{name}. This will result in 1x1 "
                "padding images, which may cause errors if you mix padding and non-padding images."
            )
        image = obs[f"image_{name}"]
        if image.dtype == tf.string:
            if tf.strings.length(image) == 0:
                # this is a padding image
                image = tf.zeros((*resize_size.get(name, (1, 1)), 3), dtype=tf.uint8)
            else:
                image = tf.io.decode_image(image, expand_animations=False, dtype=tf.uint8)
        elif image.dtype != tf.uint8:
            raise ValueError(f"Unsupported image dtype: found image_{name} with dtype {image.dtype}")
        if name in resize_size:
            image = dl.transforms.resize_image(image, size=resize_size[name])
        obs[f"image_{name}"] = image

    for name in depth_names:
        if name not in depth_resize_size:
            logging.warning(
                f"No depth_resize_size was provided for depth_{name}. This will result in 1x1 "
                "padding depth images, which may cause errors if you mix padding and non-padding images."
            )
        depth = obs[f"depth_{name}"]

        if depth.dtype == tf.string:
            if tf.strings.length(depth) == 0:
                depth = tf.zeros((*depth_resize_size.get(name, (1, 1)), 1), dtype=tf.float32)
            else:
                depth = tf.io.decode_image(depth, expand_animations=False, dtype=tf.float32)[..., 0]
        elif depth.dtype != tf.float32:
            raise ValueError(f"Unsupported depth dtype: found depth_{name} with dtype {depth.dtype}")

        if name in depth_resize_size:
            depth = dl.transforms.resize_depth_image(depth, size=depth_resize_size[name])

        obs[f"depth_{name}"] = depth

    return obs
