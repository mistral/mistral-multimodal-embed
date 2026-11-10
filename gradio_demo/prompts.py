"""CLIP-style prompt templates and demo categories for zero-shot classification.

The templates follow the standard CLIP ImageNet prompt ensemble
(https://github.com/openai/CLIP — prompts.py, imagenet templates): each
category is rendered with every template, the *unnormalized* text embeddings
are averaged per class, and the average is L2-normalized once (see the model
README, "zero-shot classification").
"""

CLASSIFICATION_CATEGORIES = [
    "a person cooking",
    "a dog",
    "clouds in the sky",
    "a person dancing",
    "someone swimming",
    "a beach",
    "a city skyline",
    "a mountain",
    "a person playing a musical instrument",
    "a garden with flowers",
]

# Standard CLIP ImageNet prompt templates (full 80-template ensemble minus the
# damage/duplication variants that render awkwardly with free-form categories).
TEMPLATES = [
    "a bad photo of {}",
    "a photo of many {}",
    "a sculpture of {}",
    "a photo of the hard to see {}",
    "a bright photo of {}",
    "a photo of {}",
    "a cropped photo of {}",
    "a photo of a large {}",
    "a photo of a small {}",
    "a drawing of {}",
    "a photo of the clean {}",
    "a close-up photo of {}",
    "a black and white photo of {}",
    "a plastic {}",
    "a photo of the cool {}",
    "a low resolution photo of {}",
    "a photo of the small {}",
    "itap of {}",
    "a photo of the large {}",
    "a jpeg corrupted photo of {}",
    "a blurry photo of {}",
    "a good photo of {}",
    "a rendition of {}",
    "a photo of the nice {}",
    "a photo of a {}",
    "a photo of a nice {}",
    "a photo of the weird {}",
    "a dark photo of {}",
    "a photo of the {}",
    "a photo of one {}",
    "a close-up photo of the {}",
    "a tattoo of {}",
    "a photo of a clean {}",
    "a photo of a dirty {}",
    "a cropped photo of a {}",
    "a sticker of {}",
    "a bright photo of a {}",
    "a pixelated photo of {}",
    "a sketch of {}",
    "a photo of a cool {}",
]
