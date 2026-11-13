# Introducing Contrastral

<!-- DRAFT, PRIVATE. Highlighted ==text== = to confirm before release (licence, links, date). -->

Today, we're releasing Contrastral, an open-weight model that embeds images, videos and multilingual text
into one shared space. At 1.2B parameters, it is the strongest open image and video retriever
up to 4B parameters, and ranks second on zero-shot image and video classification, behind models
1.7–2× its size.

Contrastral reads images and video clips at their native resolution and aspect ratio, and multilingual text of any
length. It pushes the Pareto front of accuracy
versus model size and versus latency. ==The weights and inference code are available on Hugging Face under
the [licence TBD], together with the technical report.==

![Contrastral maps text in many languages, images at any resolution and aspect ratio, and videos into one shared embedding space, where matching text and visuals lie close together.](img/concept_left.png)

## Multimodal embeddings

Embedding images, videos and text in a shared space makes large media collections searchable. A search query can be
a sentence describing the desired media, or an image or video similar to such media, and the closest images
and videos in the collection are returned. Each item in the collection is embedded once, offline, and only the query is embedded at search
time, so search boils down to a nearest-neighbour lookup. A generative vision-language model could answer the same
queries, but running it over millions of images or hours of video for every query is slow and expensive.

![Retrieval, zero-shot classification and deduplication in Contrastral's embedding space. Numbers are cosine similarities with the query (illustrative).](img/use_cases.png)

The same embeddings serve other tasks without retraining. For zero-shot classification, class names are
embedded as text and each image or video is assigned to the closest one: a pixel-art cat matches "a
pixel-art cat" rather than "a pixel-art dog" or "a photo of a cat", with no classification head to train.

Embedding models make collections easy to curate once embedded: near-duplicate images/videos have nearly identical embeddings, so redundant copies can be dropped, and
vision–caption pairs whose embeddings are far apart can be filtered out.

Real collections, however, are heterogeneous. Images and videos come in a wide range of resolutions, and
their descriptions can be a single keyword or a paragraph, in any language. Existing open encoders each
cover only part of this: some lose accuracy at high resolution, most cap text at 32–77 tokens, several are
English-only, and many do not handle video at all. Contrastral is built to handle all of these in one
compact model.

![Requirements vs open-weight model suites: (i) images and (ii) videos from low to high resolution, (iii) text of arbitrary length, (iv) native multilingual support and (v) a compact size for indexing large collections.](img/property_matrix.png)

## Benchmark results

We compared Contrastral with 14 open-weight encoders from Meta, Google, NVIDIA and Alibaba under one
zero-shot protocol: 37 benchmarks covering image retrieval, image classification, video retrieval and video
classification, each evaluated at the best over several input resolutions and transforms.

Here is how to read the plots. **R@1 (recall at rank 1)** is the percentage of searches whose first
result is relevant; we average it over text-to-image/video and image/video-to-text searches.
**Top-1 accuracy** is the percentage of images or videos whose highest-scoring class is correct.
The four-panel plots average scores across the benchmarks in each task group. PA-100K, a multi-label
image benchmark, uses mean average precision (mAP) instead of top-1 accuracy.

Contrastral has 1.24B parameters: a 409M vision transformer, a 50M spatio-temporal encoder for video and a
783M text encoder. No smaller open model scores higher on both image and video retrieval and classification. Among larger
models, only Qwen3-VL-Embedding (8B in retrieval, 2B and 8B in video classification) and PE-Core-G (image classification) score higher.

![Best model from each of five companies in each task group, selected separately for each panel among models up to 4B parameters. Scores average each group’s benchmarks at the best tested resolution and transform; instruction-based models are selected using task-tuned scores. Each axis shows 0–20% in its lower fifth, then skips to 50% for images or 30% for videos. For instruction-based models, solid bars show neutral scores and shaded, dashed-outline extensions show task-tuned gains (labels: neutral/tuned). Retrieval uses R@1; classification uses top-1 except PA-100K mAP. Higher is better.](img/headline.png)

The model-size view below includes all evaluated models, beyond the selected company leaders.

![Mean retrieval R@1 or classification top-1 accuracy versus model size. Each point averages the benchmarks in its task group at their best tested resolution and transform; PA-100K uses mAP. The dashed line traces the Pareto front. Higher is better.](img/larger_models.png)

## Built for real collections

### Long context

Real descriptions are often long: product sheets, incident reports, paragraph-long scene descriptions. Most
dual encoders truncate text at 32–77 tokens, which can cut the very detail a query is about. Contrastral's text
tower has no fixed context limit. Across the long-context retrieval suite, it has the highest mean R@1
among models up to 4B parameters.

![Mean R@1 over DOCCI (images), ActivityNet, PVD and DiDeMo (videos) for models up to 4B parameters with a full-suite score. R@1 is the percentage of searches whose first result is relevant, averaged over both retrieval directions at each model's best resolution and transform. Size is total parameters; higher is better.](img/long_context_retrieval.png)

### Multilingual retrieval

The text tower is also multilingual. On XM3600, which pairs images with captions in 36 languages, Contrastral
reaches 59.7 R@1 averaged over all languages, ahead of every model up to 4B parameters. Its retrieval
score in the 35 non-English languages is on par with English (59.7 vs 57.8). Several English-centric baselines drop
from above 55 R@1 in English to below 15 in the other languages.

![XM3600 image–text retrieval in English, the other 35 languages, and all 36 languages. R@1 is the percentage of searches whose first result is relevant, averaged over both directions at each model's best input resolution and transform. Bars compare Contrastral with selected models up to 4B parameters; size is total parameters. Qwen3-VL-Embedding-2B uses tuned instructions. Higher is better.](img/xm3600_retrieval.png)

### Any resolution

Contrastral's vision transformer reads each image at its own size and aspect ratio, without squashing it
into a fixed square. Its scores stay flat from 224 to 1036 px, and it leads image and video retrieval at every
resolution we tested, while several baselines lose accuracy at high or low resolutions.

![Mean retrieval R@1 or classification top-1 accuracy versus input resolution (224, 336, 672 and 1036 px); PA-100K uses mAP. The plot shows Contrastral and, for each company, its models up to 4B parameters that are its best in at least one task group. Higher is better.](img/resolution_robustness.png)

### Fast inference

For a search system, embedding quality is only half the story: every item in a collection has to be encoded,
and every query has to come back quickly. We timed every model under one protocol, on a single H200 GPU in
bf16 with `torch.compile`, at 448 px. In all four task groups, no model is both faster and higher-scoring.

![Mean retrieval R@1 or classification top-1 accuracy versus batch-1 encoding latency for models up to 4B parameters at 448 px on one H200; PA-100K uses mAP. Videos use 16 frames. Latency is on a log scale; lower is better. The dashed line marks the Pareto front.](img/accuracy_vs_latency_grid_448.png)

## Key technical contributions

Several design choices combine to produce these results. Each is described and ablated in the
==[technical report]==.

1. **Native-resolution vision encoder trained across sizes.** The vision tower is a ViT with 2D rotary
   position embeddings that processes any image size and aspect ratio, and max-pools its patch tokens into
   one embedding. We train on images and videos from low to high resolutions, with native aspect ratio. The
   model never specialises in one resolution, which is why its accuracy stays flat from 224 to 1036 px.
2. **A spatio-temporal encoder over all patches.** For video, each frame goes through the same ViT, and a
   lightweight 4-layer transformer with 3D rotary embeddings then attends jointly to the patch tokens of all
   frames. Any location in one frame can interact with any location in another, at a fraction of the cost of
   running full space–time attention through the whole network.
3. **A long-context, multilingual text tower.** Text is embedded by a causal transformer with a 131k-entry
   multilingual tokenizer and no fixed context limit, taking the embedding from the final token.
4. **Two-stage contrastive training.** The vision and text towers are first trained contrastively on
   image–text pairs. A video stage then aligns the newly added spatio-temporal encoder before fine-tuning
   the whole model, while replaying image–text batches. Video training also improves image retrieval and
   classification rather than trading them off.

![Vision paths of Contrastral. Left: an image is encoded by the ViT and its patch tokens are max-pooled. Right: T video frames are encoded separately by the ViT, then processed jointly by the spatio-temporal encoder and max-pooled. A linear head maps the result to the shared 1024-d space, where the text tower (not shown) also embeds text.](img/architecture_paper.png)

## What you can build with it

Because the vision side is embedded once and every query is a vector lookup, the same model can power several
workflows over one index:

**Text-to-video and text-to-image search.** Search hours of footage or millions of photos with a sentence,
in the language of the person asking, without tagging the collection first.

**Search by example.** Images, videos and text share one space, so a photo can retrieve the clips in which
the same object appears, and a clip can retrieve similar clips.

**Zero-shot classification and monitoring.** Classes are written as text and can change at any time: route
incoming images to categories, flag video segments that match a written description of a procedure or an
anomaly, or pre-sort media for human review, without training a classifier.

**Dataset curation.** Find near-duplicates, filter image–text pairs whose caption does not match the image,
and mine a large pool for examples of a rare concept, all from the same embeddings.

**Adapt Contrastral to your collection.** These workflows work out of the box, but real collections have
their own visual content, vocabulary and categories. We are already fine-tuning Contrastral through
[Mistral Forge](https://mistral.ai/products/forge/) for:

- **Collection-specific retrieval** over images and videos, using the collection's descriptions and queries.
- **Collection-specific classification** with its own categories and class labels.

For inference, Contrastral runs on a single NVIDIA H100 or H200 GPU and can be deployed on-premise, next to
the data.

## What's next

Contrastral focuses on natural images and short videos. Video training uses clips up to about one minute,
represented by 16 frames, so longer videos will need more frames or segment-level aggregation. Each input is
embedded on its own (an image, a video or a text), and documents and code are out of scope for this release.
Future versions will explore longer videos and mixed inputs such as image and text together.

==The model weights and inference code are on Hugging Face==, and the full results are in our
==technical report==. To adapt Contrastral to your own data, or to collaborate on research, please reach out
to us.

| Contrastral | |
| --- | --- |
| Type | Image–video–text dual encoder (contrastive embedding model) |
| Parameters | 1.24B (vision 409M, video encoder 50M, text 783M) |
| Embedding size | 1024 |
| Inputs | Images at native resolution and aspect ratio; video clips (16 frames); text of any length in many languages |
| Tasks | Text-to-image/video retrieval and the reverse, zero-shot classification, deduplication and curation |
| Deployment | Open weights, on-premise or VPC |
| Licence | ==TBD== |
