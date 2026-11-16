# Introducing Contrastral

<!-- DRAFT, PRIVATE. Highlighted ==text== = to confirm before release (licence, links, date). -->

Today, we're releasing Contrastral, an open-weight model that embeds images, videos and multilingual text
into one shared embedding space. At 1.2B parameters, it is the strongest open-weight multimodal model
up to 4B parameters, and ranks second on zero-shot image and video classification, behind models
1.7–2× its size.

Contrastral reads images and video clips at their native resolution and aspect ratio, and multilingual text of any
length. It pushes the Pareto front of accuracy
versus model size and versus latency. ==The weights and inference code are available on [Hugging Face](https://huggingface.co/mistralai/contrastral) under
the [licence TBD], together with the technical report.==

![Contrastral maps text in many languages, images at any resolution and aspect ratio, and videos into one shared embedding space, where matching text and visuals lie close together.](img/concept_left.png)

## Multimodal embeddings

Embedding images, videos and text in a shared space makes large media collections searchable. A search query can be
a simple sentence, or an image/video similar to the desired items. Each item in the collection is embedded once, offline, and only the query is embedded at search
time, so search is a fast nearest-neighbour lookup.
<!--  A generative vision-language model could answer the same queries, but running it over millions of images or hours of video for every query is slow and expensive. -->

![Retrieval, zero-shot classification and deduplication in Contrastral's embedding space.](img/use_cases.png)

The same embeddings serve other tasks without retraining.
Contrastral can be used for zero-shot classification: class names are
embedded once and each image or video is assigned to the closest category. Super-fast response, no training required.
<!-- For example, a pixel-art cat matches "pixeled cat" rather than "dog drawing" or "a photo of a cat". -->

Embedding models make collections easy to curate: near-duplicate images/videos have nearly identical embeddings, so redundant copies can be dropped, and
mismatched vision–caption pairs can be filtered out.

Real-world collections are messy, and Contrastral handles them flawlessly. Images and videos come in a wide range of resolutions,
their descriptions can be a single word or a paragraph, in any language. Existing open encoders have partial support for this: some lose accuracy at high resolution, most cap text at 32–77 tokens and are
English-only, and many do not handle video at all. Contrastral is built to handle it all in one
compact model.

![Open-weight models vs supported features: (i) images and (ii) videos from low to high resolution, (iii) text of arbitrary length, (iv) native multilingual support and (v) a compact size for indexing large collections.](img/property_matrix.png)

## Benchmark results

We compared Contrastral with 14 open-weight encoders under a
unified protocol: 37 benchmarks covering image retrieval, image classification, video retrieval and video
classification, each model evaluated at its best input resolution and transform.

> **How to read the plots.** For retrieval, the metric is R@1 (recall at rank 1): the
> percentage of searches whose first result is relevant, averaged over text-to-image/video and
> image/video-to-text directions. For classification, the metric is top-1 accuracy:
> the percentage of images or videos whose highest-scoring class is correct. The four-panel
> plots average scores across benchmarks in each task group.

Contrastral has 1.24B parameters: a 409M vision transformer, a 50M spatio-temporal encoder for video and a
783M text encoder. No smaller open model scores higher on both image and video retrieval and classification. Among larger
models, only Qwen3-VL-Embedding (8B in retrieval, 2B and 8B in video classification) and PE-Core-G (image classification) score higher.

<!-- TODO caption too long -->
![Best model from each of five companies in each task group, selected separately for each panel among models up to 4B parameters. Scores average each group’s benchmarks at the best tested resolution and transform; instruction-based models are selected using task-tuned scores. For instruction-based models, solid bars show neutral scores and white, hatched extensions with dashed borders show task-tuned gains (labels: neutral/tuned). Retrieval uses R@1; classification uses top-1. Higher is better.](img/headline.png)

<!-- TODO avoid "model-size", explain what we do in the figure below, different from figure above -->
<!-- TODO cut the xaxis at 85% -->
The model-size view below includes all evaluated models, beyond the selected company leaders.

![Mean retrieval R@1 or classification top-1 accuracy versus model size. Each point averages the benchmarks in its task group at their best tested resolution and transform. The dashed line traces the Pareto front. Higher is better.](img/larger_models.png)

## Built for real collections

### Long context

Real descriptions are often long: product sheets, incident reports, paragraph-long scene descriptions. Most
dual encoders truncate text at 32–77 tokens, which can cut the very detail a query is about. Contrastral's text
tower has no fixed context limit. Across the long-context retrieval suite, it has the highest mean R@1
among models up to 4B parameters.

![Mean R@1 over DOCCI (images), ActivityNet, PVD and DiDeMo (videos) for models up to 4B parameters with a full-suite score. R@1 is the percentage of searches whose first result is relevant, averaged over both retrieval directions at each model's best resolution and transform, higher is better. Size is total parameters.](img/long_context_retrieval.png)

### Multilingual retrieval

The text tower is also multilingual. On the XM3600 benchmark, with captions in 36 languages, Contrastral
reaches 59.7 R@1 over all languages, ahead of every model up to 4B parameters. Its retrieval
score in the 35 non-English languages is on par with English (59.7 vs 57.8). Several English-focused baselines drop below 15 R@1 in the other languages.

<!-- TODO consistent order of "all 36", "other 35" and "English" between the caption and the figure -->
<!-- TODO cut the xaxis at 80% -->
![XM3600 image–text retrieval in English, the other 35 languages, and all 36 languages. R@1 is the percentage of searches whose first result is relevant, averaged over both directions at each model's best input resolution and transform, higher is better. Bars compare Contrastral with selected models up to 4B parameters; size is total parameters. Qwen3-VL-Embedding-2B uses tuned instructions.](img/xm3600_retrieval.png)

### Any resolution

Contrastral's vision transformer reads each image at its own size and aspect ratio, without squashing it
into a fixed square. Its performance remains consistent from 224 to 1036 pixels, and it leads image and video retrieval at every
resolution we tested, while several baselines lose accuracy at high or low resolutions.

![Mean retrieval R@1 or classification top-1 accuracy versus input resolution (224, 336, 672 and 1036 px), higher is better. The plot shows Contrastral and the best performing third-party models up to 4B parameters.](img/resolution_robustness.png)

### Fast inference

For a search system, embedding quality is only half the story: every item in a collection has to be encoded,
and every query has to come back quickly. We timed every model under one protocol, on a single NVIDIA H200 GPU in
`bfloat16` with `torch.compile`, at 448 px. In all four task groups, no model is both faster and higher-scoring.

![Mean retrieval R@1 or classification top-1 accuracy versus batch-1 encoding latency for models up to 4B parameters at 448 px on one H200. Videos use 16 frames. Latency is on a log scale; lower is better. The dashed line marks the Pareto front.](img/accuracy_vs_latency_grid_448.png)

## Technical contributions

Several design choices combine to produce these results. Each is described and ablated in the
==[technical report]==.

1. **Native-resolution vision encoder.** The vision tower is a ViT with 2D rotary
   position embeddings that processes any image size and aspect ratio, and max-pools its patch tokens into
   one embedding. We train on images and videos from low to high resolutions, at their native aspect ratio. The
   model never specialises in one resolution, which is why performance is consistent from 224 to 1036 px.
2. **A spatio-temporal encoder.** For video, each frame goes through the same ViT independently, then a
   lightweight 4-layer transformer with 3D rotary embeddings attends jointly to all patches of all
   frames. Any location in one frame can interact with any location in another, at a fraction of the cost of
   running full space–time attention through the whole network.
3. **A long-context, multilingual text tower.** Text is embedded by a causal transformer with a 131k-entry
   multilingual tokenizer and no fixed context limit. The embedding is extracted from the final token.
4. **Two-stage contrastive training.** The vision and text towers are first trained contrastively on
   image–text pairs. A video stage then aligns the from-scratch spatio-temporal encoder before fine-tuning
   the whole model on a mix of image and video samples. Video training even improves image retrieval and
   classification, rather than harming them.

![Vision paths of Contrastral. Left: an image is encoded by the ViT and its patch tokens are max-pooled. Right: T video frames are encoded separately by the ViT, then processed jointly by the spatio-temporal encoder and max-pooled. A linear head maps the result to the shared 1024-d space, where the text tower (not shown) also embeds text.](img/architecture_paper.png)

## What you can build with it

Because the vision side is embedded once and every query is a vector lookup, the same model can power several
workflows over one index:

**Text-to-video and text-to-image search.** Search hours of footage or millions of photos with a sentence,
in the language of the person asking.

**Visual search.** Images, videos and text share one space, query the collection with a photo of an object and retrieve clips in which the same object appears.

**Zero-shot classification and monitoring.** Classes are expressed as natural text: route
incoming images to categories defined on the fly, provide a description of a procedure and flag anomalous video segments, or pre-sort media for human review, without training a classifier.

**Dataset curation.** Find near-duplicates, filter image–text pairs whose caption does not match the image,
and mine a large pool of samples for a rare concept, all from the same embeddings.

**Adapt Contrastral to your collection.** These workflows work out of the box, but real collections have
their own visual content, vocabulary and categories. We are already fine-tuning Contrastral through
[Mistral Forge](https://mistral.ai/products/forge/) for domain-specific retrieval and classification.

For inference, Contrastral runs on a single NVIDIA H100 or H200 GPU and can be deployed on-premise, next to
the data.

<!-- TODO decide if we want "what's next" in the blog post -->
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
