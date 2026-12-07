# Literature review

This review was prepared before implementation. Claims below describe the cited work, not results from this repository. The project aims to transfer a *generation policy*, and existing work does not by itself establish that this will succeed.

| Work and primary source | Contribution | Implication and limitation |
|---|---|---|
| [Searching for Activation Functions](https://arxiv.org/abs/1710.05941) | Exhaustive and reinforcement-learning searches combine elementary operators and identify Swish. | A strong precedent and baseline; search results depend on the chosen tasks and operator space. |
| [PANGAEA](https://arxiv.org/abs/2006.03179) | Evolves function structure and learns parameters while training networks. | Architecture-specific evolutionary search is an essential comparator, not evidence of cross-architecture policy transfer. |
| [AQuaSurF and Act-Bench](https://arxiv.org/abs/2301.05785) | Studies performance surrogates using output distributions and Fisher information; introduces three activation benchmarks. | Compare sample efficiency against a surrogate; check whether a proxy ranks activations on a held-out architecture. |
| [Act-Bench dataset and implementation](https://github.com/cognizant-ai-labs/act-bench), [AQuaSurF code](https://github.com/cognizant-ai-labs/aquasurf) | Public data and reference search implementation. | The dataset reports medians of three runs for CNN and ResNet but a single run for ViT; account for this asymmetry and avoid test-metric leakage. |
| [Dynamic ReLU](https://arxiv.org/abs/2003.10027) | Generates activation parameters from input context. | A useful dynamic baseline, but its inference requires a hyperfunction, unlike a frozen scalar expression. |
| [Funnel activation](https://arxiv.org/abs/2007.11824) | Uses a spatial condition in a visual activation. | Spatial activations are not necessarily expressible as scalar elementwise formulas; compare only compatible insertion points. |
| [ACON](https://arxiv.org/abs/2009.04759) | Learns a switch between activation regimes; includes dynamic variants. | Compare trainable and frozen versions separately and include their inference cost. |
| [Trainable activation survey](https://arxiv.org/abs/2005.00817) | Surveys parametric, ensemble, and other trainable activation families. | Jointly trained activation parameters are a useful baseline but do not imply a transferable generator. |
| [Cubic spline activation learning](https://arxiv.org/abs/1605.05509) | Learns activation shapes using spline interpolation. | Provides a flexible continuous baseline; knot count and inference latency must be included. |
| [HyperNetworks](https://arxiv.org/abs/1609.09106) | Trains a network to produce parameters for another network. | Conditioning a policy on architecture descriptors is plausible but does not prove generalization to new architecture families. |
| [Evolutionary activation optimization](https://arxiv.org/abs/2002.07224) | Uses expression trees and evolutionary operators for activation discovery. | Shared grammar and compute accounting are needed for fair random/evolution/policy comparisons. |
| [DARTS](https://arxiv.org/abs/1806.09055) | Uses a differentiable relaxation for architecture search. | Motivates gradient-based alternatives and train/validation bilevel separation; a relaxed candidate may differ from its discrete export. |
| [Model-agnostic meta-learning](https://arxiv.org/abs/1703.03400) | Optimizes for rapid adaptation across tasks. | Motivates separate meta-training and held-out meta-test tasks; it does not show activation-policy transfer. |
| [Neural Architecture Transfer](https://arxiv.org/abs/2005.05859) | Studies transfer of architecture search across tasks. | Related transfer setting, but transferring architecture search is not the same as transferring a symbolic activation generator. |
| [Zero-Cost Proxies for Lightweight NAS](https://arxiv.org/abs/2101.08134) | Studies inexpensive initialization-time ranking proxies. | Measure rank correlation and downstream regret for each held-out family; inexpensive is not free. |

## Symbolic regression and gradient-based search

Expression-tree evolution above is a symbolic-regression approach: a discrete expression is optimized against a measured objective. PANGAEA combines symbolic structure with gradient-trained coefficients, while DARTS illustrates a continuous relaxation rather than direct gradient differentiation through a discrete tree. Neither a compact expression nor an approximation automatically preserves floating-point behavior, numerical stability, or gradients; validate exports on the relevant dtype, device, and input range.

## Open questions

Cross-architecture conditioning may learn spurious associations with datasets, depth, training schedules, or normalization. Multiple independent architecture families, realistic tasks, locked test sets, paired seeds, and explicit offline and online compute accounting are necessary before a transfer claim. Dynamic and spatial operators require separate search spaces from deployable scalar formulas.

## Study settings and transfer relevance

The following concise inventory supplements the comparison above. When a primary abstract does not identify individual datasets or architectures, they are marked as not established here rather than inferred.

| Study | Datasets and models reported in inspected primary sources | Similarity, distinction, and limitation |
|---|---|---|
| Swish search | ImageNet; Mobile NASNet-A and Inception-ResNet-v2 among evaluated models. | Generates compositions; does not establish architecture-conditioned policy transfer to unseen families. |
| PANGAEA | CIFAR-10/100; four architectures, including residual variants. | Searches expressions with trainable coefficients; evolution per task is different from transferring a learned generator. |
| AQuaSurF / Act-Bench | All-CNN-C and ResNet-56 on CIFAR-10; MobileViTv2 on Imagenette, plus larger evaluations. | Uses activation and initialization signatures for surrogate-guided search. Results do not establish this project's generator hypothesis. |
| Dynamic ReLU | ImageNet; MobileNetV2 is an example. | Learns input-conditional activation parameters; a hyperfunction runs at inference. |
| FReLU | ImageNet, COCO detection and segmentation; visual CNNs. | Spatial context is absent from the scalar grammar and makes direct cost comparisons difficult. |
| ACON | ImageNet classification, detection and segmentation; MobileNet and ResNet examples. | Learnable activation families differ from policy-generated symbolic trees. |
| Trainable activation survey | Survey of diverse prior architectures and tasks; not one benchmark. | Taxonomy and baselines, not a transfer experiment. |
| Cubic splines | Two benchmarks reported; exact identities not verified in the inspected abstract. | Per-neuron spline learning differs from discovering a compact shared expression. |
| HyperNetworks | Sequence modeling and convolutional image recognition; exact datasets not enumerated here. | Generates parameters, not activation expression trees. |
| Evolutionary activation optimization | CIFAR-10/100 and wide residual networks. | A genetic-programming comparator; not an autoregressive conditional generator. |
| DARTS | CIFAR-10, ImageNet, Penn Treebank and WikiText-2; convolutional and recurrent models. | Bilevel differentiable architecture optimization, not an activation transfer result. |
| Model-agnostic meta-learning | Few-shot classification and regression and reinforcement learning; task-dependent models. | Motivates disjoint adaptation tasks; its trained object is an initialization rather than a symbolic generator. |
| Neural Architecture Transfer | Eleven image classification tasks including ImageNet; mobile supernet/subnet models. | Transfers and adapts architecture search, rather than an activation policy. |
| Zero-cost NAS proxies | NAS-Bench-101/201 and other NAS benchmarks; architecture search spaces. | Initialization proxies are inexpensive but need validation for activation ranking and unseen families. |

## Act-Bench acquisition and license

The [official repository](https://github.com/cognizant-ai-labs/act-bench) describes JSON dictionaries keyed by expression, including train/validation/test accuracy and loss, equivalent functions, Fisher log-eigenvalue CDF and runtime. CNN and ResNet numbers are medians of three runs, ViT is one run. It reports approximately 381 MB for the download. This inspection used the published schema example, not an independent audit of all raw files, missing fields, checksums or data provenance. The repository's [Academic Public License](https://github.com/cognizant-ai-labs/act-bench/blob/main/LICENSE.txt) states that commercial use requires a commercial license. No data has been downloaded or bundled. A loader, checksum verification and licensing review are prerequisites to use; public availability does not imply unrestricted commercial use.
