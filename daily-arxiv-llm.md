
<div align="center">

# Daily Arxiv Papers (LMSys)

![Static Badge](https://img.shields.io/badge/total_papers-2233-blue?logo=gitbook)
![Static Badge](https://img.shields.io/badge/update-2027.01.01-red?logo=fireship)
[![Static Badge](https://img.shields.io/badge/arXiv-cs.DC-green)](https://arxiv.org/list/cs.DC/recent)
[![Static Badge](https://img.shields.io/badge/arXiv-cs.OS-green)](https://arxiv.org/list/cs.OS/recent)
[![Static Badge](https://img.shields.io/badge/arXiv-cs.LG-green)](https://arxiv.org/list/cs.LG/recent)

`Fetch from arxiv` → `LLM Filter` → `GitHub workflow update`

</div>

**⚠️NOTE**: Update papers up to last day every morning (8:00 UTC+8) automatically.

**🙋WANT**: Keyword subscription (email); Functional web page.

**🔖TAGS**:`serving` `training` `offline` `thinking` `RL` `MoE` `RAG` `video` `multi-modal` `sparse` `quantization` `offloading` `hardware` `storage` `kernel` `diffusion` `agentic` `edge` `networking` `Agent` `GUI`

---
### 2026-12-30
* `serving` `quantization` `kernel` [GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs](http://arxiv.org/abs/2612.48743v1)
  > **TL;DR**: GGUFlash addresses the challenge of silent output corruption from parallel verification in speculative decoding of quantized GGUF models. It introduces an engine with weight repacking, row-invariant reductions, and state rollback for lossless verification. It achieves up to 6.21x speedup over baseline with 100% output preservation.
* `training` `storage` [Beyond Raw Simulation FPS: Durable Multi-Solver Physics-State Production on Multi-GPU Nodes](http://arxiv.org/abs/2612.48625v1)
  > **TL;DR**: Addresses the bottleneck of generating and persisting physics simulation data for training robot/world models. Proposes HetOpt, a system combining optimized solvers, asynchronous persistence, and affinity-aware scheduling. Achieves 1.79x higher durable throughput than a tuned baseline for cloth simulations.
* `agent` `serving` `offloading` [Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System](http://arxiv.org/abs/2612.48596v1)
  > **TL;DR**: Reduces the cost of multi-turn LLM agents by asymmetrically scaling model usage within a turn. Proposes TokenArb, a serving overlay that starts generation with a frontier model and offloads completion to cheaper small models in parallel. Achieves 34-65% lower cost per task while solving 85.1-99.5% as many tasks as the frontier model alone.
* `video` `kernel` `quantization` [SLA-IF: Low-Precision Sparse-Linear Attention for Video Generation](http://arxiv.org/abs/2612.48284v1)
  > **TL;DR**: Proposes SLA-IF, a kernel optimization method for sparse-linear attention in video generation. It reduces data movement by fusing and optimizing sparse attention with low-precision (INT8/MXFP8) linear layers on GPUs. Achieves a 2.79x speedup, reducing video generation time from 21.70s to 7.78s.
* `serving` `agent` `offloading` [AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving](http://arxiv.org/abs/2612.48137v1)
  > **TL;DR**: Presents AgentSession, a session protocol to reduce overhead in LLM agent serving by treating multi-turn conversations as first-class objects, avoiding retransmission of unchanged prefixes. On a 35B model, it reduces client wire traffic 72.2x and median TTFT by 35.1%.
* `kernel` `serving` `quantization` [WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention](http://arxiv.org/abs/2612.48034v1)
  > **TL;DR**: Proposes WaveFit, an INT4 KV-cache decode attention kernel that uses wave-aware split selection to increase parallelism for mixed-length batches. It adapts thread block size to sequence lengths, achieving a median 2.87x kernel speedup and 1.65-1.85x higher throughput in vLLM over the FOSCAR baseline.
* `serving` `agent` `offloading` [Closed-Loop Routing and Reuse-Value KV Cache Management for Disaggregated Agentic LLM Serving](http://arxiv.org/abs/2612.48021v1)
  > **TL;DR**: Optimizes disaggregated LLM serving for multi-turn agentic workloads by co-designing request routing and tiered KV cache retention. Proposes closed-loop policies using a TTFT cost model and reuse-value retention. Achieves 1.33x-1.82x higher sustainable throughput over least-loaded routing while reducing cross-node KV reads by 41-54%.
* `serving` `offloading` `kernel` [GhostCake: Your GPU Doesn't Need the Recurrent State](http://arxiv.org/abs/2612.47987v1)
  > **TL;DR**: Addresses the GPU memory bottleneck of decoding with large, sparsely-accessed recurrent states. Proposes GhostCake, a compiler-augmented serving system that offloads state updates to CPU threads. Achieves 4.5x higher throughput by offloading, allowing 7.55x more queueing goodput under latency targets.
* `serving` `offloading` [GenNova: Compute--State Disaggregation for Efficient LLM Serving](http://arxiv.org/abs/2612.47964v1)
  > **TL;DR**: Proposes compute-state disaggregation to decouple LLM computation from session state management during multi-turn serving. GenNova implements this on Ascend using captured graphs and shared state addressing. Increases throughput by a geometric mean of 1.33x at 64 sessions compared to the baseline.
* `RAG` `serving` `offloading` [ReTempo: Deadline-Aware RAG Serving with Shared Retrieval over Evolving Knowledge Bases](http://arxiv.org/abs/2612.47942v1)
  > **TL;DR**: Presents ReTempo, a deadline-aware RAG system that orchestrates shared retrieval (CPU/DPU) and generation scheduling to reduce latency. Uses index partitioning and rolling-horizon optimization for scheduling. Achieves up to 17.62x end-to-end speedup and increases on-time answer rate from 39.9% to 56.1%.
* `serving` `multi-modal` `kernel` [Characterizing and Predicting Stage Contention in Heterogeneous Vision-Language-Action Serving](http://arxiv.org/abs/2612.47940v1)
  > **TL;DR**: Addresses performance interference from overlapping heterogeneous VLA model stages in multi-GPU serving. Designs ROCADE, which predicts stage slowdowns to guide GPU dispatch and priority scheduling. Serves up to 2.62× more robots than the strongest baseline while meeting SLOs.
* `agent` `serving` `offloading` [BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing](http://arxiv.org/abs/2612.47797v1)
  > **TL;DR**: Proposes BrowSA, a semantic-aware sparse attention method for web agents that exploits HTML boundaries to select relevant context chunks and packs them into KV cache pages. Reduces decoding latency by up to 68% while maintaining task success rates.
* `serving` `edge` `kernel` [Toward Reliable RAN and Unthrottled LLM Serving for AI-and-RAN](http://arxiv.org/abs/2612.47705v1)
  > **TL;DR**: Proposes Glare, a framework for reliable RAN processing and high-throughput LLM serving on shared edge GPUs. It decouples GPU memory from SM contexts and reshapes LLM execution into sub-slot units for fast quota switching. Achieves 99.999% PHY reliability and 3.85x LLM throughput improvement.
* `serving` `offloading` `agent` [Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets](http://arxiv.org/abs/2612.47674v1)
  > **TL;DR**: Proposes CoPack, an elastic memory and admission-control layer for serving LLM agent fleets on unified-memory hosts. It enables bidirectional swapping of KV cache slabs between GPU memory and host DRAM, avoiding OOMs and reducing logical KV disk reads by 83.3%-90.8%.

### 2026-12-29
* `edge` `serving` `networking` [ARISE: AI-RAN Infrastructure Sharing and Elastic Orchestration](http://arxiv.org/abs/2612.47152v1)
  > **TL;DR**: Proposes ARISE, a full-stack resource management framework for co-locating RAN and AI workloads (like LLMs) on shared GPU edge infrastructure. It introduces dynamic, isolation-aware multiplexing and an energy-efficient placement algorithm. Achieves a 6.3x larger KV cache for a co-located LLM and reduces power consumption by 28-44%.
* `serving` `offloading` `kernel` [ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090](http://arxiv.org/abs/2612.47041v1)
  > **TL;DR**: Presents ZeroLattice, a C++/CUDA engine for high-throughput inference of a 95B MoE model on a memory-constrained GPU. It combines mixed-precision compression, KV-cache sparsity, and a speculative drafter to avoid weight offloading, achieving 320-333 tok/s decode and 2M-token context on a single 32GB GPU.
* `serving` `kernel` `offloading` [Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models](http://arxiv.org/abs/2612.46794v1)
  > **TL;DR**: Proposes ROLM, a method to reduce the KV cache read traffic for looped language models during inference. It reuses a single KV cache read across multiple loops by treating context chunks as experts and selectively routing queries, eliminating redundant reads. In vLLM, it reduces attention memory traffic to 15% and speeds up decode steps by up to 3.3x.
* `diffusion` `serving` `quantization` [Tandem: A Unified-Memory Dual-Engine Inference System for MiniMax-H3-Image on AMD Ryzen AI MAX+ 395](http://arxiv.org/abs/2612.46549v1)
  > **TL;DR**: Presents Tandem, a dual-engine inference system for a quantized diffusion transformer, optimizing for AMD Ryzen AI hardware. It co-designs a scheduler, memory mapping, and custom GEMM kernels for the iGPU and NPU, reducing cold-start generation time by up to 12.46x at 1024x1024 resolution compared to a baseline.
* `agent` `networking` `edge` [DistriMend: LLM Agents for Runtime Repair of Distributed Computing Services in Orbit](http://arxiv.org/abs/2612.46481v1)
  > **TL;DR**: Proposes DistriMend, a ground-space framework using an LLM agent to diagnose and repair distributed orbital services via intermittent contacts. The agent organizes observations by task dependency to select repairs. Reduces mean cumulative service loss by 66.6% and recovery time by 73.3% versus baselines.
* `serving` `multi-modal` [LegatoServe: Goodput-Optimized Serving for Real-Time Streaming Text-to-Speech](http://arxiv.org/abs/2612.46294v1)
  > **TL;DR**: Investigates how to optimize goodput for real-time streaming text-to-speech (TTS) serving under TTFA and playback SLOs. Proposes LegatoServe, which disaggregates first-audio generation from continuation decoding across GPU pools, allowing large batching. Achieves up to 4.55x higher goodput than baseline monolithic serving.
* `serving` `kernel` `hardware` [CapsuleGQA: Group-Adaptive Attention Decoding on Multi-HBM Arm SME Servers](http://arxiv.org/abs/2612.46264v1)
  > **TL;DR**: Optimizes Grouped-query attention (GQA) decoding for LLM inference on servers with Arm SME and multi-HBM. Co-designs group-adaptive KV cache packing (capsules) with hierarchical scheduling to match tile layouts and balance load. Achieves speedups of up to 18.25x over SOTA baseline.
* `serving` `agent` [Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving](http://arxiv.org/abs/2612.46239v1)
  > **TL;DR**: Presents Cast, a locality-aware scheduler for multi-agent LLM serving that co-locates agents to maximize KV cache reuse and minimize prefill costs. It uses a cost model to optimize agent grouping and placement. Reduces mean job completion time by up to 42%.
* `training` `networking` [Moodist: GPU Collectives as CPU-Driven Compiled Plans](http://arxiv.org/abs/2612.45769v1)
  > **TL;DR**: Proposes moodist, a CPU-driven collective communications library for GPU clusters that uses compiled plans and on-the-fly kernel generation. It achieves geometric-mean speedups of 1.44-1.98x over NCCL and transfers a 671B-parameter model 32x faster than PyTorch DTensor.
* `serving` `multi-modal` `MoE` [Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving](http://arxiv.org/abs/2612.46239v1)
  > **TL;DR**: Investigates efficient co-location strategies for multi-agent LLM serving with reusable prefixes and shared experts. Proposes Cast, a system that uses a cost model to group agents based on prefix retention and prefilling demand. Reduces mean call latency by up to 44% compared to Agentix.

### 2026-12-28
* `edge` `serving` `offloading` [Characterizing and Exploiting Dispatch Regimes in Heterogeneous On-Device LLM Inference](http://arxiv.org/abs/2612.44062v1)
  > **TL;DR**: Addresses how to efficiently dispatch LLM inference requests across heterogeneous on-device processors. Proposes a regime-aware dispatcher that uses an offline profile map to select execution paths, minimizing prediction overhead. Achieves total cost within 3.6% of the per request optimum versus 8.7% for the best fixed path.

### 2026-12-27
* `serving` `offloading` [The Convexity Law of Prefix Caching: The Price of Prefix-Closure, Throughput-Tail-Latency Tradeoffs, and Competitive Eviction](http://arxiv.org/abs/2612.43476v1)
  > **TL;DR**: Investigates the fundamental performance penalty imposed by prefix-closure in LLM KV cache systems. Analyzes offline-optimal algorithms and proposes Gap-APL for eviction, proving competitive ratios. Achieves +11.79 percentage points in cache space reuse (CSR) and -39.6% in 99th percentile latency over LRU.
* `serving` `offloading` `kernel` [Shallow-Recompute, Deep-Offload: The Telescoping Value Law and Contiguous Split Architecture for Multi-Tier LLM Prefix Caching](http://arxiv.org/abs/2612.43473v1)
  > **TL;DR**: Addresses inefficiency in multi-tier KV-cache offloading by proposing ContigSplit, which separates shallow recomputation on GPU from deep segment offloading to SSD. Achieves up to 53.49 percentage point improvement in cache utility (NetLSR) and reduces SSD writes by 87.8-99.5%.
* `serving` `training` `networking` [Plait: Keeping LLM Inference Alive Across Accelerator Vendors and Pipeline Layouts](http://arxiv.org/abs/2612.43396v1)
  > **TL;DR**: Addresses LLM inference continuity when a worker fails and is replaced by a different accelerator vendor. Proposes Plait, which uses remote checkpoints and local undo images for state restoration across pipeline layout changes. Achieves median recovery time of 4.71s with state transfer vs. 33.26s with restart.
* `serving` `offloading` `kernel` [Vulformer: Memory-Adaptive LLM Inference through Joint Buffer Resizing and CPU-GPU Execution](http://arxiv.org/abs/2612.43328v1)
  > **TL;DR**: Proposes a memory-adaptive architecture for LLM inference that dynamically resizes KV caches and computational workspaces using contiguous buffers. Enables CPU execution for attention when GPU memory is insufficient and out-of-order layer execution. Achieves a 22.6% reduction in total execution time with concurrent buffer maintenance.
* `serving` `agent` `offloading` [FreeInference: Serving Agents, with Agents, for Free](http://arxiv.org/abs/2612.43282v1)
  > **TL;DR**: Presents HybridInference, an open-source serving gateway for cost-free LLM inference, combining local engines with elastic external capacity to serve agentic workloads. The system, sustaining a public service with 19M+ requests, reveals agent serving challenges like bursty prefill relative to engine startup times.
* `training` `kernel` [SMCCL: Multi-Rank NCCL on a Single GPU](http://arxiv.org/abs/2612.43155v1)
  > **TL;DR**: Presents SMCCL, a system for running unmodified NCCL collective communication algorithms on a single GPU by virtualizing ranks onto different SMs. It enables testing and debugging complex parallel training setups like data/tensor/pipeline parallelism on one GPU. Validated with GPT training, achieving bit-identical results to multi-GPU NCCL.

### 2026-12-26
* `agent` `serving` `offloading` [The Intelligence Control Plane: Optimizing Intelligence per Joule and per Dollar for Agentic Tasks](http://arxiv.org/abs/2612.42955v1)
  > **TL;DR**: Proposes the Intelligence Control Plane, an agentic task serving system employing local-first escalation to optimize cost (dollars) and energy (joules) per completed task. Key method routes failed tasks from local models to more powerful open-weight or provider models. Achieves 86.3% task completion at 53x lower cost than a high-end provider anchor.
* `edge` `networking` `serving` [LeanRAN: Toward Energy-Efficient Convergence of Wireless and AI Services on Shared 6G Infrastructure](http://arxiv.org/abs/2612.42657v1)
  > **TL;DR**: Addresses the energy inefficiency of AI-RAN systems by performing radio processing directly on sparse physical path representations, bypassing dense CSI. LeanRAN reduces GPU radio processing time by ~50% and energy by 41-53%, improving concurrent LLM throughput by up to 45%.
* `agent` `kernel` `training` [SUPACODER: A Biren GPU Kernel Agent with Execution-Feedback Reinforcement Learning](http://arxiv.org/abs/2612.42596v1)
  > **TL;DR**: Presents SUPACODER, an LLM-based agent for generating correct GPU kernels for a specialized programming model. Trains a model with SFT and execution-feedback RL to produce compilable and functionally correct code. Increases compilation pass rate from 20.63% to 74.38% on test tasks.
* `storage` `hardware` `training` [CGIO: Coexistence of CPU- and GPU-Initiated I/O on a Single NVMe Namespace](http://arxiv.org/abs/2612.42535v1)
  > **TL;DR**: Addresses data corruption from uncoordinated CPU/GPU I/O to a single NVMe namespace. Proposes CGIO, a dual-sovereignty protocol with reservation gates and cache invalidation. Achieves 7.8x faster GPU-direct checkpointing vs. torch.save in a live GPT-2 training run.

### 2026-12-25
* `serving` `agentic` `offloading` [Hardware Cliffs and the Limits of State Exposure: Serving Multi-Turn LLM Agents under Connect-and-Manage Power Envelopes](http://arxiv.org/abs/2612.42181v1)
  > **TL;DR**: Presents a framework for auditing power flexibility in multi-turn LLM agent serving. Measures power and performance impact of actions like KV cache restriction and GPU staggering against contracts. Finds restricting KV cache increases energy per completed agent by 2.4-2.87x on RTX 6000 Ada.
* `serving` `networking` [Minimizing Queueing Externality for Prefill Routing in Disaggregated LLM Serving](http://arxiv.org/abs/2612.41966v1)
  > **TL;DR**: Proposes QuadDrift, a prefill routing policy for disaggregated LLM serving that minimizes queueing externality by selecting instances to minimize the increase in sum of squared backlogs. Achieves up to 92.6% reduction in P90 Time To First Token (TTFT) compared to baselines.
* `training` `multi-modal` `MoE` [InvisiViT: Disaggregated VLM Pretraining at Near-LLM Speed](http://arxiv.org/abs/2612.41953v1)
  > **TL;DR**: Addresses the efficiency gap between disaggregated and co-located VLM pretraining. Proposes InvisiViT, which exploits asymmetries in VLMs to decouple and overlap vision/text computation via activation reconstruction and microbatch repacking. Achieves up to 1.56x higher throughput than disaggregated baselines.
* `serving` `offloading` [Who Moved My Decode Memory? Recovering Lost KV Cache in Disaggregated LLM Serving](http://arxiv.org/abs/2612.41918v1)
  > **TL;DR**: Proposes MemStretch to reduce wasted KV cache memory in disaggregated LLM serving by optimizing prefill-to-decode handoff. The system uses coordinated decisions for backfilling, deferred allocation, and overlapped KV transfer. Reclaims 69% of wasted capacity, increasing throughput by 29.2% and reducing TTFT by 30.8%.
* `serving` `offloading` `networking` [Beyond the PCIe Bottleneck: Attaching a KV Cache Memory Pool to the Scale-Up Fabric](http://arxiv.org/abs/2612.41702v1)
  > **TL;DR**: Addresses the bandwidth bottleneck of offloading KV cache via the PCIe host path. Proposes Tianqu, a fabric-attached KV cache memory pool with a Memory Bridge Unit and optimized data paths. Achieves 7.5x higher bandwidth (110 GB/s) and reduces prefill latency by up to 56% compared to host-path offloading.
* `serving` `kernel` [Batch-Invariant LLM Serving by Fixing the Reduction Order in GPU Kernels](http://arxiv.org/abs/2612.41668v1)
  > **TL;DR**: Presents Goyo, a system for batch-invariant LLM serving. It fixes numerical reduction orders in GPU kernels (GeMM, Attention, AllReduce) to ensure identical outputs across batch sizes. Retains at least 89% of vLLM's throughput while eliminating output variance.
* `RL` `training` `kernel` [Tarot: Optimizing RL Post-Training with Predictive Filter and Group-Utility-Aware Scheduler](http://arxiv.org/abs/2612.41639v1)
  > **TL;DR**: Addresses inefficient rollout in RL post-training where uninformative groups are discarded after generation. Proposes Tarot, a system with a predictive filter and group-utility-aware scheduler to discard useless groups early. Reduces end-to-end training time by 1.52x while preserving accuracy.

### 2026-12-24
* `training` `sparse` [PanPipe: Generalized Sequence Pipeline Parallelism across Attention Mechanisms for Long-Context LLM Training](http://arxiv.org/abs/2612.40826v1)
  > **TL;DR**: Presents PanPipe, a sequence pipeline parallelism framework for long-context LLM training that handles heterogeneity from various attention mechanisms. It uses a bi-level solver with a unified cost model to minimize the 1F1B slot-duration bound. Achieves up to 1.45x speedup over Megatron.
* `training` `serving` [TorchSpec: A Framework for Disaggregated Speculative Decode Training](http://arxiv.org/abs/2612.40677v1)
  > **TL;DR**: Presents TorchSpec, a disaggregated framework that separates target model inference and draft model training into separate GPU pools to efficiently generate and stream hidden states for speculative decoding training. A DFlash2 draft trained with the system achieved a 2.1x serving throughput improvement at concurrency 1.
* `serving` `multi-modal` `offloading` [TokenBox: Reusing Vision Tokens for Fast and Efficient VLM Serving](http://arxiv.org/abs/2612.40534v1)
  > **TL;DR**: Investigates how to improve serving efficiency for Vision-Language Models by reusing computations. Proposes TokenBox, which manages a unified cache of vision tokens and KV caches, dynamically allocating storage. Achieves up to 45.6% lower mean TTFT and 1.9x higher goodput.
* `serving` `agent` `RL` [RSI-Scale: Evolving Agentic Data Synthesis Systems at Scale in Minutes](http://arxiv.org/abs/2612.40527v1)
  > **TL;DR**: Addresses the challenge of evolving scheduling policies for agentic data synthesis workloads. Proposes RSI-Scale, a framework combining a JIT policy runtime and a fast simulator for online policy updates. Achieves 1.11-4.64x higher throughput than baselines and evolves policies in 1.5-2.2 minutes per iteration.
* `serving` `kernel` `offloading` [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](http://arxiv.org/abs/2612.40521v1)
  > **TL;DR**: Proposes PlateauTree, a hardware-aligned draft-tree speculative decoding runtime for Ascend NPUs that minimizes HBM usage via tile-aware tree expansion and on-chip KV verification. Reduces speculative decoding HBM usage by up to 63.8x vs. state snapshots and boosts throughput by up to 15.7%.
* `serving` `offloading` `kernel` [The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache](http://arxiv.org/abs/2612.40502v1)
  > **TL;DR**: Addresses the KV cache memory bottleneck in long-context LLM inference. Proposes compressing a token's KV cache layers 64-72x into a shared 2KB int4 code, accessed via a fused Triton kernel. Achieves 7.9-9.0x faster decoding and enables 21-32x larger batches on a 24GB GPU with <1.2% accuracy drop.
* `serving` `offloading` [Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed](http://arxiv.org/abs/2612.40458v1)
  > **TL;DR**: Presents Rivus, a system for serving LLMs with KV cache offloaded to remote CPU memory. It uses RDMA optimizations and transfer-compute overlap to minimize fragmentation and interference. Achieves near-local GPU performance (95.4-99.7%) and up to 19.9x lower TTFT compared to baselines.
* `training` `kernel` `serving` [Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms](http://arxiv.org/abs/2612.40290v1)
  > **TL;DR**: Proposes SubCubic-LLM, a system using algorithmically faster sub-cubic (Strassen-like) matrix multiplication to accelerate LLM training and inference. It integrates quantization, kernel fusion, and communication overlap optimizations. Reduces training time by up to 12% and inference latency by up to 28% with negligible accuracy loss.
* `video` `serving` `offloading` [Everett: Exact and Efficient State Restoration for Autoregressive World Models](http://arxiv.org/abs/2612.40198v1)
  > **TL;DR**: Proposes Everett, an inference system for autoregressive world models that enables efficient, bitwise-exact state rollback. Logs minimal input tensors per chunk and uses adaptive state materialization across memory tiers. Achieves up to 11x lower time-to-first-frame while maintaining exact restoration.
* `serving` `offloading` [REFORGE: \underline{Re}thinking KV Management \underline{for} Efficient \underline{Ge}nerative Recommendation Serving](http://arxiv.org/abs/2612.40988v1)
  > **TL;DR**: Addresses inefficient KV cache management for generative recommendation serving. Proposes REFORGE, which separates action-KV and item-KV handling via selective reuse, hybrid caching, and NPU optimization. Achieves 3.035x higher throughput compared to full KV caching.
* `agentic` `offloading` `storage` [Rill: Reclaiming Memory from Live Agent MicroVMs](http://arxiv.org/abs/2612.40713v1)
  > **TL;DR**: How to reclaim memory from idle agent microVMs without penalizing subsequent tool calls. Rill is a guest-host memory manager using MGLRU, compressed log write-back, and layout-aware handoff to coalesce huge pages. Reduces WebArena shell p99 latency from 171.0s to 78.9s and eliminates timeouts.
* `serving` `offloading` `kernel` [Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed](http://arxiv.org/abs/2612.40458v1)
  > **TL;DR**: Presents Rivus, a distributed KV cache framework to serve remote CPU-memory-resident cache at near-local GPU speed. Utilizes kernel-level optimizations to eliminate RDMA fragmentation, overlap transfers with computation, and a control plane for scheduling. Achieves up to 19.9x lower TTFT and 3.13x higher prefill throughput compared to baselines.

### 2026-12-23
* `serving` `hardware` `kernel` [Characterizing and Optimizing LLM Serving on Chiplet GPUs](http://arxiv.org/abs/2612.39729v1)
  > **TL;DR**: Explores LLM serving performance anomalies on chiplet-based GPUs. Proposes a chiplet-aware serving system with transport selection, hardware-aware coordination, and topology-aware placement. Achieves up to 5.08x higher throughput and eliminates runtime crashes compared to a baseline.
* `RL` `training` `serving` [Asynchronous RL Done Right: Balance the Nodes Before Bounding Staleness](http://arxiv.org/abs/2612.39594v1)
  > **TL;DR**: Studies how to balance trainer and rollout node allocation for stable asynchronous RL in LLM post-training. Proposes a queueing model to analyze regimes and recommends balancing node ratios before setting staleness bounds. Achieves 1.80-2.15× higher throughput and 1.70-2.11× faster wall-clock time.
* `serving` `offloading` `kernel` [SluiceKV: Coordinating KV Cache I/O and GPU Admission in LLM Serving](http://arxiv.org/abs/2612.39579v1)
  > **TL;DR**: Investigates how to coordinate KV cache I/O and GPU admission to improve time-to-first-token (TTFT). Proposes SluiceKV, a control plane with a Page Lifecycle Ledger and StreamRelease protocol for early read stopping. Achieves 94.38% TTFT target attainment (from 91.46%) and reduces disk read volume by 37.4%.
* `serving` `kernel` `quantization` [TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Serving](http://arxiv.org/abs/2612.39491v1)
  > **TL;DR**: Enables efficient serving of FP4-quantized LLMs on GPUs with only FP8 Tensor Cores. Proposes TensorBridge, which uses register-level operand construction and integer operations to translate FP4 weights for FP8 Tensor Cores. Achieves 1.15x higher throughput than vLLM CUTLASS W4A8.
* `serving` `hardware` `agentic` [Making Heterogeneity Count: Agentic Design-Space Exploration for AI and HPC Systems](http://arxiv.org/abs/2612.39325v1)
  > **TL;DR**: Investigates when heterogeneous AI-HPC accelerators improve performance under power constraints. Proposes an analytical evaluator with vendor-specific connectivity and transfer costs calibrated to measurements. For LLM serving, combining GPU prefill with wafer-scale decoding shows a 1-4% improvement, while sensitive workloads can see a 19% gain or 10% loss.
* `serving` `agentic` `offloading` [Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving](http://arxiv.org/abs/2612.38927v1)
  > **TL;DR**: Investigates metastability in agentic LLM serving caused by KV cache capacity exhaustion. Proposes RampMeter, an admission controller that estimates per-session KV demand to prevent overload. Restores almost 90% of calls within SLOs under bursty workloads, preventing performance collapse.
* `serving` `MoE` `kernel` [Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Routed-Expert Orthogonality, and Geometry-Aware Approximations](http://arxiv.org/abs/2612.38926v1)
  > **TL;DR**: Profiles batch-1 serving bottlenecks for a 552B sparse MoE model, identifying memory bandwidth as the key wall. Proposes and evaluates kernel-level optimizations and approximations like a 4-layer causal core and LogSumExp gradient, achieving up to 28.5% speedup and breaking a 509-token latency barrier.
* `serving` `quantization` `kernel` [Locating the Errors That Matter in a Quantized KV Cache](http://arxiv.org/abs/2612.38796v1)
  > **TL;DR**: Investigates why different KV cache quantization errors have vastly different impacts on LLM reasoning accuracy. Proposes a method to identify and protect only the most critical keys (first layer) from quantization. KeepL0 implementation in vLLM retains 98.25% FP8 capacity with <1% throughput drop.
* `serving` `offloading` `kernel` [Atrium: Toward Oracle-Level KV Cache Management](http://arxiv.org/abs/2612.38356v1)
  > **TL;DR**: This paper addresses the low KV cache hit rate and redundant data movement in disaggregated LLM serving. It proposes Atrium, a unified cache manager that treats GPU and host memory as a single exclusive hierarchy, using one-sided transfers for prefill. The system achieves 99.1-100% of the oracle hit rate and increases maximum throughput by up to 1.68x.
* `training` `MoE` `kernel` [DynAI: Coupled Dynamic Behavior Synthesis for Frontier LLM System Simulation](http://arxiv.org/abs/2612.38243v1)
  > **TL;DR**: Addresses inaccurate simulation of frontier LLM systems by modeling coupled dynamics like MoE routing and speculative decoding. Proposes DynAI, a two-stage framework that extracts behavioral patterns and synthesizes traces for configurable hardware simulation. Reduces P99 step-latency error from -44.2% to -2.3% for a 671B MoE model.
* `agent` `serving` [Agentic Sandboxes in the Wild: Workloads, Resource Use, and Failures](http://arxiv.org/abs/2612.38219v1)
  > **TL;DR**: Presents ROCK, a cluster service for agentic AI that provides isolated, stateful sandboxes. It optimizes for fast startup under fan-out and layered failure containment. Analysis of production traces shows resource allocation is sparse, with creation paths requiring burst handling.
* `kernel` `serving` `sparse` [Self-Sampling Guess-Verify-Refine: Fast and Exact Top-K Selection for Long-Context Sparse Attention across GPU Generations](http://arxiv.org/abs/2612.38217v1)
  > **TL;DR**: Proposes self-sampling Guess-Verify-Refine, a fast exact top-K selection algorithm for sparse attention in long-context LLMs. It uses a sample-guided histogram to minimize data movement. Achieves 4.98-6.10x geometric-mean speedup over radix selection on H100/B200 GPUs.
* `serving` `networking` [What Verifiers Miss and What They Must Tolerate in Sharded LLM Inference](http://arxiv.org/abs/2612.38215v1)
  > **TL;DR**: Investigates security vulnerabilities in verified, pipeline-sharded LLM inference. Analyzes how providers can hide harmful changes in activations, exploiting blind spots in projection-based checks or numerical tolerances. Demonstrates an attack that harms output on up to 258 of 260 prompts on Qwen3-8B.
* `serving` `hardware` `kernel` [Characterizing and Optimizing LLM Serving on Chiplet GPUs](http://arxiv.org/abs/2612.39729v1)
  > **TL;DR**: Investigates performance anomalies in LLM serving on chiplet-based GPUs. Proposes a chiplet-aware system with topology-aware placement and hardware-aware synchronization. Achieves up to 5.08x higher throughput and 16.3x lower tail latency compared to a colocated baseline.

### 2026-12-22
* `serving` `offline` [ReSyst: Model-Agnostic Systematic Coded Inference with Generalized Reed-Solomon Decoding](http://arxiv.org/abs/2612.37644v1)
  > **TL;DR**: Presents ReSyst, a fault-tolerant coded inference scheme using Generalized Reed-Solomon decoding. It sends queries to systematic and parity workers, enabling exact recovery for affine models and mitigating coding mismatch for nonlinear models. Outperforms the ApproxIFER baseline by up to 27.1 percentage points in accuracy under faults.
* `serving` `training` `offloading` [Dedicated Results Without Dedicated GPUs: Whole-GPU Sharing with Dresha](http://arxiv.org/abs/2612.37091v1)
  > **TL;DR**: Presents Dresha, a GPU-sharing system for LLM workloads that provides exclusive, high-performance windows via stream-boundary switching and elastic isolation. It enables co-scheduling of latency-sensitive services and burst tests, allowing tests to run within 1% of dedicated GPU performance while meeting service SLOs.
* `kernel` `sparse` `hardware` [Duet-SpMM: Co-Designing Sparse Formats and Hierarchical Workload Partitioning for NPUs](http://arxiv.org/abs/2612.37080v1)
  > **TL;DR**: Addresses inefficient sparse-dense matrix multiplication (SpMM) on dual-engine NPUs. Proposes Duet-SpMM, a framework that co-designs sparse formats and hierarchical workload partitioning using a cost model considering data and scheduling overheads. Achieves geometric mean speedups up to 3.91x over NPU SpMM baselines.
* `serving` `MoE` `networking` [Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving](http://arxiv.org/abs/2612.37069v1)
  > **TL;DR**: Questions the common practice of token count balancing for expert placement in MoE serving. Proposes an online system with a latency-driven evaluator and optimizer that tracks workload drift. Reduces end-to-end latency by up to 43.4% compared to token-balanced placements.
* `serving` `offloading` `kernel` [Sluice: Scheduling Host Memory for KV-Cache Reloads on Multi-GPU Nodes](http://arxiv.org/abs/2612.36934v1)
  > **TL;DR**: Addresses the bottleneck of reloading KV-caches from host memory to GPU during LLM inference. Proposes Sluice, a scheduling system that optimizes host memory placement and prioritizes reloads over offloads. Reduces median time-to-first-token for reloading requests by 4.3-4.4x by achieving 428 GB/s transfer bandwidth.
* `serving` `kernel` [MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules](http://arxiv.org/abs/2612.36795v1)
  > **TL;DR**: Aims to improve GPU utilization and reduce inference latency via megakernel execution. Proposes MAGOS, an autonomous agent that jointly optimizes the task graph, operator implementations, and worker schedule using a megakernel template and warp-level diagnostics. Achieves 1.02x to 1.45x decode-step speedup over vLLM/SGLang.
* `serving` `offloading` [When Does Waiting Save Energy in Interactive LLM Serving?](http://arxiv.org/abs/2612.36686v1)
  > **TL;DR**: Investigates when to wait versus dispatch requests to idle GPUs for energy-efficient LLM serving. Proposes Observable Slack Reservation (OSR), a scheduler that estimates tolerable delay per request to improve batching. Saves up to 10.88% energy while meeting latency targets.
* `serving` `agent` [SAGER: Fine-Grained and Dynamic GPU Scheduling for SLM-Agent Serving](http://arxiv.org/abs/2612.36498v1)
  > **TL;DR**: Addresses inefficient GPU resource allocation for Small Language Model (SLM) agents with dynamically changing computational demands. Proposes SAGER, a scheduling framework that jointly optimizes invocation placement and GPU partition allocation using MIG. Achieves up to 44.9x lower per-invocation latency compared to baselines.
* `edge` `RAG` `storage` [Efficient On-Device Vector Retrieval with Matryoshka Adaptive Dimension](http://arxiv.org/abs/2612.36185v1)
  > **TL;DR**: Improves on-device approximate nearest neighbor search for RAG by co-designing a flash-aligned runtime with prefix-guided progressive search to overcome storage I/O bottlenecks. Reduces latency by up to 7.36x at matched recall and DRAM budgets.
* `training` `kernel` [ORBIT: Exact Symmetry Reduction for Distributed Training Simulation](http://arxiv.org/abs/2612.36121v1)
  > **TL;DR**: Proposes ORBIT, a symmetry reduction method for distributed training simulation that replays one rank per equivalence class, preserving event timing. It reduces simulation cost by up to 92x in time and 72.8x in memory for 4,096-rank designs.
* `training` `networking` `sparse` [CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism](http://arxiv.org/abs/2612.36109v1)
  > **TL;DR**: Addresses the communication bottleneck in pipeline-parallel training under low bandwidth. Proposes CoverPipe, a scheme using input-adaptive sparsification to dynamically prioritize critical features and asynchronously transmit residuals. Outperforms compressed baselines in convergence speed under 8x-128x compression ratios on 60-500 Mbps networks.
* `serving` `training` `kernel` [Dedicated Results Without Dedicated GPUs: Whole-GPU Sharing with Dresha](http://arxiv.org/abs/2612.37091v1)
  > **TL;DR**: Addresses GPU underutilization from bursty test workloads requiring dedicated access. Proposes Dresha, a GPU-sharing layer with stream-boundary switching for millisecond-scale exclusive windows and elastic isolation. Achieves test timings within 1% of dedicated GPU performance while meeting service SLOs.

### 2026-12-21
* `training` `serving` `hardware` [When Power Is the Limit: Power-Aware Planning for LLM Training and Serving on AMD Instinct GPUs](http://arxiv.org/abs/2612.35957v1)
  > **TL;DR**: Presents a power model and planner for LLM training/inference under data center power caps. Splits GPU power budgets between prompt and token generation for serving, and plans GPU counts for training. Achieves 1.76x higher token throughput than uniform power cap deployments at 40-70% rated power.
* `hardware` `serving` `kernel` [Duet: Harmonizing Compute and Memory Demands for LLM Decoding](http://arxiv.org/abs/2612.35933v1)
  > **TL;DR**: Addresses the mismatch between compute-bound and memory-bound operators in LLM decoding. Proposes Duet, a hardware-software co-design with a fissionable systolic array and inner-block pipelining to overlap execution. Achieves a 13.29x speedup and 70.25% energy reduction over a standard systolic array.
* `training` `sparse` `kernel` [Asterism: 3D Parallel Sparse Attention for Large-Scale Graph Transformers](http://arxiv.org/abs/2612.35924v1)
  > **TL;DR**: Addresses the challenge of scaling graph transformer training to billion-edge graphs. Proposes Asterism, a 3D hybrid parallel training system with custom fused sparse attention kernels. Achieves a 3.7x speedup over prior strategies on the Perlmutter supercomputer.
* `serving` `MoE` `offloading` [H-OPT: Drafting Beyond Verification for Expert Caching in MoE Inference](http://arxiv.org/abs/2612.35846v1)
  > **TL;DR**: Addresses the stalling of MoE inference due to expert offloading transfers. Proposes H-OPT, a system that uses speculative drafting to predict future expert accesses for prefetching and combines ranks with next-use order for eviction. Reduces mean time per output token by up to 17.5% compared to baselines.
* `serving` `offloading` `agent` [CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents](http://arxiv.org/abs/2612.35695v1)
  > **TL;DR**: Addresses memory and scheduling bottlenecks for co-located AI agents using a local LLM. Proposes CoPack-Agents with zero-swap reclamation, tiered KV eviction (auto_belady), and VFT scheduling. Achieves 13.2% makespan improvement and 28.3% fewer NVMe reads compared to LRU+FCFS for N=48 agents.
* `serving` `offloading` `kernel` [StarInfer: Pooling Memory at Rack Scale for Inference in Large Scale-Up Domains](http://arxiv.org/abs/2612.35240v1)
  > **TL;DR**: Proposes pooling memory across GPU replicas in large scale-up domains for LLM inference. StarInfer shares model weights and KV cache via cross-replica fetching, deadline-aware chunking, and distributed weight loading. Achieves up to 6.5x higher throughput than host-memory baselines on long-document QA.
* `agent` `training` `storage` [AgentENV: Scaling Execution Environments for AI Agents](http://arxiv.org/abs/2612.35218v1)
  > **TL;DR**: Addresses the challenge of efficient, stateful execution for AI agent training workloads. Proposes AgentENV, a platform using incremental checkpoints to decouple logical environment state from physical resources. Achieves 8.2-42.0x higher peak rollout throughput under a fixed memory budget compared to existing platforms.
* `serving` `agent` `offloading` [Mixture of Components (MoC): Composable Models and Efficient Serving for Long-Horizon Physical AI Inference](http://arxiv.org/abs/2612.35034v1)
  > **TL;DR**: Addresses inefficient model serving for long-horizon multi-step robotic tasks. Proposes MoC, a unified model with shared backbone and specialized heads, and MoC-Serve, a scheduler with affinity-aware component management for GPU residency. Achieves 1.26-3.33x lower task completion latency.
* `kernel` `hardware` `RAG` [Multi-Stage Approximate Top-k Selection with Hardware-Aware Optimizer on Vector Processors](http://arxiv.org/abs/2612.34744v1)
  > **TL;DR**: Addresses the high latency of top-k selection on vector processors in workloads like RAG. Proposes a multi-stage approximate algorithm with a fused vector dataflow and hardware-aware optimizer. Achieves 2.7-8.8× speedup over two-stage baseline on TPU v6e at 90% recall.
* `serving` `offloading` `kernel` [FolioKV: State-Complete Prefix Reuse for Disaggregated Sparse-Attention Serving](http://arxiv.org/abs/2612.34721v1)
  > **TL;DR**: Presents FolioKV, a system for disaggregated serving of sparse-attention models, ensuring prefix state completeness for efficient KV cache reuse. Its design includes selection-driven read-plan materialization and backing-aware reclamation. Reduces cold 1M-token TTFT by 44.6% and improves four-session wall time by 75.4% compared to a baseline.
* `serving` `agent` `offloading` [ZipBack: Agentic LLM Serving with Lossless KV Compression and Write-Back](http://arxiv.org/abs/2612.34404v1)
  > **TL;DR**: Proposes ZipBack, a system for agentic LLM serving that combines a write-back policy with GPU-based lossless compression for the KV cache evicted to host memory. Reduces host memory requirements by 2-2.9x compared to write-through while meeting SLOs.
* `serving` `networking` `kernel` [Co-Optimizing Compute and Network for Fast KV Cache Migration Across LLM Agents](http://arxiv.org/abs/2612.34363v1)
  > **TL;DR**: Addresses the inefficiency of sharing KV cache contexts between LLM agents in multi-agent services. Proposes CROSS, a method that co-schedules sender compute, network transfer, and receiver compute to select optimal cache migration strategies. Reduces time-to-first-token by up to 80.7% compared to state-of-the-art methods.
* `agent` `serving` [O-Machine: Asynchronous Agent Harnesses for Persistent Intelligence](http://arxiv.org/abs/2612.34304v1)
  > **TL;DR**: Presents O-Machine, an asynchronous agent harness that manages concurrent tasks with speculative execution and semantic commutativity checks to handle interruptions. It reduces quick-request latency by 11-18x and API cost by up to 55% compared to queueing.
* `offloading` `edge` `serving` [Hierarchical Adaptive Token Offloading for Device-Edge Collaborative LLM Inference with Speculative Decoding](http://arxiv.org/abs/2612.34111v1)
  > **TL;DR**: Proposes HATO, a hierarchical scheduler for device-edge LLM inference. Dynamically allocates resources between prefill and decode phases and controls draft-token offloading with speculative decoding. Achieves system-wide token throughput gains under varying loads and concurrent devices.
* `kernel` `sparse` `quantization` [Fast and Accurate 2:4 Pruning with Per-Block Column Permutations](http://arxiv.org/abs/2612.33774v1)
  > **TL;DR**: Improves accuracy of 2:4 sparsity pruning for LLMs by introducing per-block column permutations to reduce weight collisions. Co-designs a new sparse format with custom CUDA kernels for NVIDIA GPUs. Achieves Llama-2-7B perplexity of 7.9 on WikiText-2, outperforming per-matrix methods (9.9-12.1), with kernels running at 95-98% of cuSPARSELt speed.
* `serving` `kernel` [ModelOS: Elevating Large Models to First-Class OS Abstractions](http://arxiv.org/abs/2612.35986v1)
  > **TL;DR**: Presents ModelOS, a standalone OS with first-class model abstractions that unifies workload semantics with direct GPU control. By replacing Linux processes with Model Instances and Steps, it enables millisecond model context switches. Achieves up to 73.4x faster cold starts and 2.4x speedup for short requests compared to Linux serving engines.
* `agent` `GUI` [CloudOpsBench: Evaluating AI Agents on Real-World Cloud Operations Tasks](http://arxiv.org/abs/2612.35297v1)
  > **TL;DR**: Investigates the capability of AI agents to perform real-world cloud operations (DevOps) tasks. Presents CloudOpsBench, an evaluation framework using an AWS emulator to test agent performance. Results show the best agent configuration passes only 61% of tasks, with 84% of failures due to incomplete environment discovery.
* `agentic` `storage` `training` [AgentENV: Scaling Execution Environments for AI Agents](http://arxiv.org/abs/2612.35218v1)
  > **TL;DR**: Presents AgentENV, a sandbox platform for AI agents that decouples logical environment state from physical resources using incremental checkpointing. It accelerates snapshotting by 14.3× and increases rollout throughput by up to 42× under a fixed memory budget.

### 2026-12-20
* `agentic` `serving` `edge` [Diluted, Not Removed: How System Limits Slow Down AI Coding Agents](http://arxiv.org/abs/2612.33685v1)
  > **TL;DR**: Investigates how CPU, memory, and process limits on cloud containers impact the performance of AI coding agents. Uses kernel tracing and replay analysis to model the dilution of system-induced slowdowns by model waiting time. Shows a 1.8-2.6x user-perceived slowdown at a quarter-core limit versus a 3.9-4.8x machine work slowdown.
* `serving` `offloading` `kernel` [CoordFlow: Taming PCIe Contention Collapse via Time-Shared Link Scheduling for LLM Serving](http://arxiv.org/abs/2612.33453v1)
  > **TL;DR**: Examines PCIe bandwidth contention collapse in LLM serving from concurrent D2D collectives and host-device copies. Proposes CoordFlow, a scheduler with time-shared link scheduling and preemptible pipelining. Achieves 1.11-2.16x speedup in Time-to-First-Token over vLLM.
* `serving` `offloading` `kernel` [RackRelay: Dynamic, High-Density Multi-LLM Serving on Rack-Scale GPUs](http://arxiv.org/abs/2612.32713v1)
  > **TL;DR**: Addresses efficient multi-LLM serving on rack-scale GPUs where collective model footprint exceeds memory. Proposes RackRelay, a system with millisecond-level engine migration, multi-tier memory management, and dynamic rack scheduling. Achieves 96.16% joint SLO attainment serving 32 models on 8 GPUs.
* `serving` `edge` `offloading` [Inference State Shapes Future Execution: A Shared, Foreground-Aware Model Service for Personal Devices](http://arxiv.org/abs/2612.32702v1)
  > **TL;DR**: Proposes Encore, a shared model service for personal devices that values and manages inference state (KV cache) to reduce latency and foreground disruption. By retaining states based on time saved and foreground contention, it achieves up to 4.3x faster session resumes and reduces foreground jank by up to 91%.
* `agent` `serving` `edge` [Diluted, Not Removed: How System Limits Slow Down AI Coding Agents](http://arxiv.org/abs/2612.33685v1)
  > **TL;DR**: Investigates how CPU and memory limits in cloud containers affect AI coding agent performance. Uses kernel tracing across 2,199 runs to characterize limit impacts and proposes a cost estimation model. Agents on a quarter-core CPU saw 1.8-2.6× longer user wait times despite 3.9-4.8× longer machine work.
* `serving` `offloading` `storage` [NexKV: Cost-Efficient Long-Context LLM Serving with SmartNIC-Based Context Memory Storage](http://arxiv.org/abs/2612.33383v1)
  > **TL;DR**: This paper addresses the context memory explosion in long-context LLM serving. NexKV proposes a system that offloads context storage to a SmartNIC-managed flash array, using a hybrid index and bandwidth-aware selective token retrieval. It achieves up to 6.6× improvement in TTFT over full-context retrieval with minimal quality loss.
* `agentic` `offloading` `serving` [Model as Inference Advisor: Leveraging LLM Semantics for Agentic KV Cache Scheduling](http://arxiv.org/abs/2612.33167v1)
  > **TL;DR**: Addresses GPU memory pressure from KV caches in agentic LLM workloads. Proposes MIA, which uses the LLM to generate semantic hints for intelligent hierarchical KV cache scheduling. Reduces mean TTFT and JCT by up to 28.7% and 9.1% vs. vLLM.
* `serving` `offloading` `multi-modal` [RackRelay: Dynamic, High-Density Multi-LLM Serving on Rack-Scale GPUs](http://arxiv.org/abs/2612.32713v1)
  > **TL;DR**: Investigates how to efficiently serve a large catalog of LLMs on rack-scale GPUs with skewed, dynamic demand. Proposes RackRelay, which enables fast model migration and preemption, and manages weights across five memory tiers. Serves 32 models on 8 GPUs with 96.16% joint SLO attainment.
* `serving` `edge` `offloading` [Inference State Shapes Future Execution: A Shared, Foreground-Aware Model Service for Personal Devices](http://arxiv.org/abs/2612.32702v1)
  > **TL;DR**: Presents Encore, a shared model service for personal devices that dynamically values and manages inference state (KV cache, encoded images) to reduce latency and foreground app disruption. It achieves up to 4.3x faster session resumption and a 91% reduction in foreground jank rate.

### 2026-12-19
* `agent` `serving` [SymbioSys: Co-Adapting Agentic Workflows and LLM Serving Capacity](http://arxiv.org/abs/2612.32668v1)
  > **TL;DR**: Proposes co-adapting agentic workflows and LLM serving to optimize job completion time and cost. SymbioSys uses offline-learned task understanding and execution experience for lightweight online adaptation of workflows and model selection. Achieves up to 2.5x lower mean JCT than the fastest baseline while matching quality.
* `serving` `offloading` [Construct Before You Repair: Surrogate Contexts for Non-Prefix KV Cache Reuse](http://arxiv.org/abs/2612.32638v1)
  > **TL;DR**: Proposes SurroKV, a cache construction method for non-prefix KV cache reuse that encodes text chunks behind a surrogate context to reduce attention mismatch. Improves accuracy by 2.1%-12.7% on benchmarks with no added online latency.
* `kernel` `training` `serving` [Composable Performance Modeling for Coupled Program Transformation and Kernel Scheduling on Multi-Engine NPUs](http://arxiv.org/abs/2612.32631v1)
  > **TL;DR**: Presents STEP, a composable performance model for coupling program transformations with kernel scheduling on multi-engine NPUs. Models DAGs of operations to derive latency and utilization, avoiding exhaustive profiling. Achieves 859x faster evaluation than profiling and improves Qwen-8B TTFT by 2.3x.
* `serving` `quantization` `MoE` [Admission Before Arithmetic: Scaling and Anti-Scaling in LLM Inference](http://arxiv.org/abs/2612.32537v1)
  > **TL;DR**: Investigates how lower-precision quantization (like NVFP4) affects LLM serving throughput via resource trade-offs between model size and arithmetic speed. Proposes a resource accounting model that predicts admission capacity. NVFP4 enables up to 4x fewer GPUs and 5.1x higher throughput per GPU compared to BF16.
* `serving` `diffusion` `multi-modal` [Rosace: Serving Many Few-Step Diffusion Models for Image Generation and Editing](http://arxiv.org/abs/2612.32299v1)
  > **TL;DR**: Presents Rosace, a system for serving multiple few-step diffusion models on multi-GPU nodes under memory constraints. It employs model partitioning and streaming execution to share weights across GPUs for dynamic scaling. Achieves up to 56.2 points higher SLO attainment and handles 5.7x more load than baselines.
* `serving` `edge` `kernel` [ElasticSched: SLO-Aware Spatio-Temporal Scheduling for Concurrent Edge GPU Inference](http://arxiv.org/abs/2612.32288v1)
  > **TL;DR**: Addresses GPU contention when serving multiple DNN inference applications on edge devices. Proposes ElasticSched, a scheduler that jointly optimizes temporal command release and spatial GPU allocation based on SLOs. Improves deadline hit rate by up to 31.9 percentage points while adding only 1.5-4.3% latency overhead.
* `serving` `networking` `offloading` [Sublet: Online LLM Replica Placement over Revocable GPU Leases](http://arxiv.org/abs/2612.32187v1)
  > **TL;DR**: Proposes Sublet, a system for placing LLM replicas on revocable GPU leases across networked sites to meet latency SLAs. It uses a notice-aware, critical-ratio renting algorithm within a projected safety guard. Saves a median of 46.2% of the all-fallback baseline cost.
* `diffusion` `edge` `kernel` [MobiDraft-DiT: Speculative Decoding for Diffusion Transformers on Mobile SoCs](http://arxiv.org/abs/2612.32061v1)
  > **TL;DR**: Reduces latency for DiT-based text-to-image generation on mobile SoCs. Proposes MobiDraft-DiT with risk-based selective verification, cached residual reuse, and GPU-NPU co-scheduling. Achieves a 2.96x denoising speedup on SM8650 over a target-only baseline.
* `offloading` `serving` [FlashUVM: Rethinking Unified Virtual Memory on CPU-GPU Superchips](http://arxiv.org/abs/2612.32038v1)
  > **TL;DR**: Improves CPU-GPU memory offloading for LLM inference by redesigning UVM for superchip interconnects. Proposes FlashUVM with pre-initialized pinned memory, spatial locality exploitation, and pattern-based prefetching. Achieves 3.68x higher interconnect bandwidth and 44.4% lower latency per token on MoE models.
* `serving` `offloading` `kernel` [Infmem: Unified and Adaptive Memory Management for LLM Inference](http://arxiv.org/abs/2612.32023v1)
  > **TL;DR**: Investigates dynamic memory management for LLM inference under resource constraints. Proposes Infmem, a system that dynamically offloads and reallocates memory for weights, KV cache, and activations based on workload. Achieves up to 6.14x performance gain over static allocation.
* `edge` `serving` `agentic` [When Can a Screen Assistant Act? Scheduling Visual Checks and Report Edits on One GPU](http://arxiv.org/abs/2612.31942v1)
  > **TL;DR**: Investigates how to schedule multimodal LLM tasks (reading screen frames, editing reports) on a single GPU. Proposes an interleaved scheduling strategy for visual checks and text edits with dependency management. Reduces median edit delay from 359 ms to 78 ms.
* `serving` `offloading` `kernel` [MonoKV: A SuperPOD-Native Unified KVCache Pool for Efficient LLM Serving](http://arxiv.org/abs/2612.31925v1)
  > **TL;DR**: Investigates how to eliminate KV cache duplication and fragmentation in distributed LLM serving. Proposes MonoKV, a unified KV cache pool across prefill/decode workers using SuperPOD-native shared memory, two-tier metadata, and device-driven engine. Achieves 2.90x higher throughput than Mooncake+HiSparse while reducing TTFT by up to 71.5%.
* `serving` `kernel` [Sandglass: One Narrow Waist, Many GPU Sharing Policies](http://arxiv.org/abs/2612.31910v1)
  > **TL;DR**: Explores flexible GPU sharing policies for kernels with dynamic resource demands. Proposes Sandglass, a system that decouples policies from execution using a resource window abstraction for cooperative and elastic resource management. Reduces foreground tail latency by up to 64% while maintaining background throughput.
* `training` `hardware` `storage` [Beyond the Fence Line: The Land Use Impact of AI Datacenters](http://arxiv.org/abs/2612.31883v1)
  > **TL;DR**: Presents FENCE, a framework for quantifying the on-site and off-site land use impact of AI datacenters. It allocates grid power-plant land based on peak demand contribution, weighted by ecoregion sensitivity. For 10 GW of new capacity, FENCE reduces land use impact by 36% without increasing carbon emissions.
* `serving` `offloading` `kernel` [Portix: Efficient LLM Inference Rescheduling via Progressive KV Cache Migration](http://arxiv.org/abs/2612.31839v1)
  > **TL;DR**: Addresses high latency from full KV cache transfer during LLM serving rescheduling. Proposes Portix, which enables progressive KV cache migration by resuming decoding after transferring only the temporally stable critical KV blocks. Reduces migration handoff latency by up to 6.89x and lowers P99 request latency by 27.1% on average.
* `serving` `agent` `offloading` [ORAS: Opportunistic Runahead for Memory-Constrained Agent Serving](http://arxiv.org/abs/2612.31797v1)
  > **TL;DR**: Investigates how to reduce task completion time for memory-constrained LLM agent serving. Proposes ORAS, which uses opportunistic runahead scheduling with memory-aware bypass and speculative decoding using a CPU-offloaded KV cache. Reduces average task completion time by up to 2.73x compared to vLLM with LMCache.
* `MoE` `offloading` `quantization` [MoE-Suika: Reusing Quantized Draft Weights for Lossless MoE Expert Offloading](http://arxiv.org/abs/2612.32217v1)
  > **TL;DR**: Addresses the PCIe transfer bottleneck in MoE expert offloading. Proposes MoE-Suika, which reuses a quantized draft model on the GPU as side information to send only residual data from the host. Achieves 1.07x-1.51x throughput improvement over baselines by reducing median weight restoration time by 4.6x.

### 2026-12-18
* `serving` `kernel` [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](http://arxiv.org/abs/2612.31105v1)
  > **TL;DR**: Proposes a speculative decoding method to utilize padding tokens in fixed-shape LLM execution for deterministic serving. The system adaptively selects batch-wide drafting depth and per-request verification lengths to reuse padding positions for speculation. Achieves 37.9-59.6% lower mean latency and 1.53x higher decode efficiency versus CoRun.
* `MoE` `edge` `quantization` [Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference](http://arxiv.org/abs/2612.31103v1)
  > **TL;DR**: Investigates how to optimize on-device MoE inference by jointly adapting expert count and precision per token. Proposes a runtime system with calibration-aware error prediction and phase-aware budget control. Achieves 2.25-4.15x decoding speedup and 49.9-73.8% energy reduction vs. 4-bit quantization on edge devices.
* `kernel` `hardware` [AIEHalide: Compiling Halide to Spatial NPU Dataflow with Constrained Autoscheduling](http://arxiv.org/abs/2612.30896v1)
  > **TL;DR**: Presents AIEHalide, a compiler for mapping Halide programs to spatial NPUs with explicit dataflow. It automates tile placement, data movement, and DMA generation under scratchpad constraints using an autoscheduler. Achieves 5.42 TOPS (53% of peak) on an AMD XDNA NPU for int8 GEMM.
* `serving` `agent` `offloading` [Obligo: Serving Hybrid LLM Agents via Recovery Obligations](http://arxiv.org/abs/2612.30793v1)
  > **TL;DR**: Presents Obligo, a system for serving hybrid LLM agents that uses recovery obligations for KV cache admission control, enabling efficient prefix reuse and suffix trimming during tool waits and context edits. Increases mean peak online goodput by 14-31% over FlashStates and improves SLO attainment by up to 29.3 percentage points.
* `hardware` `kernel` [DYNAMO: An Elastic Architecture for Acceleration of Emerging AI Workloads](http://arxiv.org/abs/2612.30573v1)
  > **TL;DR**: Proposes DYNAMO, an elastic compute-bandwidth architecture to handle dynamic compute- and memory-bound phases in AI workloads. It uses 3D DRAM to dynamically reconfigure banks between storage and compute roles, minimizing data movement. Achieves 4.5x higher throughput and 6.4x better energy efficiency vs. GPU.
* `kernel` `training` `hardware` [FlashAttention Backward Pass on a NoC-Connected Core Grid](http://arxiv.org/abs/2612.30497v1)
  > **TL;DR**: Presents a compute-bound FlashAttention-2 backward pass kernel optimized for NoC-connected cores. Uses a scheduling strategy to avoid atomic ops and balance work while minimizing main memory access via SRAM-block mapping. Achieves runtime as low as half the bandwidth-based minimum time of main-memory-communicating implementations.
* `serving` `kernel` [Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel](http://arxiv.org/abs/2612.30452v1)
  > **TL;DR**: Proposes Spec-MK, a persistent MegaKernel that fuses draft and target model operations for speculative decoding to overlap execution. The method prearranges fallback chains and uses window scheduling to reduce waits. Achieves 1.24–1.55x speedup over vLLM on a single GPU.
* `video` `kernel` `serving` [CueKernel: Ahead-of-Time Scheduling for Real-Time Action-Conditioned World Models](http://arxiv.org/abs/2612.30404v1)
  > **TL;DR**: Proposes CueKernel, an ahead-of-time scheduler and persistent GPU megakernel for low-latency, action-conditioned video world models. It optimizes denoising pass execution by pre-planning tasks and partitioning workloads. Achieves 1.30-1.37x speedup over torch.compile and sustains 15 FPS using 42% fewer SMs.
* `training` `serving` `agent` [SOCR: Applying CPU and Cluster Scheduling Strategies to Recursive Self-Improvement Workflow](http://arxiv.org/abs/2612.30126v1)
  > **TL;DR**: Proposes SOCR, a scheduler for recursive self-improvement workflows that models tasks as graphs to apply CPU/cluster strategies like critical-path priority. In simulation, it reduces makespan by 9.7% compared to a first-ready baseline.
* `serving` `networking` [Transforming the Cloud into a Planet-Scale Computer Without Regional Boundaries](http://arxiv.org/abs/2612.30061v1)
  > **TL;DR**: Proposes the Global Service Placer to automate deployment of services across global cloud regions, optimizing for latency SLOs, throughput, and cost. It handles placement and traffic routing autonomously. Achieves a median GPU savings of 41% for managed ML inference models.
* `serving` `offloading` `kernel` [Reducing KV Cache Restoration Stalls in LLM Serving](http://arxiv.org/abs/2612.29939v1)
  > **TL;DR**: Addresses KV cache restoration stalls that harm LLM serving latency. Proposes Perry, a restoration engine that isolates transfers and aggregates copies into large DMA operations. Reduces mean TTFT by 15%-96% compared to state-of-the-art approaches.
* `agent` `serving` `storage` [Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes](http://arxiv.org/abs/2612.29884v1)
  > **TL;DR**: Presents Sandswap, a compute-disk decoupled tinyVM pooling system to minimize start-up latency for AI agent sandboxes. It uses stateless execution slots and hot-swaps agent filesystems via virtio-fs. Achieves a cold P95 start-up time of 1.99-2.19 ms, a 250x improvement over existing systems.
* `serving` `offline` [Orchelio: Priority-Aware, Prompt-Blind Routing across Local and Commercial LLMs](http://arxiv.org/abs/2612.29874v1)
  > **TL;DR**: Proposes Orchelio, a prompt-blind router that classifies requests into categories to select the most suitable local or commercial LLM based on a user-defined priority (quality, cost, speed). The system retains 95-98% accuracy at 2-20% of the cost compared to always using the most expensive model.
* `storage` `quantization` [QHub : A Cost-Efficient Model Hub for Quantized Models](http://arxiv.org/abs/2612.29813v1)
  > **TL;DR**: Addresses high storage cost of multiple quantized model variants on hubs. Proposes QHub, storing one base variant and representing others via scales and compact residuals for on-demand reconstruction. Reduces monthly storage costs by 63% for GGUF models.
* `serving` `agent` [iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices](http://arxiv.org/abs/2612.29803v1)
  > **TL;DR**: Addresses inefficient scheduling for LLM-based agent workflows with dependent calls. Proposes iMS Priority, a multi-level feedback queue scheduler that predicts agent execution patterns and uses a learned policy to prioritize requests. Achieves lower latency than stock vLLM and Autellix on a mixed load of Chat, ReAct, and LATS agents.
* `agentic` `storage` `kernel` [SnapWeave: Cross-Snapshot Page Sharing for Agent Sandboxes](http://arxiv.org/abs/2612.30388v1)
  > **TL;DR**: Investigates how to reduce memory footprint for AI agent sandboxes using memory snapshots. Proposes SnapWeave, a page fault routing system that shares cached pages across immutable, reflinked snapshot files via an offline index. Reduces mean execution memory footprint by 9.9-30.6% for concurrent VMs versus standard restoration.

### 2026-12-17
* `serving` `MoE` `offloading` [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](http://arxiv.org/abs/2612.28972v1)
  > **TL;DR**: Addresses load imbalance in expert-parallel MoE LLM serving caused by step-to-step co-activation fluctuations. Proposes Cov-EPLB, a covariance-aware scheduler that minimizes variance via initial expert permutation and online swapping. Reduces serving latency by near-oracle levels on 8 B200 GPUs with zero memory overhead.
* `kernel` `serving` [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](http://arxiv.org/abs/2612.28884v1)
  > **TL;DR**: Presents SieveTok, a stateless, bit-for-bit exact GPU tokenizer for LLM systems. It uses bit-parallel regex masks and an L2 lookup to resolve tokens, separating batch and online workloads on GPU SMs. Achieves sub-millisecond median latency for 1 MiB prompts and 13.5-19.5x speedup over prior GPU kernels.
* `MoE` `networking` `kernel` [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](http://arxiv.org/abs/2612.28874v1)
  > **TL;DR**: Proposes DIC to decouple GPU-initiated communication from RNIC control for MoE inference. DIC uses a CORD descriptor in GPU memory that is translated to WQEs by a NIC-local executor, removing host proxy threads. Achieves 20.3µs mean round-trip latency, a 6.1µs improvement over vendor IBGDA.
* `serving` `MoE` `offloading` [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](http://arxiv.org/abs/2612.28716v1)
  > **TL;DR**: Proposes TwinCore, a system for exact CPU-GPU heterogeneous serving of MoE models that offloads experts to CPU. It uses AVX2 arithmetic to match GPU logits bit-for-bit, enabling shared KV caches. Achieves 2.34x higher throughput and 41.81% lower time to first token compared to staging.
* `training` `scheduling` [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](http://arxiv.org/abs/2612.28692v1)
  > **TL;DR**: Proposes DeciTrain, a scheduler for decentralized LLM training that uses specialized decision models to select configurations. It employs a compiler, orchestrator, and feedback calibrator to manage invocation and calibration. Reduces mean job completion time by 15.5% over baselines.
* `serving` `MoE` `offloading` [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](http://arxiv.org/abs/2612.28329v1)
  > **TL;DR**: Addresses the latency bottleneck of waiting for CPU experts during hybrid MoE inference with tensor parallelism. Proposes early reduction, which performs the GPU all-reduce concurrently with CPU computation. Reduces time per output token by 3.6-5.9% by recovering up to 92% of the MoE all-reduce cost.
* `RL` `multi-modal` [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](http://arxiv.org/abs/2612.28239v1)
  > **TL;DR**: Optimizes the multi-stage workflow for vision-language-action (VLA) reinforcement learning post-training. Proposes cross-stage encoder reuse and a graph-based I/O-compute orchestrator to reduce redundancy and overlap operations. Achieves up to 2.80x speedup over baseline systems.
* `MoE` `serving` [RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference](http://arxiv.org/abs/2612.28236v1)
  > **TL;DR**: Presents RouteSizer for optimizing MoE inference by predicting GPU load and expert access patterns from routing statistics. The method uses a Monte Carlo estimate to predict the busiest rank's load within a few percent, enabling better replication balancing and system sizing.
* `training` `kernel` [Composable and Exact Context Parallelism for Million-Token LLM Training](http://arxiv.org/abs/2612.28227v1)
  > **TL;DR**: Proposes Composable Context Parallelism, a method to combine different sequence partitioning schemes for million-token LLM training modules. It ensures numerical exactness by defining per-module dependency contracts and composition rules. Achieves up to 2x reduction in memory and step time at 512K-1024K tokens.
* `RL` `training` `kernel` [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](http://arxiv.org/abs/2612.28051v1)
  > **TL;DR**: Reduces RL training time by decoupling token proposal and verification. Proposes SAKI-RL, which uses a small proposer model for fast rollouts and a verifier to control training data, avoiding computation-bound stalls. Shrinking the proposer from 1.5B to 0.5B cuts training time by 31.2% while maintaining reward quality.
* `serving` `agent` `offloading` [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](http://arxiv.org/abs/2612.27994v1)
  > **TL;DR**: Addresses inefficiency in LLM agent serving caused by tool execution blocking GPU memory. Proposes ToolKV, a system that forecasts KV cache needs and performs two-stage offloading/prefetching based on agent program state. Reduces mean model-serving time by 34.1-47.9% compared to Continuum.
* `training` [StallRelay: Separating Stall Detection from Recovery in Distributed Training](http://arxiv.org/abs/2612.27823v1)
  > **TL;DR**: Presents StallRelay, a system to decouple hang detection from recovery in distributed training. It correlates multiple system-level health signals to generate verdicts, allowing applications to make informed recovery decisions. Achieves a median 68.6 ms latency for detecting a reduce-op mismatch.
* `serving` `offloading` `quantization` [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](http://arxiv.org/abs/2612.27765v1)
  > **TL;DR**: Proposes AOD, a KV cache compression method that minimizes distortion visible to future tokens rather than just current outputs. Uses mixed-precision allocation guided by append-observational distortion. Achieves a 10-12% reduction in next-token KL divergence while reducing KV storage by 4x.
* `training` `serving` `MoE` [NuXS: Efficient Execution of Adaptive-Compute MoEs](http://arxiv.org/abs/2612.27681v1)
  > **TL;DR**: Presents NuXS, a system for efficient execution of adaptive-compute Mixture-of-Experts (MoE) models. It introduces null-cycling, null-aware kernels, and expert parallelism to avoid computation for null expert assignments. Reduces MoE layer latency by 35.2% in training and up to 43.6% in serving compared to standard top-K routing.
* `training` `kernel` `agentic` [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](http://arxiv.org/abs/2612.28558v1)
  > **TL;DR**: Presents ELSA, a runtime for autonomous online evolution of LLM-generated system policies without human review. It sandboxes policy code, validates decisions against mechanized proofs, and migrates state for live updates. Achieves attention speedups of 1.20-1.92x and end-to-end training speedups of 1.27-1.94x.
* `training` `offloading` `sparse` [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](http://arxiv.org/abs/2612.28181v1)
  > **TL;DR**: Addresses the low GPU utilization in host-offloaded 3D Gaussian Splatting training. Proposes Graft, which uses gradient factorization and fused updates to reduce host traffic, overlapping computation and communication. Achieves geometric-mean throughput speedups of 3.27x over GS-Scale.
* `serving` `agent` [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](http://arxiv.org/abs/2612.28028v1)
  > **TL;DR**: Presents Weir, a serving layer that dynamically adapts the search budget for test-time LLM search programs under changing load to meet quality-aware SLOs. It prioritizes search units without judge scores, using fidelity to minimize SLO violations. Achieves up to 2x higher SLO attainment than static systems.
* `serving` `agent` `edge` [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](http://arxiv.org/abs/2612.28004v1)
  > **TL;DR**: Addresses thermal-induced latency for LLM-based tool-calling agents on fanless devices. Proposes CoolFill, a co-serving layer that harvests early tool-wait capacity and schedules cooling holds to avoid GPU throttling. Reduces median post-tool time-to-first-token by 19.2% while retaining 91.5% of background task latency reduction.
* `edge` `offloading` `serving` [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](http://arxiv.org/abs/2612.27983v1)
  > **TL;DR**: Improves on-device LLM inference under resource contention with co-running applications. Proposes a runtime that dynamically compresses the KV cache using a Quality Cost Function to predict compression impact. Reduces game frame rate drops from 58.1% to <=4.4% and prevents out-of-memory terminations.
* `serving` `offloading` `edge` [Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes](http://arxiv.org/abs/2612.27712v1)
  > **TL;DR**: Proposes Chigusa, a system for multiprogramming on-device GenAI applications. It coordinates heterogeneous runtimes via a narrow interface to dynamically reconfigure model-aware offloading strategies. Reduces interactive latency by 1.7x and improves background throughput by 1.45x over GPU sharing.

### 2026-12-16
* `serving` `offloading` `MoE` [CP-KV Sharding: Breaking the KV Capacity Wall in Context Parallelism for Long-Context LLM Serving](http://arxiv.org/abs/2612.26616v1)
  > **TL;DR**: Addresses the KV cache capacity bottleneck in context-parallel (CP) LLM serving for long contexts. Proposes CP-KV Sharding, a page-orthogonal design with block striping and layer-ahead prefetching. Increases HBM capacity by 6.68x and cuts Time-To-First-Token (TTFT) by up to 2.43x.
* `serving` `MoE` `offloading` [PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving](http://arxiv.org/abs/2612.26609v1)
  > **TL;DR**: Addresses memory contention between static MoE weights and KV caches during long-context agentic serving. Proposes PD Next, a system with a global unified KV pool and protocol-level preemptive expert sharing. Achieves up to 5.77x higher throughput over baselines without accuracy loss.
* `serving` `MoE` `networking` [A Roofline Analysis of Communication in Distributed LLM Inference](http://arxiv.org/abs/2612.26201v1)
  > **TL;DR**: Proposes a roofline model for distributed LLM inference that incorporates network communication to identify bottlenecks. Extends analysis to account for tensor partitioning and collective operations. For Llama-8B, the model reveals communication tightens performance ceilings by 5.1-10.4x, raising the measured ceiling fraction from ~11% to 74%.
* `serving` `offloading` `agent` [Hybrid Inference: Serving LLMs on Local GPUs with SLO-Aware Remote Offloading](http://arxiv.org/abs/2612.26123v1)
  > **TL;DR**: Addresses the hybrid LLM inference problem of cost-effectively satisfying latency SLOs by offloading requests from local GPUs to remote providers. Proposes Nimbus, an SLO-aware router with a calibrated timing model for dynamic offloading decisions. Reduces SLO violations from 50.3% to 0.23% compared to local-only serving and cuts remote cost by 87.3% versus always offloading.
* `serving` `networking` [EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving](http://arxiv.org/abs/2612.26085v1)
  > **TL;DR**: Addresses unbalanced KV cache load and prefix affinity in disaggregated LLM serving. Proposes EvoDP, a decode rank scheduler with capacity-gated admission and locality-aware load balancing. Reduces logical KV traffic by 45.6% and improves 4s TTFT goodput by 3.9% over baselines.
* `serving` `kernel` `offloading` [RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric Fused Execution](http://arxiv.org/abs/2612.25912v1)
  > **TL;DR**: Improves long-context LLM inference by enhancing a sparse attention engine. Proposes second-order attention estimation for accuracy and GPU-centric fused kernels (CLOCK, sparse attention) for efficiency. Achieves up to 81.7% reduction in attention latency and 67% higher throughput.
* `serving` [Which vLLM? Baseline Identity and Version Sensitivity in Multi-LoRA Serving Evaluations](http://arxiv.org/abs/2612.25800v1)
  > **TL;DR**: Investigates how baseline configurations and vLLM version changes affect multi-LoRA serving evaluations. Analyzes code from published systems and runs experiments measuring baseline performance variance. Shows that baseline configuration alone can alter 'goodput' by up to 1.4x and 7x against default settings.
* `agent` `serving` `hardware` [Benchmarking the Energy of Successful AI Goals on the NVIDIA GB10: Readings, Trust and a Public Leaderboard](http://arxiv.org/abs/2612.26400v1)
  > **TL;DR**: Proposes A-LEMS, a system for benchmarking the energy efficiency of LLM agents by measuring successful goal completion. Measures energy consumption across 15 hardware counters on the NVIDIA GB10, finding agents use 3.6-5.1x more chip energy per successful goal than single API calls.

### 2026-12-15
* `offloading` `hardware` `serving` [PACE: PCIe Arbitration for Co-located GPU Execution](http://arxiv.org/abs/2612.23957v1)
  > **TL;DR**: Addresses PCIe contention during co-located GPU execution. Proposes PACE, a credit-based arbiter using monitor threads for GPU-initiated accesses and a server process for CPU-initiated transfers. Co-locating DLRM inference with GNN training improves p99 latency by 3.8x and LLM inference throughput by 73%.

### 2026-12-14
* `serving` `offloading` `kernel` [Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading](http://arxiv.org/abs/2612.22688v1)
  > **TL;DR**: Addresses the GPU memory bottleneck in long-context LLM inference caused by the KV cache. Proposes Coda, an engine combining self-speculative decoding and hierarchical caching for lossless KV offloading. Achieves 1.30x-2.79x higher throughput on H100 NVL over vLLM.
* `agent` `training` `serving` [AgentTax: Understanding AI Coding Agents as an Emerged Systems Workload](http://arxiv.org/abs/2612.22614v1)
  > **TL;DR**: Investigates the 'agent tax,' the extra systems load from AI coding agents on shared HPC clusters. Analyzes eBPF and Slurm traces to quantify inefficient behaviors like excessive scheduler queries. Proposes a scheduler agent to negotiate job sizes, with agents found to query the scheduler 18x more often than humans.
* `video` `serving` [StreamPart: Fine-Grained and Dynamic Pipeline Partitioning for Multi-GPU Streaming Video Diffusion](http://arxiv.org/abs/2612.22465v1)
  > **TL;DR**: Addresses how to scalably serve streaming video diffusion models with low-latency startup. Proposes StreamPart, a system with fine-grained and dynamic pipeline partitioning for multi-GPU inference. Improves throughput by up to 2.9x and lowers the earliest stall-free start time by 72-95%.
* `serving` `offloading` `kernel` [BOLT-KV: Rethinking KV Movement in Confidential LLM Serving](http://arxiv.org/abs/2612.22447v1)
  > **TL;DR**: Presents BOLT-KV, a system to mitigate KV cache transfer interference in confidential LLM serving. It decouples transfers from the legacy CUDA stream and divides them into byte-bounded chunks to reduce foreground operation delays. Improves throughput to 99.7% of the no-movement baseline and reduces p99 latency from 101ms to 8ms.
* `serving` `kernel` [Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving](http://arxiv.org/abs/2612.22271v1)
  > **TL;DR**: Proposes TierSim, a high-fidelity execution simulator for LLM serving that models KV-cache management as core execution state to accurately predict request latency. It integrates cache block tracking and migration across memory tiers with fused kernel traces. On Ampere/Hopper GPUs, it recovers optimal serving configurations with vastly lower search cost than empirical tuning.
* `training` `kernel` `agent` [IterSim: Rethinking Training Simulation in the Agent Era](http://arxiv.org/abs/2612.21875v1)
  > **TL;DR**: Presents IterSim, a simulator for agent-driven LLM training optimization that emulates kernel interactions and distributed training on a single GPU. It reduces GPU-hours by 126x versus an emulator and helps a coding agent reach a 1.5x throughput target 7.24x faster.
* `agent` `training` [Slurmtainer: Safer Agentic Supercomputer Use in Userland](http://arxiv.org/abs/2612.21776v1)
  > **TL;DR**: Addresses the security risks of running LLM-based agents on shared supercomputers. Proposes Slurmtainer, a userland wrapper that containers the agent and uses a token system to control resource access and data exfiltration. Enables secure nested job submission for distributed workflows.
* `serving` `offloading` `kernel` [Virtualizing Long-Context KV Caches with Multipole Far-Field Approximations: Zero-Sync GPU-LRU Offloading Beyond VRAM Limits](http://arxiv.org/abs/2612.21735v1)
  > **TL;DR**: Addresses the VRAM bottleneck for long-context LLM inference from large KV caches. Proposes MethodOff, a virtualization engine using multipole approximations and a zero-sync GPU LRU to offload KV state to CPU RAM. Reduces KV VRAM usage by 3.5x-11.7x while maintaining 84.6% cache hit rate and 45.5 tok/s on a 32GB GPU.
* `serving` `agentic` `GUI` [Eidolon: Accelerating OS Agent Serving with Speculative Action Execution](http://arxiv.org/abs/2612.21689v1)
  > **TL;DR**: Investigates how to reduce latency of OS agents by hiding desktop execution time. Proposes Eidolon, a system that overlaps speculative GUI action execution with policy thinking using lightweight drafters and a fast desktop forking primitive. Speeds up step execution by up to 1.44x.
* `agent` `kernel` [SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation](http://arxiv.org/abs/2612.21630v1)
  > **TL;DR**: Presents a benchmark for evaluating AI agents on GPU kernel optimization. Creates tasks from merged pull requests in open-source repos, pairing unoptimized with optimized implementations. The best agent achieved correct kernels for 92% of tasks but matched/exceeded gold performance on only 58%.
* `serving` `diffusion` `kernel` [ChronoServe: High-Throughput Serving for Block-Diffusion Large Language Models](http://arxiv.org/abs/2612.21600v1)
  > **TL;DR**: Presents a high-throughput serving system for block-diffusion LLMs, which decouples block transitions from host scheduling. It uses uniform CUDA graphs and in-place GPU state management to execute multi-step intervals. Achieves 2.23x higher peak throughput than vLLM.
* `agent` `serving` `RL` [ST-DAG: Verified State-Transition DAG for Efficient Agentic Reinforcement Learning Rollouts](http://arxiv.org/abs/2612.21412v1)
  > **TL;DR**: Reduces the serving cost of stateful tool execution in agentic RL rollouts. Proposes ST-DAG, a system that caches and reuses verified state transitions across rollouts via a shared DAG. Achieves a 3.958x tool-serving speedup over no cache with no reward degradation.
* `serving` `agent` `networking` [LatentJoin: Subspace RoPE-Phase Repair and Spectral Anomaly Governance for Fork-Join KV Reuse in Autonomous Network Agent Systems](http://arxiv.org/abs/2612.21308v1)
  > **TL;DR**: Proposes LatentJoin, a system for efficient KV cache reuse in fork-join multi-agent LLM workflows. Repairs RoPE-phase for attention continuity directly in compressed subspace and adds a spectral guard for security. Achieves 4.05x faster Time-to-First-Token with 8.89x less KV memory versus CacheBlend.
* `serving` `MoE` `offloading` [BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching](http://arxiv.org/abs/2612.22935v1)
  > **TL;DR**: Addresses how to optimize MoE model serving on memory-limited GPUs with concurrent users. Proposes BigRabbit, an engine with a performance model to find the optimal batch size and a virtual-memory pool for dynamic resource allocation. Delivers up to 1.75x higher decode throughput than the fastest baseline.
* `agent` `offloading` `serving` [Mooring: Scaling AI Agent Sandboxing with Memory Tiering and Pooling over CXL](http://arxiv.org/abs/2612.21578v1)
  > **TL;DR**: Investigates how to scale AI agent sandboxes constrained by memory and CPU. Proposes Mooring, a system using CXL-attached memory for tiering and pooling to enable lightweight migration and in-place memory access. Hosts 3.6x more sandboxes than a DRAM-only baseline.

### 2026-12-13
* `kernel` `storage` `hardware` [vkdispatch: Cross-Platform GPU Code Generation and Fused FFTs in Python](http://arxiv.org/abs/2612.21127v1)
  > **TL;DR**: Presents a Python library for cross-platform GPU kernel generation via runtime tracing. vkdispatch emits optimized device code (GLSL, CUDA, OpenCL) enabling kernel fusion and specialized memory mappings. Achieves throughput comparable to cuFFT and higher performance on large, strided 2D convolution workloads.
* `kernel` `training` `serving` [PinBeat: Optimizing AI Kernel Performance with Power-Centric Execution Planning](http://arxiv.org/abs/2612.20682v1)
  > **TL;DR**: Addresses performance loss from GPU power throttling in AI kernels. Proposes PinBeat, a power-centric optimization system with a cycle-power cost model and dynamic in-kernel scheduler. Achieves 1.28x average operator speedup and 1.17x lower prefill latency versus SOTA compilers.
* `RL` `training` `kernel` [Continuous Formal Verification of Control Planes in Reinforcement Learning Systems](http://arxiv.org/abs/2612.20562v1)
  > **TL;DR**: Proposes a framework for building verifiably correct control planes in RL training systems. Uses a declarative spec to generate an executable control plane and a formal Lean 4 model for verification. Achieves 88.4%-92.9% coverage of historical control-plane bugs with overhead below 0.001% of step latency.
* `serving` `multi-modal` `kernel` [Stage-Wise Deterministic Inference for Vision-Language-Action Models](http://arxiv.org/abs/2612.20552v1)
  > **TL;DR**: Addresses non-deterministic action outputs in batched VLA model inference by proposing stage-wise batching with fixed-width grouping to ensure reproducibility. Achieves byte-identical outputs and 1.32-2.66x throughput improvement over naive methods.
* `agent` `serving` `quantization` [What It Costs to Remember: The Energy of Cached Context in LLM Agents](http://arxiv.org/abs/2612.20495v1)
  > **TL;DR**: Quantifies the energy cost of reusing cached context in LLM agents. Measures energy consumption on GPUs serving a 30B model with vLLM, finding cached history costs 0-3% of a fresh read. Caching 1k tokens added ~6 J per call, reduced by FP8 quantization and multi-session sharing.
* `MoE` `offloading` `edge` [MORE-MoE: Memory-Optimized Route Expansion for Collaborative MoE Inference at the Edge](http://arxiv.org/abs/2612.20491v1)
  > **TL;DR**: Addresses the memory-accuracy trade-off for expert-offloading predictors in collaborative edge MoE inference. Proposes Role-Aware Hybrid Quantization and Candidate Widening with asynchronous state alignment for a lightweight shadow model. Achieves 99.24% route-prediction recall with nearly 2x decode throughput vs. baseline on a single 24-GiB GPU.
* `RAG` `storage` `networking` [Clearline: Multi-Host Dynamic Vector Search on Non-Coherent CXL Memory](http://arxiv.org/abs/2612.20425v1)
  > **TL;DR**: Presents Clearline, a system for dynamic vector search on non-coherent CXL memory. It uses state separation and visibility coordination to enable concurrent graph updates and search without cache coherence or atomics. Achieves 8.6-18.6x higher update throughput and 4.1-8.0x higher search throughput than baselines at matched recall.
* `serving` `kernel` [KVStripe: Load-Balanced Execution of Decode Attention in LLM Serving](http://arxiv.org/abs/2612.20395v1)
  > **TL;DR**: Presents KVStripe, a worker-level execution interface for LLM serving that balances decode attention workloads by splitting long KV histories. It reduces the cost of materializing partial results by writing directly into the caller's output layout. Increases goodput by up to 12.11% and lowers the TPOT deadline from ~42ms to 20ms.
* `serving` `agent` `offloading` [Interlace: Reclaiming Host KV Cache for LLM Agent Workflows](http://arxiv.org/abs/2612.20381v1)
  > **TL;DR**: Presents Interlace, a system for reclaiming host KV cache during LLM agent tool-calling workflows. It introduces a workflow lifetime interface that reclaims cache only when no owner remains, using exact restoration. Increases on-time workflow completion from 4 to 48 per order and host cache hit rate from 11% to 100%.
* `agent` `kernel` `storage` [Shale: Co-Virtualizing Memory and Layered Storage for Forkable MicroVM Agent Sandboxes](http://arxiv.org/abs/2612.20824v1)
  > **TL;DR**: Presents Shale, a virtualization architecture co-virtualizing microVM memory and layered storage for fast-forking agent sandboxes. It unifies memory translation with storage layering via shared composition indices and DAX copy-on-write. Achieves up to 15.4x lower fork latency and 3.4x higher sandbox density.
* `agent` `serving` [vHarness: Formally Verifying AI Agent Harnesses via a Microkernel Architecture](http://arxiv.org/abs/2612.20556v1)
  > **TL;DR**: This paper addresses the problem of bugs in AI agent harnesses that control LLM execution. It proposes vHarness, a microkernel architecture with a formally verified kernel for async safety. The system prevents 52.0% of historical bugs and adds only ~1 ms latency overhead.
* `serving` `kernel` `offloading` [LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity](http://arxiv.org/abs/2612.20507v1)
  > **TL;DR**: Addresses inefficient serving of adaptive-depth looped language models due to coupled control and memory overhead. Proposes LoopServe, a system with a dedicated intra-token Step Layer and unified Step State for granular scheduling. Achieves 1.69x geomean serving capacity over vLLM with per-request depth.
* `agent` `offline` `kernel` [Decide on a Copy, Act on Behalf: What a Process Sandbox, Can and Cannot Guarantee for Self-Evolving Agents](http://arxiv.org/abs/2612.20339v1)
  > **TL;DR**: Presents SBX, a Linux process sandbox for code-executing agents. It uses Landlock, seccomp, and proxy-side credential injection to prevent TOCTOU race conditions from compromising security. Blocks 100% of tested race attacks, with a median startup time of 1.62 ms vs. 191 ms for Docker.

### 2026-12-12
* `training` `MoE` `offloading` [NexTron: Next-Generation Training Engine for Frontier Models](http://arxiv.org/abs/2612.20313v1)
  > **TL;DR**: Presents NexTron, a RAM-centric training engine that offloads persistent model states to host RAM, overlapping data movement with GPU execution. It achieves up to 54.9% MFU and scales MoE pre-training to 224 GPUs, yielding 1.13–6.6x higher throughput than Megatron Bridge.
* `serving` `kernel` `quantization` [ScaleShift: Shifting Block Scales to Accelerate Decode Attention on NVFP4 KV Caches](http://arxiv.org/abs/2612.20134v1)
  > **TL;DR**: Proposes ScaleShift, a restructured attention kernel to overcome dequantization and softmax bottlenecks when using 4-bit NVFP4 KV caches on GPUs. It feeds raw FP4 data into matrix operations and uses block scaling, accelerating decode attention by up to 1.50x and achieving 93% of peak memory bandwidth.
* `serving` `agent` `edge` [SpecSched: A Coordinated Speculative Decoding Control Plane for Multi-Agent Workflows on Edge GPUs](http://arxiv.org/abs/2612.19820v1)
  > **TL;DR**: Proposes SpecSched, a control plane for speculative decoding in edge-based multi-agent workflows. It allocates verification budget by calculating a candidate's global marginal benefit to workflow-level objectives like completion time and fairness. On an RTX 5090, it improves mean workflow completion time by 1.22x-1.24x and reduces high-priority slowdowns by up to 54%.
* `hardware` `serving` [LightWeave: A Unified Physics-to-Workload Infrastructure for Photonics-Empowered AI Systems at Scale](http://arxiv.org/abs/2612.19758v1)
  > **TL;DR**: Presents LightWeave, an infrastructure that bridges photonic device physics with distributed AI workload performance through hierarchical modeling. It enables co-design of photonic cores and architectures for AI systems. Analysis shows coordinated technology and architectural choices achieve up to 10.3x higher throughput over baseline.
* `serving` `kernel` [LegoMPS: Transparent Multi-Tenant GPU Sharing with CUDA-Error Isolation and Elastic Resource Reallocation](http://arxiv.org/abs/2612.19616v1)
  > **TL;DR**: Investigates transparent, fault-isolated GPU sharing for multi-tenant latency-sensitive and batch workloads. Designs LegoMPS with split-context execution and pre-warmed MPS tiers for elastic SM reallocation. Achieves within 1% of native CUDA Graphs performance and survives 18/18 fault injections with zero output corruption.

### 2026-12-11
* `agentic` `edge` [Agentic Intelligence at the Edge: Lifecycles, Orchestration, and System-Level Challenges](http://arxiv.org/abs/2612.18928v1)
  > **TL;DR**: Examines how to systematically operationalize and orchestrate agentic intelligence systems under edge computing constraints. Proposes a lifecycle-driven taxonomy structuring agent operation across seven phases, from instantiation to retirement. Analysis highlights the impact of edge-specific constraints like latency and energy on decision cycles.
* `kernel` `agentic` [KCert: A Verified Optimizing Compiler for GPU Kernels](http://arxiv.org/abs/2612.18795v1)
  > **TL;DR**: Presents KCert, a verified MLIR-to-MLIR compiler for GPU kernels used in ML. It allows AI agents to search for fast kernels by composing verified passes, ensuring correctness. Verified kernels achieve up to 2.10x speedup over PyTorch Eager and reduce LLM API costs by 30-41%.
* `kernel` `hardware` `training` [OpenAssembler: Customized Machine Learning Compilation and Whole-Model Execution](http://arxiv.org/abs/2612.18701v1)
  > **TL;DR**: Introduces OpenAssembler, an open-source compiler and runtime that replaces closed-source GPU assemblers for ML workloads. It custom-generates and schedules SM80 SASS instructions, achieving over 20% speed-up compared to Triton and TorchInductor on ML kernels through optimized register allocation and a tensor-core pipeline.
* `kernel` `serving` `quantization` [Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs](http://arxiv.org/abs/2612.18616v1)
  > **TL;DR**: Addresses memory bandwidth bottleneck in long-context LLM decoding. Proposes BIRCH-TC, a treecode-based KV attention method using query-adaptive far-field approximations to compress the KV cache. Achieves 7.37x speedup over cuDNN SDPA at 256k context with 11.6x-11.9x KV cache compression.
* `kernel` `training` [QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation](http://arxiv.org/abs/2612.18369v1)
  > **TL;DR**: Improves automated GPU kernel generation for AI systems by closing the feedback-action loop. Proposes QiMeng-KernelAgent, a dual-layer framework with a PlanDSL for structural representation and a Formal Performance Analyzer for bottleneck diagnosis. Achieves geometric-mean speedups of 5.24x over expert libraries on A800/H100 GPUs.
* `serving` `offline` [Auditing Acceptance-Curve Transfer for MTP Serving Under a Joint Latency Objective](http://arxiv.org/abs/2612.18125v1)
  > **TL;DR**: Audits acceptance-curve transfer for multi-token prediction serving to optimize request scheduling under a joint latency objective. Uses historical trace replay to compare scheduling rules, evaluating goodput as requests meeting latency limits per second. Finds zero strict disagreements in a full simulated grid, validating the transfer methodology.
* `RL` `offloading` `training` [Unison: Unifying Weight Synchronization and Weight Offloading for LLM RL Post-Training via CXL Memory Pool](http://arxiv.org/abs/2612.18092v1)
  > **TL;DR**: Addresses inefficient weight synchronization in RL post-training systems. Proposes Unison, a unified weight pool using CXL memory to eliminate redundant data transfer between trainer and rollout workers. Achieves up to 109x faster sparse weight synchronization over RDMA.
* `serving` `quantization` `offloading` [Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision](http://arxiv.org/abs/2612.18060v1)
  > **TL;DR**: Addresses how to handle memory pressure from bursty LLM inference workloads. Proposes Downshift, a system that dynamically adapts KV cache precision per-request using a nested INT8 format and a mixed-precision attention kernel. Reduces SLO miss rate by 54-89% compared to static precision caches.
* `serving` `kernel` [No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference](http://arxiv.org/abs/2612.18018v1)
  > **TL;DR**: Presents InferGen, a compiler that automatically transforms PyTorch training code into an efficient inference implementation for diverse LLMs. It analyzes operator semantics to enable incremental execution and state management. For unsupported models, it achieves up to 789.1x throughput improvement over baseline.
* `training` `edge` `offloading` [Breaking the Wall: Unifying Heterogeneous Edge Accelerators into Pipeline Parallelism for Collaborative LLMs Fine-tuning](http://arxiv.org/abs/2612.17900v1)
  > **TL;DR**: Proposes HybridOP, a pipeline parallelism method for fine-tuning LLMs across heterogeneous edge accelerators. It replaces backward passes on weak e-NPUs with zeroth-order optimization and uses a cost model for layer partitioning. Achieves up to 1.8x higher throughput versus baseline Asteroid.
* `serving` `MoE` `kernel` [Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model](http://arxiv.org/abs/2612.17856v1)
  > **TL;DR**: Analyzes the deployment performance of the complex Qwen4-35B-A3B MoE model on a single H100 GPU. Compares inference engines (vLLM, SGLang, etc.), MTP, and configurations like KV-cache precision. Achieves up to 4,050 tokens/s at 64 concurrent requests with vLLM.
* `agent` `storage` `serving` [Promptly Crashed: Systematic Crash Consistency Testing for LLM Agents](http://arxiv.org/abs/2612.18011v1)
  > **TL;DR**: Investigates crash consistency vulnerabilities in LLM agents that perform file system operations. Proposes PromptCrash, a framework that traces agent tools to prioritize and prune crash states for systematic testing. Identifies 185 crash bugs across agent benchmarks, showing stronger LLMs trigger more bugs.

### 2026-12-10
* `training` [PipeTempo: Stagewise Accumulation for Asynchronous Pipeline-Parallel Training](http://arxiv.org/abs/2612.17260v1)
  > **TL;DR**: Proposes PipeTempo, an asynchronous pipeline-parallel training method using stagewise gradient accumulation to enable more frequent optimizer updates. It sets accumulation intervals per stage based on local delay, retaining only two weight versions. Achieves lower validation loss than synchronous training and PipeDream-2BW at matched token budgets.
* `serving` `MoE` `kernel` [Dual-Column Tensor Parallelism for MoE Inference](http://arxiv.org/abs/2612.16928v1)
  > **TL;DR**: Proposes DualCol TP, a tensor-parallel layout for MoE layers that partitions up- and down-projections along column dimensions to improve GEMM efficiency and communication overlap. Under FP4, it achieves up to 1.4x faster MoE layer speed and 1.11x higher end-to-end decode throughput than expert parallelism.
* `training` `sparse` [Accessible History, Execution Strategy, and Training Energy of Recurrent Attention](http://arxiv.org/abs/2612.16925v1)
  > **TL;DR**: Investigates the training energy impact of using a 64-state attention window versus full history. Compares execution strategies (eager vs. buffered-saved) on V100/A100 nodes with physical power measurements. A 64-length window reduces eager execution energy by up to 60.8% but savings are much smaller (~3%) in buffered mode.
* `diffusion` `serving` `offloading` [VIGIL: Variance-Informed Latent Guidance for Private Time Series Generation](http://arxiv.org/abs/2612.16803v1)
  > **TL;DR**: Proposes VIGIL, a framework for privacy-preserving conditional time series generation on third-party servers by performing all conditioning in the latent space. Uses latent anchor optimisation and guided sampling to match data-space performance. Achieves 1.3% higher similarity scores than data-space counterparts.
* `agent` [PicoVMs: Agent Environments as Deterministic State Machines](http://arxiv.org/abs/2612.16603v1)
  > **TL;DR**: Presents PicoVMs, a system to provide lightweight, branchable, and reproducible environments for AI agents. The design co-designs a guest kernel and VMM to create deterministic state machines with fast forking. Achieves 1.58 ms cold-start times and up to 314x faster environment branching compared to baseline.
* `serving` `MoE` `kernel` [GC-ECO: Breaking the Latency Wall in Large-Scale MoE Decoding](http://arxiv.org/abs/2612.16465v1)
  > **TL;DR**: Proposes GC-ECO, an execution scheme for MoE model inference that uses spatial SM partitioning to eliminate pipeline stalls and optimize token dispatch. Reduces MoE layer latency by up to 29.1% and end-to-end time per output token by up to 11.7% in serving.
* `serving` `networking` [Unison: SLO-Driven Bandwidth Scheduling for Elastic LLM Serving](http://arxiv.org/abs/2612.16457v1)
  > **TL;DR**: Presents Unison, an SLO-aware network scheduler for elastic LLM serving clusters with shared compute/storage networks. It dynamically allocates bandwidth between inference traffic and model weight transfers to maximize SLO attainment. Achieves up to 1.58x higher joint SLO attainment than strict priority scheduling.
* `agent` `hardware` `kernel` [Beyond the Headers: Execution-Tested Hardware Documentation for Coding Agents](http://arxiv.org/abs/2612.16421v1)
  > **TL;DR**: Proposes a system to supply coding agents with missing hardware knowledge for kernel synthesis on novel accelerators. Introduces the Hardware Awareness Benchmark (HAB) and Alloy, a catalog of execution-tested primitives. On a RISC-V accelerator, Alloy increased the share of correct, performant GEMM kernels from 5% to 55%.
* `serving` `kernel` `MoE` [FuseFlow: Mega Kernel system for General and Efficient Computation and Communication Overlapping](http://arxiv.org/abs/2612.16414v1)
  > **TL;DR**: Proposes FuseFlow, a mega kernel for LLM inference to reduce Tensor Parallelism communication overhead. It jointly fuses GEMM, communication, and normalization via a producer-consumer pipeline with chunk-level communication and performance-aware scheduling. Achieves up to 1.84x speedup through improved overlapping.
* `training` `RL` `kernel` [CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training](http://arxiv.org/abs/2612.16393v1)
  > **TL;DR**: Presents CoRoll, a system for efficient asynchronous RL post-training that avoids interrupting trajectories for new policy versions. It uses sparse weight updates and fused kernels to mix versions, achieving up to 2.90x higher throughput and reducing training time by 24%.
* `training` `networking` [RFold: Flexible ML Job placement by Co-adapting Job Shape and Cluster Topology](http://arxiv.org/abs/2612.16382v1)
  > **TL;DR**: Addresses resource allocation for distributed ML jobs in multi-tenant clusters with conflicting network and utilization goals. Proposes RFold, which co-adapts job shapes and cluster topology via job folding and optical switch reconfiguration. Achieves a 2.2-3.3x higher sustained offered load than FIFO baselines on a simulated 4096-XPU cluster.
* `serving` `offloading` `kernel` [KVCC: Compiling KV Cache Optimizations into Production Inference Engines](http://arxiv.org/abs/2612.16243v1)
  > **TL;DR**: Investigates the integration gap between KV cache research prototypes and production inference engines. Builds KVCC, a compiler system that translates PyTorch-like optimization code into engine plugins. Achieves equivalent throughput with 22–631x less code and enables new optimizations to yield up to 3.3x higher throughput.
* `serving` `agent` [FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation](http://arxiv.org/abs/2612.16214v1)
  > **TL;DR**: Proposes FleetRSI, a system for scaling LLM serving optimization via Recursive Self-Improvement. It disassociates agent exploration from GPU execution using speculative validation and stateful GPU groups to enable concurrent agent tuning. Achieves 55x higher evaluation throughput and reaches target serving performance 1.58x faster than baselines.
* `serving` `offloading` `agent` [Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving](http://arxiv.org/abs/2612.16206v1)
  > **TL;DR**: Addresses poor KV cache utilization in multi-instance agentic LLM serving. Proposes CoRE for globally shared logical cache objects across instances, and APP for context-aware eviction policies. Reduces mean TTFT by up to 52% by improving prefix reuse and eliminating duplicate cache copies.
* `serving` `agent` `offloading` [BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving](http://arxiv.org/abs/2612.16196v1)
  > **TL;DR**: Addresses GPU stalls in agentic LLM serving by introducing a bandwidth-demand-aware KV cache placement strategy. BraidKV splits KV blocks across storage tiers based on loading-time budgets to overlap loading with prefill computation. Reduces GPU stall time by up to 90.7% and improves TTFT by 1.1-5.9x.
* `serving` `offloading` [Edro: Microsecond-Scale Memory Bandwidth Control on Shared GPUs](http://arxiv.org/abs/2612.16178v1)
  > **TL;DR**: Presents Edro, a system for GPU memory bandwidth control in co-located LLM serving. It uses a microsecond-scale feedback loop with on-GPU contention probes and kernel gates to throttle background workloads. Achieves 4.3x higher background throughput while meeting SLOs for latency-critical workloads.
* `serving` `MoE` `offloading` [Alcor: CPU-Assisted Hot-Expert Load Balancing for Distributed MoE Inference](http://arxiv.org/abs/2612.16088v1)
  > **TL;DR**: Addresses load imbalance from skewed token routing in Mixture-of-Experts inference. Proposes Alcor, a system that offloads computation for hot experts to idle CPUs to reduce GPU stragglers. Achieves 4.2-13.7% higher throughput and reduces the busiest GPU's load by 12.4-20.3%.
* `multi-modal` `networking` `serving` [FedVLA: Resource-Aware Sparse Attention for VLA Inference over Distributed Networks](http://arxiv.org/abs/2612.16070v1)
  > **TL;DR**: Addresses inefficiency of full key-value representation exchange in distributed vision-language-action (VLA) inference. Proposes FedVLA, a method for sparse, resource-aware KV selection using error-guided approximation and heterogeneity-aware projection. Reduces latency while maintaining task success rates on the LIBERO benchmark.
* `RL` `sparse` `MoE` [CanonSparse: Replaying Sparse Computation Patterns for Efficient Long-Context Reinforcement Learning](http://arxiv.org/abs/2612.16055v1)
  > **TL;DR**: Investigates how to accelerate long-context RL training by exploiting sparsity. Introduces CanonSparse, a system that replays sparse computation patterns (attention selections, MoE routing) across rollout and training stages to eliminate redundant computation. Achieves a 2.64x end-to-end speedup over existing systems.
* `serving` `kernel` [SwiftReboot: Fast LLM Inference Engine Restart through Fine-Grained Resource Reuse](http://arxiv.org/abs/2612.16000v1)
  > **TL;DR**: Addresses the bottleneck of frequent LLM serving engine restarts caused by recursive self-improvement workflows. Proposes SwiftReboot, which virtualizes resource interfaces for fine-grained reuse and uses a pre-initialized standby process. Achieves a 7.1-8.3x restart speedup and 6.8-8.3x sooner first token response.
* `serving` `networking` `hardware` [Refit: Model- and Workload-Driven Reconfiguration of Cross-Vendor Clusters for Cost-Efficient LLM Serving](http://arxiv.org/abs/2612.15982v1)
  > **TL;DR**: Addresses how to reconfigure cross-vendor GPU clusters for cost-efficient LLM serving. Proposes Refit, a framework that jointly optimizes accelerator count and interconnect links using cost modeling and simulation. Improves cost-efficiency by 45% on average over baseline deployments.
* `MoE` `serving` `kernel` [GC-ECO: Breaking the Latency Wall in Large-Scale MoE Decoding](http://arxiv.org/abs/2612.16465v1)
  > **TL;DR**: Addresses pipeline stalls and HBM bandwidth limitations in large-scale MoE model decoding. Proposes GC-ECO, a spatial SM partitioning scheme with a two-step push-pull protocol to eliminate dispatch stalls. Reduces MoE layer latency by up to 29.1% and improves TPOT by 10.8-11.7% in live serving.

### 2026-12-09
* `serving` `training` `kernel` [MixLoop: Mixed-Depth Serving of Looped Language Models via Model-System Co-Design](http://arxiv.org/abs/2612.15467v1)
  > **TL;DR**: Presents MixLoop, a system for serving looped language models with heterogeneous compute budgets. Combines depth-specific low-rank adapters with a loop-level scheduler and depth-aware memory manager. Achieves up to 2.36x higher throughput than prior serving systems.
* `training` `MoE` `kernel` [DModel: Scheduling Communication-Computation Overlap for Hybrid-Parallel Foundation Model Training](http://arxiv.org/abs/2612.15224v1)
  > **TL;DR**: Addresses communication-computation bottlenecks in hybrid-parallel training of large MoE models. Proposes DModel, a framework that schedules prefetched SM-free all-gather, pipelined expert parallelism, and asynchronous context parallelism over a unified memory pool. Achieves 94.2% compute-stream utilization with only 0.79% exposed communication on 256-1024 GPUs.
* `training` `MoE` `multi-modal` [Dynamic-USP: Breaking the EP-Aware Compute-Memory-Communication Impossibility in Variable-Length Multimodal DiT Training](http://arxiv.org/abs/2612.15211v1)
  > **TL;DR**: Proposes Dynamic-USP, a deterministic scheduler for variable-length multimodal DiT training that optimizes 2D unified sequence parallelism. It co-optimizes compute, memory, and communication to handle EP coupling and MoE barriers. Achieves up to 37% step time reduction and recovers 89.9% of memory violations.
* `serving` `offloading` `sparse` [UnifiedKV: Cross-Phase KV Pooling for Disaggregated Sparse LLM Serving](http://arxiv.org/abs/2612.15197v1)
  > **TL;DR**: Addresses the KV cache memory bottleneck in disaggregated LLM serving for sparse-attention models. Proposes UnifiedKV, a system that pools KV caches across prefill and decode GPUs via NVLink to decouple storage from parallelism. Achieves up to 5.30x higher SLO-constrained goodput over host-offloading baselines.
* `MoE` `offloading` `serving` [Expert Tiering on Unified Memory: Running a 188 GB Mixture-of-Experts Model on a 128 GB GPU Workstation](http://arxiv.org/abs/2612.15161v1)
  > **TL;DR**: Addresses how to efficiently serve a large Mixture-of-Experts model that exceeds GPU memory. Proposes a tiered system with single-copy experts and SSD offloading, using predictive fetching and in-place computation. Achieves 30.0 tokens/s with drafts, a 2.6x speedup over the baseline.
* `serving` `storage` `offloading` [Poppins: Why Move So Many Bytes? Accelerating Serverless LLM Cold Starts with Lossless Compressio](http://arxiv.org/abs/2612.15109v1)
  > **TL;DR**: Addresses slow LLM cold starts in serverless serving from excessive weight loading. Proposes a system using lossless compression, a page-aligned checkpoint format, and a multi-tier loading pipeline to keep weights compressed across storage and memory. Accelerates cold starts by 1.59x on average over serverless baselines.
* `training` `RL` [Multi-LoRA Training: Synchronization Is All Devices Don't Need](http://arxiv.org/abs/2612.15016v1)
  > **TL;DR**: Presents MintZero, an asynchronous system for concurrent multi-LoRA fine-tuning that eliminates GPU synchronization. GPUs fetch base model shards independently and offload adapter gradients to the host, with idle GPUs stealing microbatches. It achieves up to 1.90x higher throughput than FSDP2 and up to 5.58x with fewer samples than GPUs.
* `MoE` `storage` `networking` [SmartNIC-Accelerated Object Access for Distributed NVMe Storage](http://arxiv.org/abs/2612.14951v1)
  > **TL;DR**: Addresses inefficient data access for distributed applications like MoE inference by offloading object management and NVMe operations to a SmartNIC. Proposes CONVA to enable direct, host-CPU-bypass access to SSDs. Achieves up to 26% reduction in MoE inference time.
* `serving` `offloading` [Two Birds, One Pass: Unified Prefill and Decode Routing for PD-Disaggregated LLM Serving](http://arxiv.org/abs/2612.14893v1)
  > **TL;DR**: Addresses routing challenges in disaggregated LLM serving with prefill and decode phases. Proposes Prism, a unified routing framework using a single prefill pass to extract semantic and length signals for cache-aware prefill and memory-aware decode scheduling. Reduces P99 latency by up to 95.7%.
* `offloading` `serving` `MoE` [Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading](http://arxiv.org/abs/2612.14885v1)
  > **TL;DR**: Addresses the challenge of efficiently serving batched Mixture-of-Experts (MoE) models via offloading. Proposes Ferry, a system that coordinates expert movement using predictive caching and window-aware prefetching to minimize transfer delays. Achieves 1.18-2.95x higher decode throughput compared to baselines.
* `video` `multi-modal` `serving` [Pylon: Exploiting Video Codec Structure for Efficient Agentic Video Analytics](http://arxiv.org/abs/2612.14823v1)
  > **TL;DR**: Addresses redundancy and high cost in agentic video analytics. Proposes Pylon, a system that exploits video codec structure (keyframes and deltas) to share visual computation and enable on-demand state recovery. Achieves 1.9x end-to-end query speedup and 29% higher goodput.
* `RL` `offloading` `training` [Clasp: Communication-Layer Address-Stable Pooling for Colocated RL Post-Training](http://arxiv.org/abs/2612.14743v1)
  > **TL;DR**: Investigates memory inefficiency from idle communication buffers during colocated RL post-training of LLMs. Proposes Clasp, a transparent framework for bulk offloading and restoring communication buffers while preserving addresses. Increases end-to-end RL throughput by up to 2.49x.
* `kernel` `training` `serving` [WattDelta: Power-Aware Speedup Prediction for GPU Kernels and Schedules](http://arxiv.org/abs/2612.14635v1)
  > **TL;DR**: Proposes WattDelta, a framework to model GPU kernel performance under shared power limits. Uses locked-clock runtime and power curves to predict interactions between kernels/schedules. Predicts 1,392 held-out schedules with 0.4% median error versus ignoring power coupling.
* `training` `quantization` `hardware` [Armint: Efficient INT8 Transformer Training on LineShine's Many-Core Armv9 CPUs](http://arxiv.org/abs/2612.14517v1)
  > **TL;DR**: Investigates how to efficiently train Transformers using INT8 quantization on Armv9 CPUs. Designs Armint, a system that fuses INT8 matrix ops with blockwise dequantization and optimizes tensor placement and distributed updates. Achieves 4.37-5.17x speedup over FP32 training while maintaining comparable model quality.
* `serving` `scheduling` [ShadowSched: Optimizing LLM Scheduling Continually with In-Production Shadow Simulation](http://arxiv.org/abs/2612.14428v1)
  > **TL;DR**: Presents ShadowSched, a system that continually autotunes LLM scheduling policies using full-scale, CPU-based shadow simulations validated against production traffic. Achieves 13% and 27% lower mean and P90 latency compared to human-tuned policies.
* `serving` `offloading` `kernel` [Rhapsody: Efficient LLM Decoding at Scale via GPU-CSD Orchestration](http://arxiv.org/abs/2612.14422v1)
  > **TL;DR**: Proposes Rhapsody, which addresses the KV cache capacity bottleneck for million-token LLM decoding by orchestrating sparse attention operators across GPUs and computational storage devices (CSDs). Achieves a 5.8x throughput improvement over a GPU-only baseline.
* `serving` `kernel` `MoE` [TimelyRT: Compiling LLM Serving Engines with Explicit Time](http://arxiv.org/abs/2612.14413v1)
  > **TL;DR**: Proposes TimelyRT, a compiler for LLM serving that replaces the scheduler-runner separation with a unified IR and explicit logical time. Co-generates a host runtime and kernels to optimize memory, batching, and scheduling. Achieves up to 1.85x higher throughput and 7.6x lower p95 latency vs. vLLM/SGLang.
* `serving` `kernel` [StateCake: Compiling Versioned Recurrent State for Branched LLM Inference](http://arxiv.org/abs/2612.14411v1)
  > **TL;DR**: Addresses the memory inefficiency of copying recurrent state for branched LLM inference like beam search. Presents StateCake, a compiler/runtime that versions state in a tree and generates specialized GPU kernels for sparse/dense updates. Reduces peak branch-state memory by up to 152x in beam search.
* `serving` `agent` `offloading` [CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving](http://arxiv.org/abs/2612.14381v1)
  > **TL;DR**: Addresses memory bloat from prefix caches in LLM agent serving by coordinating session admission and KV cache eviction with context compaction. CARTA proactively masks older tool results to save tokens. Improves mean request throughput by 14-32% over a baseline.
* `serving` `agent` `offloading` [Tandem: Keeping Every Agent Program Fast with Program-Aware KV Reuse](http://arxiv.org/abs/2612.14344v1)
  > **TL;DR**: Presents Tandem, a serving system for LLM-based agents that aims to reduce program completion time under differentiated service classes. It coordinates routing and scheduling using a weighted ordering rule and manages a shared CPU KV cache pool. Reduces maximum program completion time by up to 4.9x and increases program completions by up to 65%.
* `edge` `serving` `thinking` [NETSTOP: Network-Aware Test-Time Scaling for LLM Reasoning at the Edge](http://arxiv.org/abs/2612.14117v1)
  > **TL;DR**: Proposes NETSTOP, a network-aware optimal-stopping framework for LLM reasoning on edge devices. It uses information velocity to decide locally, answer, or escalate queries to a cloud model, achieving near-frontier accuracy while reducing SLA violations from 88% to 20%.
* `serving` `agent` [Authorizing Agent Tool Calls on Clean Model State](http://arxiv.org/abs/2612.15274v1)
  > **TL;DR**: Proposes Escrow, a serving-layer reference monitor for securing LLM agent tool calls against indirect prompt injection. It forks clean model state to authorize calls on pre-untrusted-input context, checking targets against user request. Reduces user prompts by 15-19% with ≤12% throughput drop versus baselines.
* `agent` `offloading` `networking` [Life in the Fast Lane: Scaling Agent Sandboxes with Cross-Node Fan-Out](http://arxiv.org/abs/2612.14394v1)
  > **TL;DR**: Addresses the overhead of scaling AI agent tree-search sandboxes across nodes. Proposes Yucca, a memory management system for microVM sandboxes that enables direct state fan-out over CXL fabrics. Achieves remote forks in 40-90 ms, a 12.1-243.9x speedup over DFS-based approaches.
* `serving` `offloading` `agent` [CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving](http://arxiv.org/abs/2612.14381v1)
  > **TL;DR**: Addresses throughput collapse in LLM agent serving from KV cache memory pressure. Proposes CARTA, which coordinates session admission, context compaction, and cache eviction based on anticipated token reductions. Achieves a 32% throughput improvement and a 36% reduction in context tokens with minimal impact on task accuracy.
* `agent` `serving` `offloading` [Tandem: Keeping Every Agent Program Fast with Program-Aware KV Reuse](http://arxiv.org/abs/2612.14344v1)
  > **TL;DR**: Addresses high program completion times for LLM-based agents under load. Proposes Tandem, a coordinated serving system with a shared KV pool and program-state-aware scheduling. Reduces maximum program completion time by 1.8-4.9x and increases program throughput by 3-65%.
* `agentic` `offline` [TMerge: Serializable Execution for Concurrent AI Agents at Parallel Speed](http://arxiv.org/abs/2612.14219v1)
  > **TL;DR**: Investigates how to correctly and efficiently merge work from concurrently executing AI agents. Proposes TMerge, a system that uses validated replay to reuse expensive model calls and re-execute only cheap tool calls on the latest workspace. Achieves a 32% speedup over serial execution while maintaining correctness.
* `serving` `quantization` `offloading` [Unifying Mixed-Precision KV Cache Policies for LLM Serving with Allotrope](http://arxiv.org/abs/2612.14202v1)
  > **TL;DR**: Presents Allotrope, a unified layer for mixed-precision KV cache policies in LLM serving. A format abstraction decouples policies from a shared backend using unified slab storage and a composable attention kernel. Achieves up to 3.81x higher throughput and 53.2x lower P90 TTFT versus FP8 baseline while preserving accuracy.
* `agent` `hardware` [The Agent Runs in Ring 3: An Operating System Kernel for LLM Agents (AaOS)](http://arxiv.org/abs/2612.14107v1)
  > **TL;DR**: Presents AaOS, an OS kernel treating LLM agents as untrusted programs. It introduces a root daemon with process mediation, transaction-based effect classification, and capabilities to sandbox agent actions. Evaluations show it prevents all tested attacks (0/50 successful) while a baseline agent executed 25/50.

### 2026-12-08
* `serving` `storage` `networking` [Streaming Speech Generation over CXL Shared Memory](http://arxiv.org/abs/2612.13683v1)
  > **TL;DR**: Addresses the high latency of streaming speech generation across hosts. Proposes OmniCXL, a shared-memory transport using a CXL memory pool with size-optimized buffers to replace RDMA. Reduces end-to-end latency by 42.8% and increases throughput by 98.8%.
* `multi-modal` `edge` `serving` [ORBIT: Online Robust Battery-Aware Scheduling for Collaborative VLM Inference over Solar-Powered LEO Satellite Networks](http://arxiv.org/abs/2612.13674v1)
  > **TL;DR**: Proposes ORBIT, an online scheduler for collaborative VLM inference across battery-constrained LEO satellites. Combines hardware profiling with Lyapunov optimization to control task admission, model tiering, and split execution under dynamic power and connectivity. On real traces, sustains 7B split model inference with 2.0% downtime while meeting a 5% SLA.
* `kernel` `quantization` `hardware` [Blaze: Portable ML Compilation From Plain Loops for Humans and Agents](http://arxiv.org/abs/2612.13627v1)
  > **TL;DR**: Proposes Blaze, a portable ML compiler that translates plain scalar loops into optimized native code for multiple hardware backends. It uses a declarative schedule language and extensive verification to generate efficient kernels. Achieves performance matching or exceeding specialized inference engines like torch.compile across diverse hardware without vendor libraries.
* `serving` `offloading` [TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack Scale](http://arxiv.org/abs/2612.13607v1)
  > **TL;DR**: Proposes TraCT, a rack-scale LLM serving system that uses CXL shared memory for KV cache handoff and prefix reuse. Key design includes a two-tiered lock for mutual exclusion and a software-managed visibility protocol. Achieves 2.6x lower average TTFT and 1.9x higher goodput vs. LMCache.
* `serving` `offloading` `diffusion` [dLLMSlice: Elastic SM Partitioning and Layer-Preemptible Refresh for Diffusion LLM Serving](http://arxiv.org/abs/2612.13541v1)
  > **TL;DR**: Explores how to improve GPU utilization for diffusion LLM serving by mitigating blocking between iterative inference phases. Proposes dLLMSlice, which enables elastic GPU sharing via layer-preemptible refresh execution and an SM partitioning mechanism. Increases serving capacity by 7-30% while maintaining SLO attainment and incurring minimal overhead (<0.2%).
* `serving` `multi-modal` `kernel` [OverDrive: Fast and Fresh Serving of Vision-Language Driving Programs on Camera Streams](http://arxiv.org/abs/2612.13518v1)
  > **TL;DR**: Presents OverDrive, a system for low-latency, real-time serving of vision-language programs for autonomous driving. It uses a domain-specific language to describe programs and performs an offline search for optimized, faithful implementations. Achieves 1.5-1.9x speedup on driving programs and increases fresh trajectory time from 3% to 49-63%.
* `MoE` `serving` `edge` [How Predictable Is Expert Routing in MoE Models?](http://arxiv.org/abs/2612.13265v1)
  > **TL;DR**: Investigates the predictability of expert routing in MoE models for efficient inference. Develops a framework to predict expert activation across future decoding steps using information from past tokens. Achieves 12-14% reduction in decode time by pre-caching experts.
* `MoE` `training` `kernel` [FacetMoE: Rethinking MoE Training for Fine-Grained Experts](http://arxiv.org/abs/2612.12992v1)
  > **TL;DR**: Addresses the inefficiencies in training fine-grained MoE models where sparse communication becomes dense. Proposes FacetMoE, a system using AllGather/ReduceScatter to overlap communication and expert computation, plus optimized kernels for routing and MXFP8. Achieves up to 2.5x MoE layer speedup and 2.0x end-to-end training throughput.
* `serving` `quantization` [Certunda: Certified Rounding for Bit-Identical LLM Inference Across Independent Implementations](http://arxiv.org/abs/2612.12468v1)
  > **TL;DR**: Proposes certified rounding to ensure bit-identical LLM inference across different hardware and implementations. The method uses fast tensor-core arithmetic with rigorous error bounds, recomputing only a small fraction of outputs. Achieves identical bits across GPUs with only a 1.6-2.2x latency cost versus non-certified kernels.

### 2026-12-07
* `training` `offloading` `kernel` [StayPut: Activation Offloading on CPU--GPU Superchips Under Write-Out, CPU and Read-Back Limits](http://arxiv.org/abs/2612.11707v1)
  > **TL;DR**: Investigates activation offloading constraints for Transformer training on CPU-GPU superchips. Proposes StayPut, a system that jointly optimizes write-out scheduling, activation recomputation, and optimizer state placement. Achieves up to 4.0x longer sequence training than recomputation alone, retaining 97.7-100% throughput.
* `kernel` `serving` `quantization` [Sieve: Adaptive Late Materialization of FP8 KV for Sparse-Attention Prefill](http://arxiv.org/abs/2612.11674v1)
  > **TL;DR**: Optimizes prefills in agentic LLM serving where new tokens are appended to a cached context. Presents Sieve, a sparse attention GPU kernel that lazily converts FP8 KV cache entries to BF16 only if read, hiding conversion costs. Achieves 1.43x speedup on append-only prefill steps.
* `serving` `kernel` `hardware` [SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors](http://arxiv.org/abs/2612.11575v1)
  > **TL;DR**: Proposes SamePath, a system for achieving bit-identical deterministic LLM inference across GPU generations and vendors by enforcing invariant arithmetic operation order. Retains 60-81% of non-deterministic throughput within a GPU family and up to 55% across vendors.
* `serving` `training` `kernel` [Armil: Verifiable Recursive Self-Improvement of AI Infrastructure](http://arxiv.org/abs/2612.11567v1)
  > **TL;DR**: Presents Armil, a system for verifiable recursive self-improvement where an LLM optimizes its own execution kernels and runtimes. The key is independent operator verification before promoting changes. Achieved a 10.17x throughput increase in serving and a 1.61x speedup in training workloads while preserving correctness.
* `training` `kernel` [MGraph: A Multi-Level Graph-Based System for Observing, Diagnosing, and Simulating Large-Scale LLM Training](http://arxiv.org/abs/2612.11421v1)
  > **TL;DR**: Addresses the difficulty in observing and diagnosing performance bottlenecks in large-scale distributed LLM training. Proposes MGraph, a system that unifies lightweight runtime observability with multi-level dependency-graph modeling for bottleneck analysis and simulation. Deployment raised per-GPU effective TFLOPs by over 15%.
* `agent` `serving` [A Sovereign LLM Agent for Natural-Language Queries over a Wearable Analytics Platform](http://arxiv.org/abs/2612.11377v1)
  > **TL;DR**: Presents a sovereign LLM agent system for querying clinical wearable data via natural language. The architecture uses a tool-calling LLM orchestrated by an agent platform to securely access on-premises analytics, with inference run on institutional infrastructure. The system was validated in a functional end-to-end test.
* `serving` `hardware` [Estimating the Energy of LLM Inference Services on Unmeasured GPUs](http://arxiv.org/abs/2612.11374v1)
  > **TL;DR**: Presents WattGPU+, a model to predict power, latency, and serving capacity for LLM inference on unmeasured GPUs from public specs. Enables energy and emission estimates for services. Achieves 11.0% median error in estimating weekly service energy, 3x lower than baselines.
* `training` `RL` `agent` [SandWeaver: A Workload-aware Sandbox Service for Post-training Coding Agents](http://arxiv.org/abs/2612.11230v1)
  > **TL;DR**: Addresses inefficiency in provisioning CPU sandboxes for RL-based post-training of coding agents. Proposes SandWeaver, a workload-aware service that decouples interactive and verification tasks for dynamic resource allocation. Achieves 34-78% higher end-to-end throughput per dollar compared to baseline systems.
* `serving` `offloading` [SALT: Fail-Fast Session Admission for Prefix-Cached LLM Serving under Overload](http://arxiv.org/abs/2612.11196v1)
  > **TL;DR**: Proposes SALT, a fail-fast session admission controller for vLLM to prevent service collapse under overload by budgeting KV-cache usage per session with online learning. In overloads, SALT improves goodput by 6.7x over vLLM and admits 2.5-3.4x more sessions within latency objectives compared to parking schedulers.
* `scheduling` [The Dynamic DRF Family: Rollback, Catch-up, and Precomputed Allocation](http://arxiv.org/abs/2612.10904v1)
  > **TL;DR**: Proposes new dynamic scheduling algorithms (RDDRF, CDDRF, PDDRF) to achieve Dominant Resource Fairness for users with dynamic arrivals/departures. Key method involves heap-based or precomputed allocation to minimize task preemption. PDDRF with a 2% reserve reduced scheduler time and incurred fewer task stops than heap-based variants.
* `training` `kernel` `multi-modal` [PD-Flow: Turning Parallel Dataflows into Kernel Holobionts for Unified Multimodal Model Training](http://arxiv.org/abs/2612.10676v1)
  > **TL;DR**: Addresses underutilized concurrency in dual-stream unified multimodal model training. Proposes PD-Flow, a compiler/runtime that creates symbiotic kernel pairs (holobionts) for co-execution across intra-SM, inter-SM, and cross-device levels. Achieves average 1.26x end-to-end speedup over sequential execution.
* `serving` `kernel` `MoE` [Sillage: Fast Serving of Block-Diffusion Mixture-of-Experts Language Models](http://arxiv.org/abs/2612.10463v1)
  > **TL;DR**: Presents Sillage, a serving framework for block-diffusion MoE LLMs, addressing repeated costs in denoising steps. It uses a freeze-aware CUDA-graph engine and an expert-parallel megakernel to eliminate host-device sync and MoE all-reduce. Achieves 2.8-4.2× speedup over SGLang for 16B models in offline inference.
* `edge` `networking` `multi-modal` [End-Edge-Cloud Split Computing for LLMs, VLMs, VLAs, and Agentic AI: Systems, Orchestration, Challenges, and Emerging Directions](http://arxiv.org/abs/2612.10434v1)
  > **TL;DR**: Surveys systems for splitting LLM, VLM, VLA, and agentic AI workloads across the end-edge-cloud continuum. Examines architectural and runtime mechanisms for joint decisions on model partitioning, functional decomposition, and orchestration. Analyzes trade-offs across computational placement, communication, and execution coordination.
* `MoE` `networking` `training` [How Mixture-of-Experts (MoE) Workloads Shape Reconfiguration Timing in Optical Interconnects](http://arxiv.org/abs/2612.10301v1)
  > **TL;DR**: Investigates how optical interconnect reconfiguration timing impacts Mixture-of-Experts model performance. Analyzes payload interruption budgets and proposes strategies to overlap receiver preparation with expert computation. Reports median interruption budgets ranging from 38 ns in decode to 221 μs in prefill at 400 Gb/s.
* `MoE` `offloading` `kernel` [GPU-Initiated CPU Expert Offload on Intel GPUs: Device-Side Hand-off Pitfalls and the Exposed CPU Step](http://arxiv.org/abs/2612.10247v1)
  > **TL;DR**: Presents a GPU-initiated CPU offload mechanism for MoE inference on Intel GPUs, analyzing performance pitfalls and optimizations. Key design uses device-side memory mapping and kernel-level task scheduling. Achieves 1.42-1.58x speedup over host-orchestrated baseline, reducing token latency from ~25ms to ~17ms.
* `serving` `kernel` [SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors](http://arxiv.org/abs/2612.11575v1)
  > **TL;DR**: Presents SamePath, a system for bit-identical deterministic LLM inference across GPU generations and vendors. The design enforces invariance so arithmetic operations are computed in the same order, independent of batching or scheduling. Retains 60-81% of non-deterministic throughput within a GPU family.

### 2026-12-06
* `serving` `agent` [FACT: High-throughput Constrained Decoding for Agent Function Call Serving via GPU Acceleration](http://arxiv.org/abs/2612.09790v1)
  > **TL;DR**: Addresses low throughput in LLM serving for agent function calls using constrained decoding. Proposes FACT, a system that precompiles schemas into GPU-resident DFA tables for parallel constraint execution. Achieves a 2.02x average increase in tokens per second while maintaining 100% schema validity.
* `kernel` `agentic` [OAK-Forge: Measuring and Mitigating Verdict Errors in AI-Infrastructure Agents](http://arxiv.org/abs/2612.09760v1)
  > **TL;DR**: Presents OAK-Forge, a system to measure and mitigate errors in automated verdicts for AI-infrastructure agents tuning GPU kernels or models. It uses techniques like same-job interleaved pairing and hardened timing to reduce false kernel promotions from 11-14% to 2.1% and eliminate invalid quantization submissions.
* `serving` `offloading` `sparse` [MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving](http://arxiv.org/abs/2612.09588v1)
  > **TL;DR**: Investigates how to serve sparse attention LLMs by reducing KV cache pressure from long contexts. Proposes MFlashKV, a model-storage co-design with lookahead selection, compressed indexing, and GPU-driven SSD offloading. Achieves 1.5-1.8x higher throughput and 48-52% lower latency than Janus while maintaining accuracy.
* `training` `kernel` `storage` [Preserving Attention Normalization and Atomic Forces in Graph-Parallel Equiformer](http://arxiv.org/abs/2612.09504v1)
  > **TL;DR**: Proposes a graph-parallel training method for the Equiformer model that partitions graphs by destination atom to preserve normalization and force calculation. Achieves 4.06x higher multi-GPU training throughput and reduces peak GPU memory by 65.1% compared to baseline methods.
* `kernel` `hardware` `serving` [BitAcc: An End-to-End High-Performance Processing-Near-Memory BitNet Decoding Accelerator](http://arxiv.org/abs/2612.09494v1)
  > **TL;DR**: Proposes BitAcc, a processing-near-memory architecture for efficient inference of ternary LLMs by minimizing data movement. It uses hierarchical PEs executed near DRAM banks to compute weight-dependent projections. Improves decoding throughput by 3.14-10.87x over baselines and reduces time spent on off-chip data movement by 103x.

### 2026-12-05
* `offline` `agent` [SLIM: Synthesizing Bespoke Streaming Jobs under Guarded Invariants](http://arxiv.org/abs/2612.09179v1)
  > **TL;DR**: Presents SLIM, a system that uses an LLM agent to synthesize specialized, lower-state streaming query jobs. The agent is grounded by state lower bounds and a multi-stage orchestrated pipeline that checks invariants. Synthesized jobs use 25x less CPU than stock Apache Flink for stateful queries.
* `serving` `video` `diffusion` [TeleServe: Serving Interactive Action-Conditioned World Models for Fast Visual Responses](http://arxiv.org/abs/2612.08979v1)
  > **TL;DR**: Proposes TeleServe, a streaming serving system for interactive, action-conditioned world models based on autoregressive diffusion transformers. Introduces techniques like slack-budgeting and decoupled denoising to optimize throughput and action-response latency. Achieves 1.07-1.57x higher throughput and 1.20-1.40x lower p95 latency compared to baselines.
* `kernel` `edge` `quantization` [RegLUT: Register-Blocked Lookup for Batched Ternary LLM Inference on Edge CPUs](http://arxiv.org/abs/2612.08817v1)
  > **TL;DR**: Proposes RegLUT, a register-blocked lookup kernel for batched ternary LLM inference on CPUs. It optimizes partial sum accumulation in vector registers to avoid L1 cache spilling. Achieves up to 2.97x speedup over llama.cpp's ternary kernel on mobile CPUs.
* `agentic` `serving` `RL` [An AI-Native Multi-Agent Resource Provisioning Framework for Right-Sizing Agentic AI Workloads on Kubernetes](http://arxiv.org/abs/2612.08643v1)
  > **TL;DR**: Addresses resource over-provisioning for agentic AI workloads on Kubernetes. Proposes KAIROS, a multi-agent plugin that right-sizes pods using source-code-based prediction and live monitoring with LLM-driven search. Saves 24.3% cluster energy and improves job throughput by 2.19x.
* `edge` `serving` `offloading` [EdgeVisor: Breaking the Optimization Deadlock in Collaborative LLM Inference across Mobile Devices](http://arxiv.org/abs/2612.08632v1)
  > **TL;DR**: Addresses the challenge of dynamic resource allocation for LLM inference on heterogeneous, volatile edge devices. Proposes EdgeVisor, a runtime with a Virtual Group abstraction and JIT orchestrator for dynamic plan recompilation. Achieves 1.65x higher throughput and reduces tail latency by 46-60%.

### 2026-12-04
* `serving` `offloading` `agentic` [CENT$: Cost-Efficient Token Serving at Scale](http://arxiv.org/abs/2612.07902v1)
  > **TL;DR**: Addresses the high cost of KV caching for agentic LLM inference. Introduces CENTS, a system that co-designs CXL-hybrid memory hardware and software to manage a terabyte-scale shared KV pool with efficient GPU transfers. Achieves 75.5-95.2% of DRAM-only throughput and up to 2.04× higher throughput than SSD-backed caching.
* `serving` `offloading` [What a KV-Cache Trace Must Preserve for Replay](http://arxiv.org/abs/2612.07778v1)
  > **TL;DR**: Investigates what minimal KV-cache trace information is needed for exact replay. Proposes encoding only parent reference and fresh-block count per request to reconstruct KV-cache identity states. Achieves 10-26% fewer compressed identity bytes compared to an exact sorted trie representation.
* `serving` `offloading` `quantization` [Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving](http://arxiv.org/abs/2612.07603v1)
  > **TL;DR**: Addresses the memory inefficiency of serving hybrid language models with recurrent state. Proposes StateTier, which maintains a single full-precision running state per request and compresses resting/cached states to int8. Achieves up to 2.2x higher throughput compared to exact state caching without accuracy loss.
* `serving` `offloading` [DepthPivot: Moving the Prefill-Decode Boundary in LLM Serving](http://arxiv.org/abs/2612.07221v1)
  > **TL;DR**: Proposes DepthPivot, a system that moves the prefill-decode handoff boundary to an intermediate layer to dynamically balance load between GPU pools. It uses an online controller and decode-side scheduler to split requests. Improves SLO attainment by up to 44 percentage points over baselines.
* `kernel` `training` `MoE` [WeaveProfiler: Automated Intra-Kernel GPU Profiling for Modern AI Workloads](http://arxiv.org/abs/2612.06990v1)
  > **TL;DR**: Presents WeaveProfiler, an automated, low-overhead intra-kernel GPU profiler for complex AI kernels. Uses deterministic probe injection and validation to generate per-warp timelines, pairing async operations with their waits. Achieves 2.9% median overhead and guided a 1.47x speedup on an 8xH100 MoE kernel.
* `training` `networking` `kernel` [The Rank-Provenance Gap: Silent Remapping and Its Cost in Distributed LLM Training](http://arxiv.org/abs/2612.06664v1)
  > **TL;DR**: Investigates rank assignment mismatches in distributed LLM training which silently degrade performance. Measures the performance impact of different rank-to-host mappings on AllGather bandwidth and step time. A chassis-contiguous rank order reduced step time by 12.3% compared to a suboptimal historical default.

### 2026-12-03
* `serving` `agentic` [Pegasus: Probabilistic Performance Guarantees for On-Demand Provisioning of Service Compositions](http://arxiv.org/abs/2612.06197v1)
  > **TL;DR**: Presents Pegasus, a framework for providing probabilistic performance guarantees for on-demand service compositions without full deployment. Uses Gaussian Processes for per-service execution time and queuing theory for end-to-end composition. Achieves P95 latency bounds at a median of 1.97x the measured value.
* `serving` `offloading` `sparse` [XPool: A Zero-Redundancy, Near-Zero-Overhead Multi-Tier KV Pool for Sparse-Attention LLM Serving](http://arxiv.org/abs/2612.05921v1)
  > **TL;DR**: Addresses the inefficiency of GPU-as-Cache KV offloading by proposing XPool, a zero-redundancy multi-tier KV pool that eliminates duplicate storage and uses a token-level manager with pause-gated PCIe transfers. Increases throughput by up to 62.6% and active batch size by 3.44x over GPU-only serving.
* `training` `agent` [HyperInfraRSI: Evidence-Guided Optimization of Distributed Model Training](http://arxiv.org/abs/2612.05885v1)
  > **TL;DR**: Presents HyperInfraRSI, an agent-driven system that recursively optimizes distributed training configurations using performance traces. The planning agent proposes changes, while a controller verifies gains without profiling. Achieved a 5.69x increase in MFU (from 6.41% to 36.44%) for Qwen3.5-9B training on eight dies.
* `serving` `kernel` `agentic` [RSInfer: Re-architecting LLM Serving Engines for Fast, Safe, and Accountable Self-Improvement](http://arxiv.org/abs/2612.05815v1)
  > **TL;DR**: Addresses the problem of fast, safe code updates in LLM serving engines during recursive self-improvement by autonomous agents. Proposes RSInfer, which decouples stateless logic from state via a microkernel and uses typed GPU bindings with transaction protocols. Achieves code edits in 1.00-2.22 s, 32x-99x faster than vLLM/SGLang restarts.
* `kernel` `training` [TensorLean: Formal Verification of Production GPU Kernels](http://arxiv.org/abs/2612.05654v1)
  > **TL;DR**: Presents TensorLean, a framework for formal verification of production GPU kernels against tensor-level specifications. Uses symbolic happens-before graphs and SMT solvers to prove data-race freedom and functional correctness. Verified 1,178 out of 2,078 kernel instances, uncovering 66 unique bugs.
* `serving` `kernel` [Toward an Adaptive Optimizer for Generative Inference with Large Language Models](http://arxiv.org/abs/2612.05420v1)
  > **TL;DR**: Proposes an adaptive, state-dependent optimizer for generative LLM inference to automate system tuning. Introduces a logical-physical abstraction to map logical execution plans to cost-optimized physical realizations. Aims to automate composition of optimizations like memory, compute, and scheduling that are currently hand-tuned.
* `serving` `kernel` [Layer-first Prefix KV Cache Loading for Low-latency Inference on Huawei CloudMatrix](http://arxiv.org/abs/2612.05370v1)
  > **TL;DR**: Addresses the bottleneck of host-to-device KV cache transfer in LLM serving. Proposes a layer-first cache layout and fine-grained AIV operations on Huawei CloudMatrix to overlap transfer and compute. Reduces P50 warm-start TTFT by 11.4% for a 32B model.
* `serving` `video` `kernel` [Reflex: Serving Interactive World Models in Real Time](http://arxiv.org/abs/2612.05223v1)
  > **TL;DR**: Investigates how to serve interactive video generation models with low latency and continuous playback. Proposes Reflex, a system combining elastic runtime execution with real-time scheduling, featuring GPU borrowing and in-place KV cache rollback. Achieves up to 65.3% reduction in time to action.
* `offline` `serving` `networking` [xInfer: Elastic Parallelism and Load Balancing for Long-Tail Offline LLM Inference](http://arxiv.org/abs/2612.05145v1)
  > **TL;DR**: Proposes xInfer, a system for long-tail offline LLM inference that addresses load imbalance and low arithmetic intensity. It features runtime parallelism switching based on a performance model and a distributed overflow queue for load balancing. Achieves up to 1.49x speedup over vLLM.
* `agent` `serving` `edge` [System-Level Pipeline Architectures for Eliminating Inference and Data Redundancy in Autonomous Robots](http://arxiv.org/abs/2612.04953v1)
  > **TL;DR**: Surveys system-level pipeline architectures to reduce inference and data redundancy in autonomous robots. Classifies methods for scheduling, reuse, and execution to avoid redundant VL/ VLA model computations. Highlights efficiency gains dependent on latency, task performance, and hardware.
* `agent` `serving` `offline` [ShadowTool: Advancing Serverless Workflows Ahead of Agent Decisions](http://arxiv.org/abs/2612.04925v1)
  > **TL;DR**: Presents ShadowTool, a runtime that reduces LLM agent interaction latency and cost by predicting and executing tool dependencies ahead of agent requests. It speculatively advances computation steps to pre-compute results, reducing mean task time by 47.1% and token consumption by 72.9% over serial ReAct.
* `training` `MoE` `sparse` [ScaleWeave: Unified 2D Scaling for Large Model Training in Scale-up Domains](http://arxiv.org/abs/2612.04762v1)
  > **TL;DR**: Presents ScaleWeave, a unified 2D scaling framework to improve training efficiency in large, high-bandwidth GPU clusters. It introduces novel 2D parallelism (including 2D ETP for MoE models) and runtime optimizations. Achieves up to 1.53x higher throughput and 40.6% lower iteration time on a 64-GPU system.

### 2026-12-02
* `kernel` `serving` `quantization` [Lightning Context Parallel](http://arxiv.org/abs/2612.04363v1)
  > **TL;DR**: Proposes Lightning Context Parallel (LCP), a kernel-level optimization that fuses communication into FlashAttention-4 for efficient long-sequence attention. It eliminates separate collectives and layout copies by using spare warps for data transfer. Achieves up to 1.39x kernel speedup and up to 35% latency reduction in transformer forward passes.
* `serving` [Cadence: Regulating the Speculation Externality in LLM Serving](http://arxiv.org/abs/2612.04294v1)
  > **TL;DR**: Addresses the performance variability problem in speculative decoding where slow requests regress. Proposes Cadence, a per-step controller that caps delay per request and uses a utility function to select draft tokens. Cuts regression rate from 31.4% to 0.53% while increasing throughput 1.26x over baseline SD.
* `edge` `networking` `serving` [Feed the Hungriest Robot First, but Not All at Once: De-synchronising Uploads for Robot Fleets Sharing Wi-Fi and an Edge GPU](http://arxiv.org/abs/2612.03963v1)
  > **TL;DR**: Examines how to coordinate observation uploads for robot fleets sharing Wi-Fi and an edge GPU without causing network congestion. Proposes a channel-aware scheduler that staggers uploads and uses slack-based selection. Reduces upload overlap to 0-13% and achieves zero starvation for 8 robots, delivering control chunks within 133ms for 90% of steps.
* `MoE` `networking` `serving` [MiniMesh: Breaking Interconnect, DVFS, and Routing Walls for Distributed LLM Inference on Commodity Apple Silicon Clusters](http://arxiv.org/abs/2612.03838v1)
  > **TL;DR**: Addresses performance collapse in distributed LLM inference on commodity Apple clusters. Presents MiniMesh, a runtime with a dual-fabric ring topology, speculative verification, and GPU DVFS management. Achieves 2.64x higher throughput (9.35 tok/s vs. baseline) for a 27B model while reducing GPU energy per token by 41.6%.
* `serving` `multi-modal` `kernel` [WeaveLayer: A General-Purpose Inference Framework Designed to Be Built by Coding Agents](http://arxiv.org/abs/2612.03253v1)
  > **TL;DR**: Presents a general-purpose inference framework, WeaveLayer, designed to be built and maintained by coding agents. It features a model-agnostic runtime where models are composed of self-contained Ops, treating AI as a compiler. Achieves up to 144% higher median throughput per GPU than vLLM in aggregated serving.
* `serving` `kernel` `quantization` [Strassen-Winograd Matrix Multiplies and Apple Silicon: Two Fast Things That Go Fast Together](http://arxiv.org/abs/2612.03052v1)
  > **TL;DR**: Investigates how to accelerate the prefill phase in LLM serving on Apple Silicon. Proposes DropKS, a wrapper that uses a Strassen-Winograd algorithm and operator fusion to optimize matrix multiplication kernels for quantized LLMs. Reduces time-to-first-token by 8.5-20% on 4-bit and 8-bit models.
* `serving` `kernel` [Multi-Signal Internal-State Online Quality Monitoring for LLM Serving](http://arxiv.org/abs/2612.03021v1)
  > **TL;DR**: Proposes MISO, a system for efficient multi-signal internal-state monitoring during LLM serving. Compiles and executes monitor CUDA kernels per observation instead of per probe to share activations. Adds only 0.4% median TPOT overhead vs. 8.6-13.4% for in-graph kernels.

### 2026-12-01
* `training` `networking` `quantization` [Robust Binary-Compressed Communication in Distributed Learning and the Optimality of SignSGD](http://arxiv.org/abs/2612.02170v1)
  > **TL;DR**: Analyzes the robustness and optimality of SignSGD's 1-bit gradient compression for distributed ML training. Proves majority vote aggregation is optimally Byzantine fault tolerant for f < n/2 adversaries. Establishes robustness coefficient κ* and convergence guarantees under standard assumptions.
* `training` `MoE` `networking` [Distributed MoE Pretraining with DiLoCo: Routing Stability Under Infrequent Synchronization](http://arxiv.org/abs/2612.01273v1)
  > **TL;DR**: This paper investigates the stability of Mixture-of-Experts (MoE) models trained with the low-communication DiLoCo method. It evaluates the impact of different synchronization intervals and strategies across model components. The key finding is that syncing MoE layers less often than shared layers increases validation loss by up to 0.95.
* `serving` `sparse` `kernel` [AttnEx: Sparse-Attention Indexing with Per-Layer Head Allocation and Streaming Top-k](http://arxiv.org/abs/2612.01233v1)
  > **TL;DR**: Reduces prefill latency and memory usage in long-context LLM inference by proposing AttnEx, a system that allocates sparse attention heads per-layer and fuses scoring with exact top-k selection. Achieves up to 1.76x speedup in time to first token at 1M tokens.
* `training` `MoE` `offloading` [Preserving Optimizer Updates When Experts Move in MoE Training](http://arxiv.org/abs/2612.01222v1)
  > **TL;DR**: Addresses optimizer state inconsistencies when experts are migrated in MoE training. Proposes a method to preserve token order and gradient write timing, computing FP32 partial sums on new expert owners. Reduces complete-update time by 3.84% compared to native NCCL.
* `serving` `agent` `storage` [ForkTide: Lineage-Aware Placement for Branching Code-Agent Sandboxes](http://arxiv.org/abs/2612.01191v1)
  > **TL;DR**: Addresses resource contention for parallel code-agent sandboxes by proposing ForkTide, a lineage-aware placement system with an incremental restore runtime and multi-stage planner. Achieves 36.5-45.5% lower P95 latency than baseline placements with only 7.6-9.5% additional bytes transferred.
* `agentic` `GUI` `multi-modal` [HPC Navigator: A Researcher's App for Using Shared GPU Clusters with AI Agents](http://arxiv.org/abs/2612.00960v1)
  > **TL;DR**: Develops a GUI application to help researchers use AI agents on shared GPU clusters safely. HPC Navigator provides verified commands, enforces rules, and logs all actions, requiring human approval for large jobs. A case study on a production cluster estimates the GPU-hours protected from common job failures.
* `training` `networking` [ASHE: Asynchronous Stage-owned Heterogeneous Elastic-averaging for Pipeline-Parallel Training](http://arxiv.org/abs/2612.00764v1)
  > **TL;DR**: Addresses pipeline-parallel training on structurally heterogeneous clusters. Proposes ASHE, an asynchronous elastic-averaging system that operates on pipeline-stage components via a shared RDMA parameter store. Trains on a full 32-GPU heterogeneous cluster where a baseline uses only 24, and sustains 1.5-1.9x higher throughput.
* `serving` `video` [RONDO: Segment-Level Continuous Batching for Multi-Tenant Flow-VLA Serving](http://arxiv.org/abs/2612.00673v1)
  > **TL;DR**: Investigates efficient multi-tenant serving for Flow-VLA models with variable-length denoising trajectories. Proposes RONDO, a segment-level continuous batching framework with resumable execution and dynamic bucketing to reduce scheduling overhead. Reduces serving latency by up to 73.5% and achieves 9.4x higher task completion over baselines.
* `agent` `serving` `training` [Copula: Sound Sharing of Stochastic Nodes Across Runs of Agentic Systems](http://arxiv.org/abs/2612.00629v1)
  > **TL;DR**: Addresses computational cost when rerunning stochastic agentic systems. Proposes Copula, a cache that intelligently shares random node outputs between runs based on experimental design to control variance. Reduces tokens and CPU costs by 34-69% in A/B tests and code repair while maintaining result quality.

### 2026-11-29
* `serving` `networking` `offloading` [AstraLLM: Serving Multi-Turn LLM Sessions Across Orbital Data-Center Satellites](http://arxiv.org/abs/2611.40049v1)
  > **TL;DR**: Addresses the challenge of serving multi-turn LLM conversations across drifting orbital data-center satellites. Proposes AstraLLM, a scheduler that jointly selects serving satellites and KV-cache actions by pricing GPU and network congestion. Reduces mean TTFT by 2.5x compared to the strongest baseline.
* `serving` `offloading` `kernel` [SplitVerify: CPU-GPU Speculative Verification for Exact Long-Context Decoding](http://arxiv.org/abs/2611.39543v1)
  > **TL;DR**: Presents SplitVerify, a CPU-GPU speculative verification method to reduce PCIe transfer bottlenecks for long-context LLM inference. Partitions attention computation between CPU and GPU for offloaded KV cache using a cost model. Achieves up to 4.3x higher throughput versus baselines.
* `serving` `offloading` `kernel` [FastDC: Efficient Execution of Hallucination Detection and Correction for Large Language Models](http://arxiv.org/abs/2611.39311v1)
  > **TL;DR**: Addresses the high cost and latency of sampling-based hallucination detection and correction pipelines. Proposes FastDC, a system sharing computation across identical prefixes and using speculative candidates for verification. Achieves 1.55x throughput speedup for short answers and reduces mean job completion time by 34.4%.
* `training` `networking` [Performance Analysis of Distributed Training with Ring AllReduce](http://arxiv.org/abs/2611.39177v1)
  > **TL;DR**: Analyzes the root cause of GPU underutilization in distributed training, focusing on synchronization randomness in Ring AllReduce. Models the system as a Stochastic Petri Net and a TASEP to derive idle probability and completion time distributions. Shows that the long-run idle probability for homogeneous workers converges to 50%.

### 2026-11-28
* `training` `networking` `quantization` [A Link Budget for Learning: What Multi Datacenter Training Needs from Long Haul Fiber](http://arxiv.org/abs/2611.39038v1)
  > **TL;DR**: Investigates the network requirements for multi-datacenter LLM training over long-haul fiber. Proposes a link budget analysis by training models through a simulated coherent link with quantization. Achieves a 3.0x higher update rate per wavelength by using 5-bit instead of 16-bit values.
* `edge` `agent` `serving` [SmartIntent: A Serverless Edge Intelligence Architecture with Local LLMs for Building Automation](http://arxiv.org/abs/2611.38743v1)
  > **TL;DR**: Presents SmartIntent, a serverless edge architecture using fine-tuned local LLMs for structured intent generation in building automation. System includes deterministic checks and orchestration. Qwen3.5-4B+LoRA improves valid-output rate by 10.0--14.9 percentage points while reducing energy by 5.2--18.4%.
* `serving` `kernel` [AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding](http://arxiv.org/abs/2611.38572v1)
  > **TL;DR**: Seeks to adapt speculative decoding tree configurations for LLMs to varying serving conditions like request rate. Proposes AdaTree, which predicts model execution times using decision trees to select optimal configurations. Achieves higher throughput than static tree-based decoding across diverse workloads.

### 2026-11-27
* `training` `RL` `kernel` [Different Parallelism, Same Bits: Bitwise-Consistent LLM Reinforcement Learning with Unimatch](http://arxiv.org/abs/2611.37869v1)
  > **TL;DR**: Addresses training collapse in LLM reinforcement learning due to floating-point non-associativity in parallel reductions. Proposes Unimatch, which uses structural and arithmetic elimination to ensure bitwise-consistent token probabilities. Achieves stable training with 0.98-1.04x step time overhead, preventing collapse.
* `serving` [ServeCast: Predicting LLM Serving Throughput and Latency Across Models from Microbenchmarks](http://arxiv.org/abs/2611.37708v1)
  > **TL;DR**: Presents ServeCast, a performance model to predict LLM serving throughput and latency under load. It uses microbenchmarks to calibrate timing coefficients and enables cross-model performance prediction without re-profiling. Reduces mean absolute percentage error for TTFT prediction to 11.9%, outperforming the Vidur simulator.
* `training` `storage` `kernel` [Anatomy of a Data Pipeline in Deep Learning Training](http://arxiv.org/abs/2611.37532v1)
  > **TL;DR**: Analyzes the performance and bottlenecks of deep learning training data pipelines across different domains. Uses empirical evaluation of PyTorch pipelines on H100 GPUs to quantify latency contributions. Finds storage accounts for ≤7% of batch latency, while decoding can be up to 83% of latency in medical imaging.
* `kernel` `serving` `hardware` [GPUFREELINSCALELLM: Architecting Memory Hierarchy for Scalable LLM Inference on SIMD Multicores](http://arxiv.org/abs/2611.37426v1)
  > **TL;DR**: Proposes LinScaleLLM, a memory hierarchy and prefetching strategy for SIMD multicores to accelerate LLM inference kernels (MVM/MMM). It uses a latency-aware L2 prefetcher (D12/K1) to reduce miss rates to ~3.3% and achieves a 114x speedup for Llama3.21B decode on 64 cores compared to a single scalar baseline.
* `training` `RL` `MoE` [Pacemaker: Keeping Training Fed in Long-Horizon Agentic RL via Progress-Driven Training-Rollout Co-Orchestration](http://arxiv.org/abs/2611.37166v1)
  > **TL;DR**: Addresses the problem of stragglers and resource idleness in long-horizon agentic RL training. Proposes Pacemaker, a co-orchestration framework with dynamic admission, group-priority scheduling, and resource allocation. Achieves 1.30x-1.84x throughput speedup over baselines.
* `RL` `multi-modal` [FedRCA: Rank-Conjugate Adaptation for Heterogeneous-Rank Federated LoRA](http://arxiv.org/abs/2611.37101v1)
  > **TL;DR**: Investigates how to federate LoRA fine-tuning with clients using different ranks without breaking function-space alignment. Proposes FedRCA, which uses a spectral anchor to ensure a common origin for heterogeneous clients. Achieves higher accuracy (e.g., +0.3-3.3%) over baselines across models and datasets.
* `serving` `agent` `scheduling` [Presage: Server-Aware Configuration and Predictive Scheduling for LLM Agent Serving](http://arxiv.org/abs/2611.36851v1)
  > **TL;DR**: Proposes Presage, a system for serving LLM agent workflows. It features server-aware configuration selection and predictive scheduling that forecasts remaining service times and model demand. Achieves 10.4-97.1% lower latency and 3.1-80.3% higher quality over baselines.
* `serving` `kernel` `quantization` [Accelerating Token-and-Duration Transducer ASR Inference: A Production Case Study of Parakeet TDT 0.6B](http://arxiv.org/abs/2611.36848v1)
  > **TL;DR**: Optimizes inference for a 0.6B parameter speech recognition model. Proposes a stage-specific engine using FP8 encoding, persistent kernels, and overlapping computations to accelerate decoding. Achieves 14x higher throughput and 8.9x lower energy consumption vs. a TensorRT baseline.

### 2026-11-26
* `serving` `networking` [Mind the Gap: Minimizing Bubbles in Pipeline-Parallel LLM Serving](http://arxiv.org/abs/2611.36722v1)
  > **TL;DR**: Addresses pipeline bubbles degrading throughput in pipeline-parallel LLM serving. Proposes Headway, a co-optimization system that jointly schedules chunk sizes, draft lengths, and admission control under latency constraints. Achieves up to 32.6% higher token throughput compared to SOTA systems.
* `multi-modal` `offloading` `serving` [EviCastKV: Query-Conditioned Multimodal KV Cache Compression](http://arxiv.org/abs/2611.36649v1)
  > **TL;DR**: Proposes EviCastKV, a query-conditioned KV cache compression method for multimodal LLMs that uses exact-retention policies. It reduces storage and latency while preserving quality, achieving 19.65% lower mean request time and a CIDEr score improvement from 107.84 to 111.48.
* `training` `kernel` [Memory-Aware Scheduling of Large Task Graphs](http://arxiv.org/abs/2611.36304v1)
  > **TL;DR**: This paper addresses memory-efficient scheduling for large-scale task graphs, common in AI training. It proposes a polynomial-time algorithm that maintains memory consumption guarantees. For LLM training graphs with up to 115k tasks, it achieves 1.10x speedup over manual schedules while using only 3.62% more memory.
* `agent` `serving` `offloading` [Barter: Trading KV Retention for Workflow Progress in Tool-Interleaved LLM Serving](http://arxiv.org/abs/2611.36233v1)
  > **TL;DR**: Proposes Barter, a serving system for tool-using LLM agents that trades off KV cache retention against workflow progress. It makes joint decisions on request scheduling and state reclamation, reducing P90 job completion time by up to 19.5% compared to a baseline.
* `training` `scheduling` `networking` [Chase: Arbitrage-Aware Scheduling for Geo-Distributed AI Infrastructure](http://arxiv.org/abs/2611.36086v1)
  > **TL;DR**: Presents Chase, a geo-distributed scheduler that reduces AI workload energy costs by arbitraging electricity price variations across regions and time. It uses a two-stage planner with long-term and near-real-time horizons. Cuts energy costs by 27-35% on volatile markets.
* `serving` `agent` `storage` [TokenSimV3: Full-Stack Simulation for Agentic LLM Serving and Hardware-Software Co-Design](http://arxiv.org/abs/2611.35704v1)
  > **TL;DR**: Presents TokenSimV3, a full-stack simulator for multi-node agentic LLM serving, modeling distributed communication and a three-tier KV Cache hierarchy. It uses sparse measurements and scaling laws for extrapolation, achieving prediction errors of 7.1%-9.9% for throughput while running 57x faster than existing simulators.
* `serving` `edge` `networking` [AsterMind V1: Exploring Space Intelligence](http://arxiv.org/abs/2611.35599v1)
  > **TL;DR**: Addresses how to evaluate LLM inference deployment on low Earth orbit satellite constellations. Proposes AsterMind, a simulation framework that jointly models orbital dynamics, computation, and communication. Enables analysis of end-to-end request execution for ground users under real-world orbital constraints.
* `serving` `kernel` [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](http://arxiv.org/abs/2611.35587v1)
  > **TL;DR**: Presents a tree speculative decoding method for static-graph NPUs with fixed input shapes and pre-compiled KV cache. The system packs repair and tree rows into a single call using rotary tables and a watermark rule, achieving a 13.2% speedup over a linear baseline and reducing energy per token by 11.1%.
* `serving` `training` `quantization` [SpecZip: Efficient Speculative Drafter Training on Compressed Hidden-State Caches](http://arxiv.org/abs/2611.35534v1)
  > **TL;DR**: Addresses the memory bottleneck of caching hidden states for offline training of speculative decoding drafters. Proposes SpecZip, which compresses caches using PCA-based quantization with bit allocation by variance and architectural adjustments to maintain model performance. Achieves 16x compression (2.2-3.4TB vs. 34-55TB) while retaining 99-101% of original acceptance length.

### 2026-11-25
* `serving` `MoE` `quantization` [PipeAxes: Decoupling Compute and Communication Granularities for Pipeline-Parallel LLM Serving](http://arxiv.org/abs/2611.34615v1)
  > **TL;DR**: Proposes PipeAxes, a pipeline-parallel LLM serving system that decouples compute and communication granularities. It uses layer-wise prefill slicing, fused Hadamard-INT4 compression, and latency-aware scheduling. Achieves 512 ms p95 TTFT (vs. 129.8 s baseline) in a mixed 64K-context workload.
* `hardware` `kernel` `serving` [Libtt: A Compiler and Runtime for Tenstorrent Processors](http://arxiv.org/abs/2611.34273v1)
  > **TL;DR**: Introduces libtt, a compiler and runtime for Tenstorrent processors to run PyTorch, JAX, and XLA-based workloads. The system provides a PJRT-compatible interface and new optimizations for the hardware. It supports ML workloads including SGLang for serving, achieving functional parity with existing test suites.
* `serving` `quantization` [CoordRoute: Coordinated Multi-Model Routing for Maximum Compute-Budget Utility](http://arxiv.org/abs/2611.34161v1)
  > **TL;DR**: Investigates how to optimally route requests across LLMs under a shared compute budget. Proposes CoordRoute, a coordinated router with relative demand prediction, a lookahead solver, and budget-aware runtime correction. Achieves an 18.72% improvement in total satisfaction over existing routers.
* `serving` [Asymmetric Speculative Decoding: Unlocking In-Context Learning in Draft Models](http://arxiv.org/abs/2611.34010v1)
  > **TL;DR**: Proposes AsymSpec, a speculative decoding variant that increases acceptance rates by providing different prompts to draft and target models. The draft model's prompt includes example solutions to reformulate its task from reasoning to simulation. Achieves up to 4.95× speedup over autoregressive decoding.

### 2026-11-24
* `kernel` `hardware` [Estimating GPU Roofline Arithmetic Intensity with Off-the-Shelf LLMs and Compiler Artifacts](http://arxiv.org/abs/2611.32975v1)
  > **TL;DR**: Investigates if LLMs can estimate GPU Roofline arithmetic intensity without hardware access. Uses off-the-shelf LLMs with compiler artifacts to analyze kernels, improving the share of estimates within 1.20x of profiled values from 8-14% to 26-32%.
* `serving` `edge` `offloading` [Scalable Placement for Disaggregated LLM Serving on Heterogeneous Edge Fleets](http://arxiv.org/abs/2611.32881v1)
  > **TL;DR**: Addresses efficient model placement for disaggregated LLM serving pipelines on heterogeneous edge devices. Proposes Spade, a placement planner using dominance-based pruning and water-filling to optimize replica grouping and layer partitioning. Reduces search time from 2 hours to 441ms while matching enumeration's solution quality.
* `serving` `offloading` [ModelLess: A Serverless System for Multi-Tier LLM Inference on Shared GPUs](http://arxiv.org/abs/2611.32634v1)
  > **TL;DR**: Presents ModelLess, a serverless system for multi-tier LLM inference on shared GPUs. It enables idle services to scale to zero by offloading model weights to host memory and implements tier-specific preemption semantics. The system can lend 38% of GPU-time and reduces recovery time from >4 minutes to ~4 seconds.
* `MoE` `serving` `networking` [Breaking Routing And Inter-device Dependencies in Mixture-of-Experts](http://arxiv.org/abs/2611.32572v1)
  > **TL;DR**: Addresses the token dispatch/combine bottleneck in MoE inference by proposing BRAID-MoE, which uses laddered residuals and early routing to relax sequential dependencies and overlap communication with computation. Achieves speedups up to 1.37x in decode latency.
* `serving` `agent` `RL` [RePrism: Joint Request and Representation Scheduling for LLM Agent Serving](http://arxiv.org/abs/2611.32545v1)
  > **TL;DR**: Presents RePrism, a system for LLM agent serving that jointly schedules requests and reusable prompt representations using a value-based scheduler. It manages GPU memory for LoRA adapters and KV caches. Achieves 1.37x higher request throughput and reduces P95 session completion time by 4.10x vs S-LoRA.
* `agent` `edge` `RL` [Reliability-aware AI Agent Execution in Collaborative Edge Computing: A World Model Approach](http://arxiv.org/abs/2611.32520v1)
  > **TL;DR**: Exposes how to ensure reliable AI agent execution on unreliable edge devices. Develops a world model to simulate execution/recovery under failures and a model predictive controller for joint resource allocation and state protection. Achieves higher task success rates than baselines.
* `kernel` `MoE` `training` [Joule is FLOP: Optimizing Tensor-Core Kernels Beyond Latency Hiding at the GPU Power Wall](http://arxiv.org/abs/2611.32440v1)
  > **TL;DR**: Presents Joule, a framework for optimizing GPU tensor-core kernels by modeling energy-frequency coupling under a power cap. It combines hardware event counts and a power-aware cost model to guide kernel design and tile scheduling. Achieves up to 6.64% speedup over cuBLAS on H100 and 5.17% on a Mega-MoE workload.
* `serving` `offloading` [Norn: Context-Length-Aware Optimization of Weight and KV Cache Placement for Offloaded LLM Inference](http://arxiv.org/abs/2611.32295v1)
  > **TL;DR**: Presents Norn, a system for offloaded LLM inference that dynamically adapts weight and KV cache placement based on context length. It precomputes and switches execution plans during decoding and uses operator-major chunked prefill. Achieves up to 16.8x lower end-to-end latency than baselines.
* `training` `MoE` `kernel` [Generalized Tensor Parallelism: Powering Trillion-Parameter LLM Training at 10+ EFLOP/s](http://arxiv.org/abs/2611.32057v1)
  > **TL;DR**: Presents Generalized Tensor Parallelism (GTP), a framework unifying five parallelisms to optimize LLM training. It schedules all-gathers per GEMM operation to hide communication and reduce memory. Achieves 13.0 EFLOP/s on 12,288 GPUs and up to 1.55x throughput over Megatron-FSDP.
* `training` `kernel` [FlashQLA: Efficient Context Parallelism for Gated DeltaNet](http://arxiv.org/abs/2611.32039v1)
  > **TL;DR**: Presents FlashQLA, a context-parallel execution framework for Gated DeltaNet to overcome sequential dependencies in long-context training. It uses decay-aware preparation and Dual CP for cross-GPU sequence parallelism. Achieves up to 4.8x forward speedup over Flash Linear Attention on 8 GPUs.
* `training` [LIBRA: Runtime Co-Tuning of Batch Size and Parallelism for Time-Efficient LLM Training](http://arxiv.org/abs/2611.32008v1)
  > **TL;DR**: Proposes LIBRA, a runtime framework that co-tunes batch size and parallel configuration for LLM training. It uses a multi-objective Bayesian search (qNEHVI) with hierarchical pruning to minimize time-to-convergence. Achieves 31.1% faster convergence than SOTA methods with a tuning overhead of only 0.3-3.5%.
* `serving` `MoE` `offloading` [RankServe: Rank-Aware CPU-GPU Scheduling for Memory-Constrained MoE Serving](http://arxiv.org/abs/2611.31869v1)
  > **TL;DR**: Investigates how to efficiently serve memory-constrained Mixture-of-Experts (MoE) models with heterogeneous, rank-compressed experts. Proposes RankServe, a CPU-GPU scheduler that prioritizes experts for GPU residency based on rank-adjusted savings from avoiding transfers. Achieves 1.69-2.48x speedup in TTFT and TPOT over baselines.
* `agent` `serving` [fork() for Agents: Agent Kernel for Non-blocking LLM Orchestration](http://arxiv.org/abs/2611.31727v1)
  > **TL;DR**: Presents Agent-Kernel, a non-blocking runtime enabling sub-graph recovery for LLM-based agents. System preserves completed work and context inheritance during failures, offering fault tolerance. Achieves 10x faster recovery than rollback and up to 12.7x speedup via parallelism.
* `agent` `serving` [TimeTravelContainer: A Live Forking Sandbox for Stateful Agent Exploration](http://arxiv.org/abs/2611.32255v1)
  > **TL;DR**: Addresses the slow cloning of live stateful sessions for LLM agents. Proposes TimeTravelContainer, a rootless runtime that live-forks container state with copy-on-write semantics. Achieves 84.1x faster environment cloning and up to 9.4x end-to-end speedup.

### 2026-11-23
* `training` `MoE` `networking` [A Pipeline-Parallel System for Depth-Recurrent Models](http://arxiv.org/abs/2611.30581v1)
  > **TL;DR**: Presents Loop-PP, a pipeline parallelism system for depth-recurrent (looped) models with cyclic stage graphs. It introduces a new scheduler and communication protocol to handle multiple stage visits per micro-batch. Reduces peak memory by up to 32.8% and increases throughput by 12.7% for 8B-60B MoE models.
* `MoE` `kernel` `serving` [GC-MoE K3: A Green-Context Role Graph for Latent Mixture-of-Experts Decode](http://arxiv.org/abs/2611.30542v1)
  > **TL;DR**: Proposes GC-MoE K3, a CUDA Graph-based scheduler for Mixture-of-Experts layers that optimizes the compute graph by splitting roles and overlapping operations. Achieves a mean speedup of 1.1324x against an SGLang-style reference on Blackwell GPUs.
* `serving` `edge` [CGSpec: Consistency-Guided Speculative Decoding with Overlap-Aware Verification Scheduling for Edge-Cloud Inference](http://arxiv.org/abs/2611.30455v1)
  > **TL;DR**: Proposes CGSpec, a framework for multi-client edge-cloud speculative decoding that minimizes draft disagreement and improves verifier scheduling. It uses consistency-guided draft tree construction and an overlap-aware scheduler for verification. Achieves up to 33.0% higher mean client throughput than SOTA methods.
* `serving` `multi-modal` `edge` [MotionServe: Efficient Multi-Robot Serving by Exploiting Robot Execution Slack](http://arxiv.org/abs/2611.30083v1)
  > **TL;DR**: Presents MotionServe, a shared-GPU serving system for multi-robot VLA policies that coordinates observation timing with batch formation to avoid robot stalls. Uses motion-aware triggers and SlackBatch scheduling to overlap inference with execution. At 96 robots, reduces mean stall per episode by 43.4%.
* `kernel` `serving` `quantization` [Fast 4-bit KV-Cache Decoding on Hopper GPUs: Why Existing Kernels Are Slow and How to Fix Them](http://arxiv.org/abs/2611.30027v1)
  > **TL;DR**: Proposes a new GPU kernel for 4-bit KV-cache decoding on Hopper GPUs to overcome software decoding bottlenecks. The design overlaps data loading with computation via TMA and optimized warp scheduling. Achieves 67-75% of peak bandwidth and decodes 1.12-1.64x faster per step than FP8 in vLLM.
* `hardware` `serving` [Measuring GPU Memory Traffic on the NVIDIA GB10 Without C2C Telemetry](http://arxiv.org/abs/2611.29915v1)
  > **TL;DR**: Presents a method to measure GPU memory traffic on NVIDIA's GB10 system without C2C telemetry, using L2 sector counters. Applied to Mistral 7B inference, the tool measures 13.47 GiB read per token at 83% of peak memory bandwidth.
* `agent` `serving` `offloading` [TideSand: Performance-Accurate Sandbox Multiplexing for LLM Agents](http://arxiv.org/abs/2611.31118v1)
  > **TL;DR**: Presents TideSand, a system for multiplexing resources in LLM agent sandboxes. It uses agent-aware scheduling, speculative memory swapping, and selective rollback to reduce contention. Achieves 3.8-10x higher throughput than strict reservation while maintaining tool-call fidelity.

### 2026-11-22
* `serving` `agentic` [NoeVera: Can Knowledge Guide Experiments and Experiments Refine Knowledge?](http://arxiv.org/abs/2611.29255v1)
  > **TL;DR**: Presents NoeVera, an agentic system that uses a knowledge base to guide LLM serving configuration experiments. It employs decision-aware retrieval and role-specific agents to invoke simulators, reducing search iterations. Achieves within 5% of optimum in a median of 6-7 simulator calls and 1.30x vLLM throughput.
* `kernel` `sparse` `serving` [Zarc: Exact Nearest Neighbors over a Billion Vectors in Seconds](http://arxiv.org/abs/2611.29252v1)
  > **TL;DR**: Presents Zarc, a system for exact nearest neighbor search using a proof-based vector filtering method. It stores compact proof rows in GPU memory and fetches full vectors for candidates, enabling exact search on billion-scale datasets. Achieves 1.1-second query time for 10k queries on 1B vectors, versus 5 minutes for exhaustive search.
* `training` `RL` [ARC: Adaptive Rollout Control for Efficient Synchronous LLM Reinforcement Learning](http://arxiv.org/abs/2611.29156v1)
  > **TL;DR**: Addresses accelerator idling and wasted computation in synchronous RL for LLMs. Proposes ARC, a closed-loop architecture with calibrated backfill and deferred completion to dynamically manage rollout groups. Reduces rollout time by 37.4% and improves throughput by 50.1%.
* `serving` `networking` [When Does Decomposition Help? Empirical Study on Workload-Architecture Affinity in LLM Inference Serving](http://arxiv.org/abs/2611.29104v1)
  > **TL;DR**: Empirically studies when decomposed architectures (e.g., pipeline parallelism, disaggregation) improve LLM inference serving efficiency. Compares five serving organizations on fixed hardware, finding a workload-architecture affinity. A hybrid pipeline-based design reduces time to first token for long prompts by 58-59%.

### 2026-11-21
* `serving` `offloading` [HiPerfCC-KVCache: Accelerating Confidential LLM Serving with Hierarchical KV Caching](http://arxiv.org/abs/2611.28702v1)
  > **TL;DR**: Addresses the performance degradation of hierarchical KV caching under GPU confidential computing. Proposes HiPerfCC-KVCache with optimized resource management and parallelized transfers using auxiliary contexts. Achieves up to 2.72x higher throughput and 59% lower time to first token.
* `serving` `sparse` `offloading` [IndexerStage: Staging Indexer-K across Memory Tiers for Sparse-Attention LLM Serving](http://arxiv.org/abs/2611.28625v1)
  > **TL;DR**: Addresses GPU memory bottleneck in sparse-attention LLM serving from Indexer-K state. Proposes IndexerStage, a runtime that stages state across memory tiers with joint admission control for transfers. Increases batch size by up to 23.08% and decode throughput by up to 1.31x.
* `MoE` `offloading` `serving` [CCAMoE: Cache-Conditioned Adaptive Inference for Offloaded MoE](http://arxiv.org/abs/2611.28550v1)
  > **TL;DR**: Addresses decoding latency for memory-constrained MoE models using expert offloading. Proposes CCAMoE, a runtime that combines cache-conditioned speculative decoding and coordinated expert-cache updates, eliminating separate draft weights. Achieves up to 2.33x speedup over baselines.
* `serving` `sparse` `kernel` [DisSparse: Pipelined Top-$p$ Sparse Attention for Long-Context LLM Serving](http://arxiv.org/abs/2611.28522v1)
  > **TL;DR**: Proposes DisSparse, a system for efficient long-context LLM serving by replacing fixed-budget top-k with adaptive top-p sparse attention. Decouples selection from scheduling, pipelines computation, and introduces fast histogram-based kernels and token relocation. Achieves 1.17-1.80x speedup in sparsity analysis over top-p baselines.

### 2026-11-20
* `serving` `agent` `offloading` [Contexture: Runtime Context Eviction for High-Throughput Agent Serving](http://arxiv.org/abs/2611.26980v1)
  > **TL;DR**: Addresses GPU KV cache pressure from long agent histories. Proposes Contexture, a runtime context eviction system that identifies and removes superseded tool outputs to manage shared cache. Increases throughput under SLO by 20-73% and reduces GPU energy by up to 11%.

### 2026-11-19
* `serving` `offloading` [TideCache: Efficient Hybrid LLM Serving with Transparent Cache Management and Layer-Wise Streaming](http://arxiv.org/abs/2611.26619v1)
  > **TL;DR**: Presents TideCache to optimize hybrid LLM serving with heterogeneous KV caches. It uses a transparent cache pool, layer-wise streaming of bounded-state layers, and dynamic scheduling. Achieves up to 2.04x higher throughput and 20-59% lower P50 latency compared to SGLang with HiCache.
* `serving` `agent` `resource_management` [Held While Waiting: What LLM Agent Sessions Reserve on Serverless and Agent Runtimes](http://arxiv.org/abs/2611.26480v1)
  > **TL;DR**: Identifies resource inefficiency in LLM agent runtimes where environments are exclusively reserved per conversation, mostly during waiting. Proposes sharing environments across conversations and smarter conversation closing. Simulation shows 64 shared conversations reduce environments by 59x with minimal latency impact.
* `serving` `agent` `offloading` [Aggron: Aggressive Compression of Agentic KV Caches during Head-of-Line Stalls in the Request Queue](http://arxiv.org/abs/2611.26435v1)
  > **TL;DR**: Addresses the KV cache capacity bottleneck in long, multi-turn LLM agent serving. Proposes Aggron, a system that performs aggressive, selective KV cache compression during head-of-line stalls using a separate summarization queue. Achieves a 27-31% reduction in P99 program latency at high load.
* `serving` `kernel` `sparse` [Accelerating Mixture of Block Attention via Dynamic Routing, KV-Centric Execution and Runtime Pipelining](http://arxiv.org/abs/2611.26268v1)
  > **TL;DR**: Improves inference efficiency for Mixture of Block Attention (MoBA) by co-designing dynamic routing, KV-centric execution, and runtime pipelining to decouple scheduling from retention granularity. Accelerates end-to-end generation by 1.20-1.60x over FlashMoBA with a higher RULER score.
* `networking` `training` `hardware` [Towards Scale-Up Networking: Challenges and Open Questions](http://arxiv.org/abs/2611.26156v1)
  > **TL;DR**: Analyzes communication bottlenecks in distributed AI training/inference systems. Derives requirements from parallelism strategies to evaluate scale-up fabrics (topologies, protocols, semantics). Provides a framework to assess trade-offs in performance, scalability, and cost for future interconnects.
* `serving` `offloading` [Live Migration of Gated DeltaNet Requests: Exact Catch-Up and the Cost of Log Backlog](http://arxiv.org/abs/2611.26153v1)
  > **TL;DR**: Presents a system for live migration of streaming LLM inference requests (Gated DeltaNet) between workers. Proposes compact update logs and exact catch-up methods for state transfer. Reduces median handoff gap from ~450 ms to 81 ms with 32-step replay at 10 MB/s.
* `kernel` `serving` [AscMLA: Unlocking FP4 Efficiency for Long-Context MLA Decoding through Asymmetric Scaling](http://arxiv.org/abs/2611.26106v1)
  > **TL;DR**: Proposes AscMLA, a method to enable efficient FP4 quantization for long-context multi-head latent attention (MLA) KV caches. Uses asymmetric scaling for K and V with pipelined scale delivery to avoid dequantization overhead. Achieves a 1.35x geometric-mean speedup over TRT-LLM's FP8 kernels.

### 2026-11-18
* `agent` `serving` `offloading` [TripleKV: Predict, Prefetch, Protect -- KV Cache Management for AI Agents](http://arxiv.org/abs/2611.25112v1)
  > **TL;DR**: Addresses KV cache retrieval stalls during LLM agent inference by proposing TripleKV, a three-tier cache manager that prefetches KV blocks during tool execution. Reduces P95 time-to-first-token by up to 49% and critical-path SSD reads to under 10%.
* `serving` `training` [Berth: SLO-Preserving GPU Sharing Without New Preemption](http://arxiv.org/abs/2611.25091v1)
  > **TL;DR**: Proposes Berth, a user-space system for SLO-preserving GPU sharing between latency-sensitive LLM inference and best-effort training. Uses a preloaded shim to control when best-effort kernels are fed to the GPU, avoiding kernel/driver modifications. Achieves near-isolation SLO attainment while increasing best-effort throughput by 2.7-3.5x.
* `serving` `offloading` `kernel` [Twindex: Index Cache Offloading with Coarse-to-Fine Selection for Long-Context Sparse-Attention Serving](http://arxiv.org/abs/2611.25078v1)
  > **TL;DR**: Addresses the GPU memory bottleneck caused by indexer caches in long-context sparse-attention model serving. Proposes Twindex, a system that offloads the full indexer cache to host memory while keeping a learned, compact coarse-grained copy in HBM for candidate selection. Increases the number of concurrent requests by up to 3.03x at 1M tokens with minimal accuracy loss.
* `MoE` `serving` `training` [Harvesting Expert-Parallel Bubbles for Fine-Tuning](http://arxiv.org/abs/2611.24496v1)
  > **TL;DR**: Proposes BubbleTea, a colocation system that reclaims idle expert-parallel bubbles in MoE model serving for fine-tuning. Dynamically schedules fine-tuning chunks by predicting per-GPU bubbles from token assignments. Achieves 1.9-6.2x higher fine-tuning throughput than a state-of-the-art system with p90 latency within 10% of serving alone.
* `serving` `kernel` [A Runtime System for Mitigating Crossbar Port Contention on SM-Partitioned GPUs](http://arxiv.org/abs/2611.24458v1)
  > **TL;DR**: Investigates crossbar port contention for latency-critical LLM inference on GPUs with concurrent workloads. Proposes GPCPlace, a runtime system that dynamically chooses between spreading or packing workloads across GPU clusters. Improves latency-critical workload speed by 1.15x on average over baseline.
* `kernel` `serving` [Dissecting an Unexplored SASS Control-Code Field: Barrier Exemption and Programmable Warp Priority](http://arxiv.org/abs/2611.24437v1)
  > **TL;DR**: Investigates an unexplored GPU ISA control code for barrier exemption and programmable warp priority. Proposes a binary optimizer to insert these codes post-compilation, improving warp scheduling. Speeds up end-to-end LLM inference in vLLM by up to 3.6%.
* `training` `diffusion` [OpenGNS: An Open Dataset of the Gradient Noise Scale across Vision, Language, and Diffusion Models](http://arxiv.org/abs/2611.24331v1)
  > **TL;DR**: Presents OpenGNS, a dataset of Gradient Noise Scale measurements for studying training dynamics. Analyzes GNS trends across vision, language, and diffusion model families using Maximal Update Parameterization. Finds GNS acts as a stable 'training temperature' under muP scaling.
* `serving` `training` `offloading` [eFAIR: Fair LLM Serving under Hourly Electricity Commitments](http://arxiv.org/abs/2611.24119v1)
  > **TL;DR**: Presents eFAIR, an online scheduler for fair LLM serving under hourly electricity constraints. It coordinates request dispatching, power budgeting, and GPU frequency scaling via a leximin-optimal normalized-throughput target. Improves the 10th percentile normalized throughput by 28.0%-31.0% over baselines while adhering to energy budgets.
* `serving` `edge` `networking` [LEDGE: An Efficient Simulator for Distributed LLM Serving on Heterogeneous Edge Devices](http://arxiv.org/abs/2611.24085v1)
  > **TL;DR**: Presents LEDGE, a lightweight simulator for distributed LLM serving on heterogeneous edge devices. It uses event graphs and pre-calibrated performance models to explore placements and predict latency without tensor execution. Achieves 135.3x aggregate speedup over physical inference with a 3.6% latency MAPE.
* `serving` `kernel` `MoE` [A Fast, Programmable GPU-to-CPU Invocation Layer for GPU-Initiated Communication](http://arxiv.org/abs/2611.23848v1)
  > **TL;DR**: Investigates GPU-initiated communication for improving workload performance. Proposes KIWI, a programmable reverse-offload framework enabling custom communication operations. Reduces per-output token time in vLLM by up to 29% for mixture-of-experts models.
* `serving` `agent` `offloading` [TripleKV: Predict, Prefetch, Protect -- KV Cache Management for AI Agents](http://arxiv.org/abs/2611.25112v1)
  > **TL;DR**: Addresses the problem of KV cache management overheads for LLM agents with large, concurrent contexts. Proposes TripleKV, a three-tier cache system that predicts tool completion to prefetch KV blocks from SSD to DRAM, avoiding GPU stalls. Reduces critical-path SSD reads from 45-76% to under 10% and cuts P95 TTFT by up to 49%.
* `serving` `training` `MoE` [Harvesting Expert-Parallel Bubbles for Fine-Tuning](http://arxiv.org/abs/2611.24496v1)
  > **TL;DR**: Presents BubbleTea, a system that colocates fine-tuning within the expert-parallel bubbles of serving MoE LLMs. It predicts per-GPU idle time from token routing and fills it with fine-tuning chunks that reuse loaded weights. Achieves 1.9-6.2x faster fine-tuning throughput than a baseline while keeping p90 latency increase below 10%.

### 2026-11-17
* `training` `networking` `sparse` [SPICE: Sparse Parameter Gossip for LLM Pretraining](http://arxiv.org/abs/2611.23053v1)
  > **TL;DR**: Addresses communication bottlenecks in decentralized LLM pretraining across limited bandwidth. Proposes SPICE, which uses sparse parameter gossip with error feedback for efficient peer-to-peer exchanges. Achieves higher throughput than DDP and dense gossip under bandwidth constraints.
* `serving` `offloading` `kernel` [Storing the Gemma 4 K=V Cache Once: Exact Global-KV Memory Savings in a Paged Serving Engine with Unchanged Attention Kernels](http://arxiv.org/abs/2611.23035v1)
  > **TL;DR**: Proposes storing a single projection for Gemma 4's KV cache instead of separate keys and values, leveraging the model's specific mathematical relationship. A modified paged attention kernel reads this compact cache via strided views. Reduces KV memory per request by 1.34-1.40x and increases decode throughput by up to 1.30x.
* `agent` `offline` `kernel` [CodeReel: Accelerating Code-to-Video Agents with Exact Frame Reuse and Blocking-Aware Scheduling](http://arxiv.org/abs/2611.22967v1)
  > **TL;DR**: Improves the efficiency of code-to-video agents by minimizing redundant frame rendering. Proposes CodeReel with exact frame reuse via command-based keys and a blocking-aware scheduler that runs checks and renders in parallel. Cuts agent wait time by 36.3% compared to a baseline parallel pipeline.
* `serving` `kernel` `hardware` [SpecSearch: Towards Hardware-Aware Efficient Speculative Decoding](http://arxiv.org/abs/2611.22296v1)
  > **TL;DR**: Presents SpecSearch, a hardware-aware search engine for optimizing speculative decoding configurations to maximize LLM inference throughput. It uses an analytical cost model and a Jev-based predictor to select draft lengths and precisions. Achieves up to 2.01x higher throughput than autoregressive decoding on vLLM.
* `serving` `offloading` `kernel` [XM-Sparse: High-Throughput Sparse-Attention LLM Serving over Scale-up Memory Pools](http://arxiv.org/abs/2611.22280v1)
  > **TL;DR**: Addresses the bottleneck of GPU HBM capacity for sparse-attention LLM serving. Proposes XM-Sparse, a system that aggressively offloads KV and index caches to scale-up memory pools using TMA-based retrieval and coordinated prefetching. Achieves up to 4.98x higher throughput than PCIe-based offloading.
* `MoE` `serving` `networking` [Communicate the Change: Efficient Expert Parallelism via Activation Compression](http://arxiv.org/abs/2611.22215v1)
  > **TL;DR**: Proposes EchoMoE to reduce MoE inference communication bottlenecks by compressing hidden state differences relative to a reference. Reduces inter-node communication volume by 58% and improves throughput by 22.6%, with minimal accuracy loss.
* `training` `RL` `offloading` [TAILROLL: Tail-Aware Rollout Acceleration for RL-Based LLM Post-Training](http://arxiv.org/abs/2611.22206v1)
  > **TL;DR**: Addresses the rollout bottleneck in RL post-training of LLMs caused by straggler responses. Proposes TAILROLL, an online scheduler with in-flight migration and sufficiency-gated termination to balance load and reduce idle time. Reduces rollout bubble ratio by 21-74% and cuts full step time by 21-22%.
* `serving` `storage` `networking` [Collecting Infrastructure-Level Measures for Energy Analysis in Modern Computing Infrastructures](http://arxiv.org/abs/2611.22160v1)
  > **TL;DR**: Proposes a methodology for cluster-wide, synchronous energy and performance data collection to analyze modern heterogeneous workloads. Designs a scalable pipeline aggregating metrics at 1 Hz from multiple infrastructure subsystems. Case study on LLM inference reveals system-level dynamics missed by localized measurement.
* `serving` `offloading` `edge` [HyCoInfer: Cloud-Edge Collaborative Inference for Large Language Models on Heterogeneous GPU-FPGA Architectures](http://arxiv.org/abs/2611.22086v1)
  > **TL;DR**: Proposes a hybrid cloud-edge LLM serving system, HyCoInfer, that offloads decoding to edge FPGAs. It uses load-aware request partitioning and optimizes KV cache transfer with compression to balance workloads. At 500 Mbps, it achieves 4.11x higher request goodput and reduces mean latency by 61.1%.

### 2026-11-16
* `training` `quantization` `kernel` [CertiSum: Bitwise-Identical MXFP4 Training Across Platforms and Parallelism Layouts](http://arxiv.org/abs/2611.21584v1)
  > **TL;DR**: Presents CertiSum to ensure bitwise-deterministic training with MXFP4 quantization across hardware and parallelism layouts. The method certifies native matrix multiplication results for exactness and recomputes uncertified outputs using exact kernels. Adds 11.8-60.5% latency vs. non-exact MXFP4 while achieving speedups of up to 1.70x over deterministic BF16.
* `serving` `multi-modal` [A Matter of Stages: Energy-Latency Trade-offs in Multimodal LLM Serving](http://arxiv.org/abs/2611.21165v1)
  > **TL;DR**: Explores the energy-latency trade-offs of disaggregating visual encoding, prefill, and decode stages for multimodal LLM serving. Systematically characterizes fused vs. EPD-disaggregated architectures and introduces a budgeted frequency exploration strategy. EPD disaggregation reduces GPU energy per request by 13.3-37.0% at nearly identical throughput.
* `networking` `inference` `edge` [Network-Native DNN Architecture Synthesis for Distributed Inference](http://arxiv.org/abs/2611.20824v1)
  > **TL;DR**: Proposes network-native DNN architecture synthesis, where the physical network topology dictates the neural network structure for distributed inference. Uses an LP-based algorithm to allocate computation across nodes under resource constraints. Achieves up to 10.69% higher accuracy than a model-first baseline under matched network deadlines.

### 2026-11-15
* `serving` `offloading` `thinking` [Making Preemption Productive in Long-Output LLM Serving](http://arxiv.org/abs/2611.20106v1)
  > **TL;DR**: Addresses KV cache thrashing from preemption during long-output LLM serving. Proposes Stint, which stores and restores fixed-length KV snapshots in CPU memory using fused kernels and age-based readmission. Reduces p99 time per output token by 50.7% and increases throughput by 12.0%.

### 2026-11-13
* `serving` `agent` [Callo: Serving Cache-Miss Requests with Speculative Decoding on Invalidated KV under Prefill-Decode Disaggregation](http://arxiv.org/abs/2611.18459v1)
  > **TL;DR**: Addresses latency from frequent KV cache invalidation in agent sessions. Proposes Callo, a disaggregated system that speculatively decodes using invalidated KV caches and verifies drafts against the exact state. Achieves 1.05-1.19x speedup over vLLM.
* `networking` `kernel` `serving` [Compiling Specialized GPU-Initiated Networking](http://arxiv.org/abs/2611.18145v1)
  > **TL;DR**: Addresses the optimization of GPU-initiated communication in ML systems. Proposes Obaleth, a compiler that co-optimizes computation and communication in a kernel's IR. On 256 H100 GPUs, runs all-to-all 2.3x faster than NCCL GIN and serves a 235B model 1.29x faster.
* `training` `networking` `kernel` [Zero-SM NCCL: A Systematic Guide to Designing and Deploying SM-Free GPU Communication](http://arxiv.org/abs/2611.18075v1)
  > **TL;DR**: Presents Zero-SM NCCL, a communication library that bypasses GPU SMs to reduce interference with computation. It uses copy engines and a CPU proxy for RDMA. In FSDP training, it accelerates pipeline parallelism by up to 15% and improves overlapped GEMM performance.
* `RL` `serving` `training` [TIDE: Reclaiming Lost Performance In On-Policy Reinforcement Learning](http://arxiv.org/abs/2611.17924v1)
  > **TL;DR**: Addresses resource under-utilization in synchronous, on-policy RL post-training of LLMs caused by long-tail rollouts. Proposes TIDE, which dynamically repurposes rollout GPUs for training and migrates rollouts between engines to boost throughput. Achieves a 1.36x end-to-end speedup over colocated baselines.
* `networking` `agent` `offline` [OrbitWeaver: LLM Agent Planning with Simulation Feedback for Optically Interconnected Orbital GPU Clusters](http://arxiv.org/abs/2611.17850v1)
  > **TL;DR**: Presents OrbitWeaver, an offline LLM agent planner to optimize rank placement and communication order for orbital GPU clusters with optical interconnects. The agent uses simulation feedback to coordinate link access and reduce contention, achieving a 6.2-33.5% reduction in mean job completion time.
* `hardware` `kernel` [SIMTurn: Lightweight Divergent Subgroup Scheduling for Intra-Warp Synchronization](http://arxiv.org/abs/2611.17827v1)
  > **TL;DR**: Addresses deadlock from intra-warp synchronization in SIMT execution. Proposes SIMTurn, a compiler-hardware co-design using yield instructions and bounded subgroup pools for context switching. Achieves up to 2.7x speedup over baseline while adding only 17-24% scheduler area overhead versus 39-91% for full ITS.
* `training` `storage` `kernel` [TailGuard-GDS: Tail-Safe Control of GPU Storage Data Movement](http://arxiv.org/abs/2611.17824v1)
  > **TL;DR**: Investigates how to minimize tail latency in GPU data movement for distributed training. Proposes TailGuard-GDS, a runtime that dynamically selects optimal I/O delivery plans per application phase based on real-time profiling. Reduces FSDP step p95 latency by 18.4% and GPU-idle p95 by 25.3% versus the strongest fixed path.
* `serving` `edge` `networking` [Superfluid: Local AI Server for Distributed LLM Inference](http://arxiv.org/abs/2611.17753v1)
  > **TL;DR**: Presents Superfluid, a local AI server for distributed LLM inference that pools heterogeneous devices into a unified service. It uses a scheduler for request prioritization and shared prompt computation. Achieves median first-token latency of 12s across 6 machines and scales to 10.6k tok/s on 12 M3 Ultras.
* `kernel` `training` [AscendGYM: A Cost-Aware Kernel Optimization Benchmark for Real-World Workloads on Ascend NPUs](http://arxiv.org/abs/2611.17621v1)
  > **TL;DR**: Presents AscendGYM, a benchmark for cost-aware kernel optimization on Ascend NPUs using kernels and tensor shapes from real LLM training/inference workloads. Introduces Speedup-Token Score to measure performance gain relative to optimization cost. The benchmark contains 48 kernels across three difficulty levels.
* `training` `storage` `kernel` [TailGuard-GDS: Tail-Safe Control of GPU Storage Data Movement](http://arxiv.org/abs/2611.17824v1)
  > **TL;DR**: Addresses tail-latency of GPU data movement during model training. Presents TailGuard-GDS, a runtime that dynamically selects optimal I/O paths (e.g., GPUDirect Storage vs. host staging) for PyTorch FSDP/DeepSpeed workloads. Reduces training step p95 latency by up to 42.6% compared to fixed-path baselines.

### 2026-11-12
* `offline` `agent` `serving` [Reducing Batch Makespan for LLM Agent Workloads through Inference-Environment Coordination](http://arxiv.org/abs/2611.16661v1)
  > **TL;DR**: Presents coordinated optimizations to reduce the makespan of batch LLM agent workloads, which alternate between inference and environment interaction. Methods include a resource model for GPU allocation, trajectory-aware scheduling, and Chain-Advancing Action Scheduling (CAAS). Achieves makespan reductions of 10.4% to 65.0% on various benchmarks.
* `training` `multi-modal` [SS-HSDP: Efficient and Flexible Sharded Data Parallelism via Runtime-Update Decoupling](http://arxiv.org/abs/2611.16467v1)
  > **TL;DR**: Proposes SS-HSDP, a sharded data-parallel training framework that decouples runtime compute layouts from optimizer parameter structures to improve flexibility and efficiency. It uses shared data views and hierarchical sharding, achieving up to 21.7% higher MFU than baselines.
* `training` `RL` `hardware` [LoCoJAX: Host-Local Coordination for Small-Model RL on TPUs](http://arxiv.org/abs/2611.16301v1)
  > **TL;DR**: Addresses high host-coordination overhead for small-model RL training on TPUs. Proposes LoCoJAX, a system with local rollout/reward processing on each host and synchronous global training. Achieves 1.3-3.6x faster per-step time compared to a Pathways baseline on an 8-64 chip setup.
* `kernel` `serving` [MegaOps: A Kernel Overlapping Framework with PyTorch-like Modularity and Megakernel Performance](http://arxiv.org/abs/2611.16248v1)
  > **TL;DR**: Investigates if modular kernel-per-operator ML frameworks can match megakernel performance. Proposes MegaOps, a framework that overlaps kernel execution on separate CUDA streams by synchronizing on individual data tiles instead of entire kernels. Achieves 1.09x-1.10x the decode throughput of the best-performing baseline on H100 GPUs.
* `serving` `kernel` `MoE` [GC-MoE on SM120: Overlapping Expert-Parallel Token Dispatch with Warp-Level FP8xFP4 Block-Scaled MMA on Consumer Blackwell](http://arxiv.org/abs/2611.16219v1)
  > **TL;DR**: Optimizes expert-parallel MoE model inference latency on consumer GPUs by designing a high-performance kernel using SM120's warp-level FP8xFP4 tensor cores and a novel token dispatch/caching system. Achieves 1.52x speedup over FlashInfer on an 8xRTX PRO 5000 setup.
* `serving` `offloading` [Fast Serverless LLM Cold Starts by Sharing and Prewarming Startup Work](http://arxiv.org/abs/2611.16180v1)
  > **TL;DR**: Addresses slow LLM cold starts in serverless platforms. Proposes Cairn, which shares compiled engine artifacts and weights via a CXL memory pool and pre-warms model-independent setup. Achieves 4.1-5.2x faster cold starts and 64% lower median TTFT.

### 2026-11-11
* `training` `kernel` `hardware` [Starscream: Reimagining LLM Sharding on AMD Instinct GPUs with GPU Partitioning](http://arxiv.org/abs/2611.15951v1)
  > **TL;DR**: Addresses performance degradation of LLM sharding strategies on modern multi-die GPUs with NUMA characteristics. Proposes Starscream, which introduces an orthogonal intra-GPU sharding dimension to preserve kernel shapes and minimize communication. Achieves up to 4x speedup for attention kernels on AMD MI300X.
* `serving` `quantization` [Smart Model Routing for Order-of-Magnitude LLM Cost Reduction](http://arxiv.org/abs/2611.15911v1)
  > **TL;DR**: Proposes a model routing framework to reduce LLM inference costs by directing queries to the cheapest model predicted to answer adequately. Uses a threshold-based policy and calibration. Achieves up to an order-of-magnitude cost reduction over always using frontier models under specific pricing.
* `MoE` `offloading` [Fewer Expert Transfers Without Changing Routing: Expert Eviction for MoE Offloading](http://arxiv.org/abs/2611.15842v1)
  > **TL;DR**: Investigates how to reduce CPU-to-GPU expert copies in offloaded MoE models. Proposes an eviction policy that removes the expert whose next use is farthest in the future. Copies 2.1x fewer experts than LRU at no quality loss, achieving within 3.5% of the optimal copy count.
* `MoE` `training` `sparse` [MoE Pretraining:Parallelism Layout Changes the Model, Not Quality](http://arxiv.org/abs/2611.15271v1)
  > **TL;DR**: Investigates how parallelism layout affects model reproducibility during MoE pretraining. Compares models trained with different parallel strategies and random seeds using fp32/16 on CPUs/GPUs. Finds layout changes model parameters (90% routing differences) but not final quality, with routing instability driven by near-tie expert selections.
* `serving` `kernel` [Read Once, Answer Many: Parallel Prompting for Shared-Context LLM Inference](http://arxiv.org/abs/2611.15130v1)
  > **TL;DR**: Addresses the memory bandwidth bottleneck when decoding multiple questions on the same long document in LLM inference. Proposes Parallel Prompting, which decodes questions as independent streams with a stream-id attention mask to share KV cache reads. Achieves 3.7x-6.0x faster decoding than stock SGLang on A100 and A6000 GPUs.
* `serving` `agent` `offloading` [Recompute or Restore? Host-Tier KV for Multi-Model Agent Workflows on a Static-Graph NPU Serving Stack](http://arxiv.org/abs/2611.15126v1)
  > **TL;DR**: Investigates whether to recompute or restore evicted KV cache prefixes for multi-agent workflows on a static-graph NPU. Proposes a host-DRAM tier with a scheduler-aware event model to restore prefixes via offloading. Raises workflow SLO attainment from 22.8% to 100% in overload conditions.
* `serving` `multi-modal` `edge` [Scaling VLA Serving Under Robotic Execution Constraints](http://arxiv.org/abs/2611.14969v1)
  > **TL;DR**: Addresses the challenge of efficiently serving Vision-Language-Action models for a fleet of physically-constrained robots. Proposes XInfer, a system that coordinates heterogeneous computation and manages interference to balance GPU efficiency with real-time feedback. Achieves 1.26-3.75x higher effective robot capacity than state-of-the-art systems.
* `inference` `kernel` [SubGPU Pipelining: Intra-GPU Fine-Grained Spatial Parallelism for LLM Inference](http://arxiv.org/abs/2611.14904v1)
  > **TL;DR**: Addresses underutilization of GPU resources during LLM inference. Proposes SubGPU Pipelining, a fine-grained spatial execution model that partitions and pipelines operator graphs across SM pools. Reduces decoder iteration time by 10.33% and improves DRAM throughput utilization.

### 2026-11-10
* `serving` `offloading` [Can KV Cache Be Reused Across Model Updates? A DeepSeek-V4-Flash Case Study](http://arxiv.org/abs/2611.14051v1)
  > **TL;DR**: Investigates if KV caches from previous model versions can be reused for faster inference on updated models. Studies Direct Cache Reuse on DeepSeek-V4-Flash updates, measuring Functional Cache Divergence. Achieves median time-to-first-token speedups of 2.10–5.08x on QA benchmarks despite behavioral changes.
* `serving` `quantization` [Scaling Shapley Energy Attribution to Large LLM Batches](http://arxiv.org/abs/2611.13802v1)
  > **TL;DR**: Presents StepSplit, a method to fairly attribute GPU energy consumption to individual LLM inference requests in batched serving. It derives a closed-form Shapley value based on step-wise energy decomposition (shared + request-specific). Achieves 0.4-4.3% L1 error vs. 13.4-61.3% for token-proportional allocation.
* `serving` `agent` `training` [Multi-Objective Scheduling of LLM-Based Multi-Agent Workflows in Cloud Computing](http://arxiv.org/abs/2611.13740v1)
  > **TL;DR**: Addresses scheduling LLM-based multi-agent workflows in the cloud to minimize latency and cost while maximizing utilization. Proposes MO-SAIC, a framework with four multi-objective schedulers. Evaluations show a reduction in monetary cost by up to 35% compared to single-objective baselines.
* `serving` `quantization` `offloading` [Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence](http://arxiv.org/abs/2611.13730v1)
  > **TL;DR**: Presents tritify, a system for reproducible LLM/MoE/video model inference using exact integer arithmetic instead of floating-point. Achieves bit-identical outputs across different hardware and distributed setups, verified on a 106B parameter MoE model split across multiple machines.
* `serving` `kernel` [ForeSpark: Joint Draft and Verification Budget Scheduling for Parallel Speculative Decoding](http://arxiv.org/abs/2611.13442v1)
  > **TL;DR**: Proposes ForeSpark, a system for joint draft and verification budget scheduling in parallel speculative decoding to reduce wasted compute from drafting unverified tokens. It uses a context-aware estimator and lightweight scheduler to dynamically allocate draft/verify lengths, improving throughput by up to 2.49x over autoregressive decoding.
* `offloading` `serving` `storage` [Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines](http://arxiv.org/abs/2611.13413v1)
  > **TL;DR**: Investigates how to efficiently place large LLM lookup tables for inference. Proposes SlackTier, a system that prefetches table rows based on per-layer deadlines to offload tables to slower storage tiers. Reduces host memory from 212 GiB to 34 GiB with only a 1.4% increase in token latency while enabling a 36% throughput gain.
* `serving` `agent` `offloading` [Bursts That Outlast Themselves: Persistent Degradation in Prefix-Cached Agent Serving](http://arxiv.org/abs/2611.13412v1)
  > **TL;DR**: Identifies metastability in LLM agent serving with prefix caching, where small bursts trigger persistent degradation. Proposes a budgeter that bounds the resident KV demand of active sessions to the cache pool to prevent collapse. Prevents failure and recovers throughput from a 50% drop in all tested runs.
* `training` `agentic` [Plumbline: When the Loss Lies, Validating LLM Training Correctly](http://arxiv.org/abs/2611.13393v1)
  > **TL;DR**: Presents Plumbline, a system to validate correctness throughout the LLM training lifecycle, from data to serving. It uses a systematic methodology and agentic workflows for onboarding new models and tracing root causes. Found 61 problems (32 silent) across 3 frameworks and 5 models.

### 2026-11-09
* `MoE` `training` `networking` [Release Sooner, Expose Less: Offloading MoE Dispatch in NCCL-EP under Dual-Batch Overlap](http://arxiv.org/abs/2611.12362v1)
  > **TL;DR**: Investigates how to reduce GPU idle time in MoE model training with dual-batch overlap. Proposes three NCCL-EP configurations (GPI, GPI-MC, GDAKI Free Flow) that offload dispatch-send operations from the GPU. Achieves a 15-42% reduction in Time Per Output Token (TPOT) relative to baseline NCCL-EP and DeepEP v1.
* `kernel` `serving` [Mitigating SM-Level Load Imbalance in 3D Gaussian Splatting on GPUs](http://arxiv.org/abs/2611.12319v1)
  > **TL;DR**: Addresses SM-level GPU load imbalance in 3D Gaussian Splatting (3DGS) rendering, a key component for real-time generative models. Proposes a persistent kernel that schedules heavy screen tiles first and chunks outlier tiles across CTAs. Accelerates alpha blending by up to 2.93x in a large-scale urban scene.
* `serving` `agent` `offloading` [Evolving Infra: Agent-Adaptive LLM Serving at Scale](http://arxiv.org/abs/2611.12304v1)
  > **TL;DR**: Proposes Evolving Infra, an agent-adaptive LLM serving framework that dynamically adjusts compute allocation and distributed KV cache management based on agent workload signals. Reduces mean latency by 4.1x and P95 TTFT by 14x versus a baseline on up to 256 GPUs.
* `serving` `agentic` `offline` [RecoGEM: A Serving System for Production-Scale Generative Recommendation](http://arxiv.org/abs/2611.12296v1)
  > **TL;DR**: Presents RecoGEM, a serving system for generative recommendation models that autoregressively decode items. Uses a decoupled runtime--engine architecture to optimize attention, candidate selection, and execution for short sequences. Achieves 2.88× higher throughput and P99 latency < 35 ms versus baselines.
* `thinking` `serving` `edge` [Late but Valuable: Why Deadlines Change the Measured Value of LLM Reasoning](http://arxiv.org/abs/2611.11910v1)
  > **TL;DR**: Investigates how deadlines affect the measured value of LLM reasoning in automated labs. Proposes evaluating the actual executed action (model answer or fallback) based on arrival time. Shows thinking mode's value can be overstated by 0.0241 per decision when deadlines are missed.
* `serving` `MoE` `networking` [OverlapAdvisor: Modeling and Adapting Computation-Communication Overlap for Distributed MoE Serving](http://arxiv.org/abs/2611.11857v1)
  > **TL;DR**: Presents OverlapAdvisor, a performance model for optimal computation-communication overlap strategy in distributed MoE serving. It uses a unified model considering workload and hardware to select strategies at launch time. Achieves up to 31.7% higher throughput and 1.59x kernel speedup.
* `kernel` `hardware` `serving` [Exploiting Native Hardware Heterogeneity: Custom GPSIMD Operators for Accelerating Emerging LLM Memory on AWS Trainium](http://arxiv.org/abs/2611.11820v1)
  > **TL;DR**: Proposes a toolchain to create custom GPSIMD operators on AWS Trainium accelerators for LLM memory modules. The method compiles and injects C++ operators to optimize irregular n-gram hashing and sparse table lookups. Achieves up to 1.14x speedup in Engram computation for DeepSeek-V4.1-Flash.
* `serving` `offloading` `storage` [Why Kubernetes Cannot Contain a Full Lazy-Pulling Cache: Two Impossibility Results and a Bounded, Honest Design for Model Serving](http://arxiv.org/abs/2611.11739v1)
  > **TL;DR**: Addresses the lack of resource bounding for lazy-pulling model caches in Kubernetes, which causes failures. Proposes a bounded cache design with a filesystem-keyed byte budget and pass-through semantics for failed writes. Achieves zero file errors versus 273 failures in stargz-snapshotter at 90% cache fill.

### 2026-11-06
* `serving` `RAG` `agentic` [Nebula: Distributed Position-Independent Caching for LLM Serving](http://arxiv.org/abs/2611.09474v1)
  > **TL;DR**: Presents Nebula, a distributed LLM serving framework with position-independent caching (PIC) for workloads like RAG and agents. Uses optimistic accounting, ghost-hit feedback, and a prefill time model for cache management and scheduling. Reduces median TTFT by 61.4% and recovers 76.1% of tokens missed by prefix caching.
* `inference` `quantization` `kernel` [MINE: Entropy-coded Memory-efficient Inference for Large Language Models](http://arxiv.org/abs/2611.09424v1)
  > **TL;DR**: Proposes MINE, a lossless entropy coding method to accelerate memory-bound single-stream LLM inference. It uses dtANS-LLM, an auto-tuned GPU entropy coding scheme for quantized weights, integrated into vLLM. Achieves 2.52x speedup over baseline on an RTX 4060 Ti with a 2.1-bit quantized model.
* `training` `multi-modal` `video` [DataHelix: A CPU-GPU Co-Scheduling Data Plane for Multimodal Model Training](http://arxiv.org/abs/2611.09411v1)
  > **TL;DR**: Addresses data loading bottlenecks and resource heterogeneity in multimodal model training. Proposes DataHelix, a CPU-GPU co-scheduling data plane that uses metadata and cost-aware collective rebalancing. Achieves 2.72x geometric-mean throughput over standard DataLoaders.
* `training` `RL` `thinking` [RPEG: Training Reasoning Language Models Scalably and Cost-Effectively](http://arxiv.org/abs/2611.09207v1)
  > **TL;DR**: Addresses the high cost and complexity of scaling reinforcement learning pipelines for Reasoning Language Models (RLMs). Proposes RPEG, a data-centric graph IR and runtime that optimizes pipeline structure and execution. Achieves up to 2x performance improvement and 2.48x lower step latency on systems with 256 GPUs.
* `edge` `serving` [UniExit: A Unified Latency-Aware Early-Exit Runtime for Heterogeneous Edge AI](http://arxiv.org/abs/2611.09159v1)
  > **TL;DR**: Proposes UniExit, a runtime for latency-aware early-exit inference of heterogeneous CNN/Transformer models on edge devices. It uses dynamic latency prediction and budget-aware routing. Achieves improved deadline satisfaction and latency-accuracy trade-offs over static baselines.
* `serving` `offloading` [DARIC: A Position-Independent KV Cache Reuse System with Distribution-Aware Recomputation](http://arxiv.org/abs/2611.09109v1)
  > **TL;DR**: Proposes DARIC, a system-algorithm co-design for efficient position-independent KV cache reuse in LLM inference. It introduces a distribution-aware token selection strategy and a lightweight architecture for integration with standard engines. Achieves a 1.1x-4.5x speedup in time-to-first-token.
* `training` `scheduling` `RL` [Two-Layer Evolutionary Scheduling for Machine Learning Jobs in Multi-Cluster Environments](http://arxiv.org/abs/2611.09093v1)
  > **TL;DR**: Proposes EVO-GP, a two-layer evolutionary scheduler for ML jobs across GPU clusters. It decouples global job-to-cluster assignment from intra-cluster GPU allocation, using an evolutionary algorithm and a learned priority function. Reduces average weighted queuing time by up to 27% versus baselines.
* `MoE` `serving` `networking` [ISER-MoE: Dynamic In-Switch Replication of Hot Experts for Load Balancing in Expert-Parallel](http://arxiv.org/abs/2611.09008v1)
  > **TL;DR**: Addresses load imbalance from hot experts in MoE model serving. Proposes ISER-MoE, which uses in-switch multicast through NVLink to replicate hot experts to GPU groups, combined with a GPU scheduler. Improves throughput by 17.4% on a math benchmark for DeepSeek-V4-Pro.
* `serving` [Capital Efficiency, Isolation, Risk, and Ruin in Generative AI Inference Serving Infrastructure](http://arxiv.org/abs/2611.08999v1)
  > **TL;DR**: Addresses capital inefficiency in generative AI inference due to heterogeneous request costs. Proposes workload isolation, a fleet-level strategy that groups similar requests to prevent costly requests from dictating overall fleet efficiency. Analysis indicates this can prevent a 5-15% reduction in overall capital efficiency caused by heterogeneity.
* `serving` `agent` `offloading` [Inside the Trap: A Renewal Law for Prefix-Cache Collapse in LLM Agent Serving](http://arxiv.org/abs/2611.08902v1)
  > **TL;DR**: Investigates prefix-cache collapse in LLM agent serving where bursts cause KV cache misses and a non-draining backlog. Proposes a renewal law model for the trapped state and validates a session cap mechanism. In tests, the cap rescued all established traps without session shedding at the same load.
* `training` `RL` `offline` [Adaptive Scheduling Pipeline for Multi-Instance Asynchronous Reinforcement Learning](http://arxiv.org/abs/2611.08864v1)
  > **TL;DR**: Proposes an offline scheduler (ASP) to reduce rollout underutilization in multi-instance asynchronous RL for LLMs by mitigating padding, skewness, and sorting bubbles. Improves end-to-end throughput by up to 3.22x and reduces iteration time by 76.8% compared to MindSpeed-RL.

### 2026-11-05
* `quantization` `offloading` `serving` [StrataFlux: Memory-Hierarchy-Native Low-Bit LLM Inference](http://arxiv.org/abs/2611.08363v1)
  > **TL;DR**: Investigates how to maintain accuracy with extreme low-bit quantization for LLM inference. Proposes StrataFlux, a framework that co-designs refinement representations from host RAM/SSD with selective streaming and reuse. For 2-bit Llama-3.1-8B-Instruct, reduces WikiText-2 perplexity from 9.46 to 8.40 while maintaining 95.4% of the quantized base throughput.
* `diffusion` `kernel` `serving` [Measured Coupling for Parallel Decoding in Diffusion Language Models](http://arxiv.org/abs/2611.08307v1)
  > **TL;DR**: Presents a method to improve parallel decoding for diffusion language models by directly measuring token coupling via cheap probes, replacing mean-field approximation. Reduces the number of decoding steps required while maintaining accuracy, achieving faster inference.
* `offloading` `video` `multi-modal` [Precision - Preserving Subtensor Inference for a 22B Joint Audio - Video Generator under a Fixed GPU Working Set](http://arxiv.org/abs/2611.08023v1)
  > **TL;DR**: Presents Precision-Preserving Subtensor Inference (PSI), a runtime for a 22B parameter audio-video transformer that performs sub-block weight streaming to fit within a fixed GPU memory budget. Reduces peak memory from 8.5 GB to 360 MB while increasing mean inference time from 247s to 349s on an RTX A6000.
* `RAG` `networking` [ZeroRAG: Adaptive Semantic Peer Routing for Decentralized Retrieval-Augmented Generation](http://arxiv.org/abs/2611.07928v1)
  > **TL;DR**: Presents ZeroRAG, a decentralized routing layer for RAG that routes queries via a self-organizing peer-to-peer network without a central index. Uses a best-first walk with local neighbor state to steer queries. Achieves recall approaching a centralized system while scaling to 100,000 peers.
* `kernel` `hardware` `training` [Characterizing CUDA Locality Domains on Blackwell GPUs](http://arxiv.org/abs/2611.07535v1)
  > **TL;DR**: Characterizes latency implications of data placement on multi-die Blackwell GPUs using CUDA Locality Domains. Proposes die-aware adaptations for libraries like NCCL. Achieves speedups up to 111.3% for nvbandwidth and reduces GPU memory allocation overhead by 7-10x.
* `training` `kernel` `quantization` [ZYFA: Speed and Accuracy of FP8 FlashAttention on AMD CDNA4](http://arxiv.org/abs/2611.07496v1)
  > **TL;DR**: Presents ZYFA, optimized FP8 FlashAttention kernels for AMD MI355X GPUs to improve prefill throughput. Uses direct FP8 softmax computation, ping-pong scheduling, and probability scaling to improve kernel efficiency. Achieves 1.16-1.76x higher throughput than vendor kernels on real model activations.
* `training` `kernel` `networking` [KOSMOS: Self-scheduling Persistent Kernels for Communication-Compute Overlap](http://arxiv.org/abs/2611.07477v1)
  > **TL;DR**: Presents KOSMOS, a self-scheduling persistent kernel library that dynamically overlaps communication and computation in transformer layers for TP+SP and EP. Uses queues for on-demand workgroup role switching, fusing all collectives with GEMMs. Speeds up Megatron-LM training by 1.10-1.28x on AMD GPUs.

### 2026-11-04
* `serving` `networking` [flash-comm: Self-Synchronizing Collective Communication for LLM Decoding](http://arxiv.org/abs/2611.06634v1)
  > **TL;DR**: Proposes flash-comm, a communication library that fuses synchronization with data movement for LLM decoding. It introduces self-synchronizing transfers and a cost-guided protocol to eliminate separate barriers. Achieves a median 28.8% reduction in all-reduce latency and up to 6.8% lower time per output token.
* `training` `storage` `offline` [Chiron: Cache Management Empowered by LLM Intelligence for AI Workloads](http://arxiv.org/abs/2611.06179v1)
  > **TL;DR**: Addresses dynamic cache management for AI workloads with changing access patterns. Proposes Chiron, which uses an LLM advisor to asynchronously diagnose patterns and recommend policies, gated by a deterministic harness. Reduces job completion time by 14.3-41.2% over the best baseline.
* `serving` `offloading` `kernel` [Shallow Encoding Emits Deep Memories](http://arxiv.org/abs/2611.06084v1)
  > **TL;DR**: Addresses memory and compute inefficiency in serving hybrid language models with deep memories. Proposes SEED, which writes deep layer memories from shallower layers (reducing prefill layers by up to 63%) and compresses recurrent states. Increases throughput of Qwen3.8-Flash-Next by 1.2-1.4x.
* `MoE` `offloading` `serving` [vExpert: Virtualizing Expert Storage for Adaptive Load Balancing in Distributed MoE Inference](http://arxiv.org/abs/2611.06057v1)
  > **TL;DR**: Addresses dynamic load imbalance in distributed MoE model inference caused by static expert placement. Proposes vExpert, a system using virtualized expert storage and a runtime allocator to decouple expert placement from routing with a disaggregated memory manager. Achieves up to 1.2× end-to-end speedup.
* `serving` `kernel` [A Controlled Experimental Evaluation of Configuration and Cache Architecture in LLM Serving Engines](http://arxiv.org/abs/2611.05991v1)
  > **TL;DR**: Evaluates how configuration differences, especially prefill chunking and KV cache reuse granularity, impact LLM serving engine performance. Uses a controlled testbed to compare vLLM and SGLang. Matching a single configuration parameter reduced the capacity gap by 78% and highlighted a 2.4-6.4x tail-latency advantage for cache-aware scheduling.
* `training` `kernel` `networking` [CHARM+: Cross-Hardware Attention with Re-Merge Multistream Mechanism](http://arxiv.org/abs/2611.05906v1)
  > **TL;DR**: Proposes CHARM+, a distributed attention mechanism for long-sequence LLM training. It reorganizes communication into parallel, overlapping streams and decouples cross-hardware from intra-hardware communication to reduce synchronization overhead. Achieves up to 2.9x speedup in backward pass versus Ring-Attention on a dual-node NVLink architecture.

### 2026-11-03
* `serving` `kernel` [What Sets the Serving Speed of Looped Language Models? Measurements and Optimizations Graded by Exactness](http://arxiv.org/abs/2611.05150v1)
  > **TL;DR**: Investigates optimization strategies for serving looped language models. Introduces kernel fusion, prefix caching, and noise injection to reduce per-token overhead from many small kernels. Achieves up to 3.3x higher throughput while maintaining bitwise-identical results on test requests.
* `serving` `networking` `MoE` [Workload-Static Optical Circuit Switching For Scalable LLM Inference Decode](http://arxiv.org/abs/2611.05104v1)
  > **TL;DR**: Proposes workload-static optical circuit switching for LLM inference decode to reduce fine-grained collective latency. Circuits are configured per deployment, co-designed with parallelism and topology-aware schedules. In a 576-accelerator domain, it improves interactivity by 65% and energy efficiency by 119% over packet-switched fabrics.
* `kernel` `training` `hardware` [ForgeKernel: Self-Evolving Kernels Catching and Surpassing Experts and Agents](http://arxiv.org/abs/2611.04998v1)
  > **TL;DR**: Proposes a self-evolving kernel generation system that accumulates hardware-specific optimization knowledge across runs instead of starting from scratch. It distills architectural decisions into reusable mechanisms, enabling optimization across generations. Achieves a geometric-mean performance gain of 10% on NVIDIA GPUs.
* `training` `kernel` [TapeSAC: Automated, Pareto-Optimal Fine-Grained Memory Management for Large Model Training](http://arxiv.org/abs/2611.04897v1)
  > **TL;DR**: Automates selective activation checkpointing to optimize the memory-recomputation trade-off in LLM training. Records forward pass operations and replays only necessary producers during backward, with a planner selecting tensors to save. Achieves 13.9% faster training and 14% less memory usage on a 35B model versus hand-tuned policies.
* `offloading` `MoE` `serving` [Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests](http://arxiv.org/abs/2611.04794v1)
  > **TL;DR**: Addresses the inefficiency of expert prefetching for offloaded MoE inference. Proposes Bevy, an inference system that uses runahead execution and self-balancing request scheduling to overlap computation with targeted expert fetching. Achieves up to 3.46x higher decode throughput compared to llama.cpp.
* `serving` `sparse` `offloading` [LeanSparse: Memory-Efficient Serving for Native Sparse-Attention LLMs](http://arxiv.org/abs/2611.04671v1)
  > **TL;DR**: Proposes LeanSparse, a memory-efficient serving system for sparse-attention LLMs. It introduces layer-wise streaming of history during prefill and coarse-to-fine indexing during decode to reduce memory usage. Achieves 2.95x more concurrent requests and 2.14x higher decode throughput than HiSparse.
* `serving` `storage` `edge` [EvoCache: Accelerating Browser Large Language Model Delivery with Public Cache Anchors](http://arxiv.org/abs/2611.04638v1)
  > **TL;DR**: Addresses the high network cost of downloading similar, repackaged LLMs in browsers. Proposes EvoCache, a system that uses pre-stored public anchors to reconstruct specific publisher files, hiding the process from sites. Reduces network traffic by 78.9% and page-ready time by 64.2%.
* `training` `serving` `kernel` [LiquidCP: Decoupling Attention Tasks from Communication and Kernel Boundaries in Context Parallelism](http://arxiv.org/abs/2611.04401v1)
  > **TL;DR**: Improves context parallelism for LLM training and inference by decoupling attention computations from communication and kernel boundaries. Proposes MegaRing for prefill and MegaDCP for decode, using a unified task model and persistent GPU engine. Achieves geometric-mean core-attention speedups of 1.23x (training) and 1.35x (mixed batches).
* `serving` `offloading` `quantization` [Beyond Compression Ratio: High-Throughput KV Compression for Disaggregated LLM Serving](http://arxiv.org/abs/2611.04382v1)
  > **TL;DR**: Presents a high-throughput KV cache compression pipeline for disaggregated LLM serving. The design fuses transformation and quantization into a single kernel and replaces the lossless backend. Achieves up to 5.9x kernel speedup and reduces job completion time by up to 2.04x.
* `MoE` `kernel` `serving` [GC-MoE: Overlapping Expert-Parallel Token Dispatch with FP8/FP4 Grouped GEMM via CUDA Green Contexts](http://arxiv.org/abs/2611.04222v1)
  > **TL;DR**: Investigates how to improve the efficiency of Mixture-of-Experts (MoE) inference on GPUs. Proposes GC-MoE, a kernel design using CUDA Green Contexts to partition SMs for overlapping token dispatch and computation. Achieves a 1.188x average speedup for inference on 8 H20 GPUs over a baseline.
* `agent` `serving` [When the Consumer Is an Agent: Execution-Grounded Service-Level Agreements](http://arxiv.org/abs/2611.04182v1)
  > **TL;DR**: Proposes execution-grounded service-level agreements for LLM agents consuming services. Uses an independent control plane to observe service-state predicates against deadlines for completion verification. Evaluation shows governance ensures accepted completions are consistent with service state, resolving discrepancies in agent self-assessment.
* `serving` `quantization` `kernel` [LoopKV: Loop-Aware KV Cache Compression for Serving Looped Transformers](http://arxiv.org/abs/2611.04137v1)
  > **TL;DR**: Presents LoopKV, a system for compressing the KV cache of looped transformers like Ouro. It uses an offline profiler to assign 4-bit, 2-bit, or shared storage per (loop, layer) cell and a fused kernel for efficient decoding. For Ouro-1.4B, it reduces KV memory by 35% and achieves 1.7-2.2x higher goodput compared to uniform 4-bit quantization.
* `agent` `GUI` `serving` [The Agent Board: Kanban for Machines; Durable Coordination for Agents That Outlive the Conversation](http://arxiv.org/abs/2611.04100v1)
  > **TL;DR**: Proposes The Agent Board, a durable coordination substrate for persistent, multi-agent LLM systems that outlive single conversations. Uses a shared table for task posting/waiting and a system agent (Board Keeper) for event handling. Achieves flat wait cost vs. naive polling's 165-fold increase, with 3.6% missed wake rate for prose matching.
* `agent` `serving` `offloading` [ToolSched: Resource-Efficient Tool Scheduling for Shared-Host LLM Agents](http://arxiv.org/abs/2611.05269v1)
  > **TL;DR**: Addresses resource contention for multiple LLM agents on a shared host. Proposes ToolSched, an MCP server that uses resource-demand hints and a scheduling algorithm to stagger shell commands. Improves resource utilization by 148.4% and command throughput by 29.4%.
* `edge` `serving` `offloading` [UMLoad: Fast On-Demand Model Loading on Unified Memory Architecture](http://arxiv.org/abs/2611.04253v1)
  > **TL;DR**: Proposes UMLoad, a system-level accelerator for on-demand model loading on unified memory architectures. It decouples logical from physical allocations and uses on-demand reconstruction with GPU-assisted page zeroing. Reduces average model loading time by 36.6%-71.9% and mean TTFT by 51.3%-59.3%.

### 2026-11-02
* `serving` `kernel` [ROCm InferaSim: Cut LLM Serving Trial Costs and Deploy the Best Configuration](http://arxiv.org/abs/2611.04032v1)
  > **TL;DR**: Proposes ROCm InferaSim, a tool to predict LLM serving performance by benchmarking a few kernel combinations (anchors) and scaling the results analytically. It reduces the GPU-hours needed for configuration tuning from thousands to single digits, achieving median error of 8.1% for token latency predictions.
* `serving` `quantization` `RL` [EpiLoRA: Fusing Many LoRA Adapters into Low-Precision GEMMs for Serving and RL](http://arxiv.org/abs/2611.03899v1)
  > **TL;DR**: Addresses the latency overhead of running multiple LoRA adapters alongside low-precision base models during inference. Proposes EpiLoRA, a plugin that fuses adapter operations into the GEMM epilogue in vLLM. Achieves up to 24% lower time per token for single-adapter decoding and enables FP8 RL training of a 27B model on a single GPU.
* `serving` `hardware` `networking` [Introducing Cluster Efficiency to LLM Serving: Pooling Economical Accelerators over Fast Interconnects](http://arxiv.org/abs/2611.02975v1)
  > **TL;DR**: Addresses the cost-efficiency of long-context LLM serving by pooling economical accelerators. Proposes a system combining fast interconnects, pipelined ring transfers, and communication-computation overlap on the Tenstorrent Galaxy cluster. Achieves 1.07-2.24x more tokens per dollar compared to a high-end GPU server.
* `serving` `RL` [Dispatch Control for Priority-Based, Multi-Tenant Workflows under Multi-Resource External Rate Limits](http://arxiv.org/abs/2611.02926v1)
  > **TL;DR**: Addresses unfair resource allocation when orchestrating LLM API calls under external rate limits. Proposes Backpressure, an admission gate that atomically checks call costs against shared state to enforce fairness. Raises fairness metric from 0.60 to 0.89 and cuts high-priority tail latency by 8x.
* `quantization` `edge` [Local Zero-Shot Latency Prediction for Low-End GPUs](http://arxiv.org/abs/2611.02811v1)
  > **TL;DR**: Presents a zero-shot latency prediction method for ML models on consumer GPUs. By selectively modifying local host GPU parameters to mimic target device performance, it avoids expensive trace collection. Achieves a 14.21% MAPE, a 43.6% reduction in relative error compared to baselines.
* `RL` `training` `kernel` [Rose: Efficient Embodied RL through Graph Optimization and GPU Compute Resource Control](http://arxiv.org/abs/2611.02705v1)
  > **TL;DR**: Addresses inefficiency in embodied RL training from underutilized GPU cycles. Proposes Rose, a runtime system using graph optimization to overlap work and a resource manager to control SM contention via MPS. Achieves 1.20-1.92x training throughput improvement.
* `RAG` `storage` [OctEx: Billion-Scale Vector Search by Precomputed Lattice Neighbor Lists on GPUs](http://arxiv.org/abs/2611.02556v1)
  > **TL;DR**: Addresses the latency bottleneck in billion-scale vector search for RAG. Proposes OctEx, a GPU-based system using precomputed lattice neighbor lists to replace chained graph traversal with parallel reads. Achieves up to 46.4x higher throughput than CAGRA at 0.95 recall.
* `serving` `agent` [When Cache Pressure Becomes a Trap: Metastability in Agent Serving](http://arxiv.org/abs/2611.02543v1)
  > **TL;DR**: Identifies metastable failure in LLM agent serving caused by cache pressure and prefix reuse disruption. Proposes Basin, a system with priority-based admission control, context reservation, and cache extension. Achieves 1.20-1.70x higher goodput than Continuum on H200 deployments after surges.

### 2026-11-01
* `serving` `RAG` [Fairway: Load-Aware KV Cache Reuse for LLM Prefill Scheduling](http://arxiv.org/abs/2611.02082v1)
  > **TL;DR**: Investigates how to schedule LLM prefill with varying KV cache reuse to balance TTFT fairness and efficiency. Proposes Fairway, a dual-lane scheduler that adaptively prioritizes reuse vs. fairness. Reduces p99 TTFT by up to 8.6x over reuse-first scheduling while maintaining median performance.
* `training` `kernel` [ReWY: Faster Gradient Computation for Delta-Rule Attention Family](http://arxiv.org/abs/2611.01940v1)
  > **TL;DR**: Presents ReWY, an algebraic reformulation of delta-rule linear attention backward passes to reduce computational overhead. The method replaces auxiliary adjoint calculations with a triangular residual system and optimized matrix contractions. Achieves 1.15-1.81x geometric-mean backward speedup on NVIDIA GPUs.
* `kernel` `hardware` `training` [Ascend-SpMM: Accelerating Sparse Matrix-Dense Matrix Multiplication on Ascend NPUs](http://arxiv.org/abs/2611.01936v1)
  > **TL;DR**: Presents Ascend-SpMM, a framework optimizing Sparse Matrix-Dense Matrix Multiplication for Ascend NPUs. Uses a memory-centric cost model and conflict-bounded mapping to leverage Cube/Vector architecture. Achieves a geometric-mean speedup of 12.70-20.55x over NPU baselines.
* `inference` `edge` `networking` [A Compute Center Anyone Can Join: A Peer-to-Peer System for AI Inference](http://arxiv.org/abs/2611.01865v1)
  > **TL;DR**: Proposes a peer-to-peer protocol, Open Inference Market, to enable distributed AI inference using idle GPUs. It uses an economic mechanism with random audits and 'earnings as collateral' to deter cheating. Analysis shows ~0.3 audits per worker per day can make cheating unprofitable.
* `serving` `MoE` `offloading` [Apto: Self-Adaptive CPU-GPU Hybrid MoE Inference on Shared PCs](http://arxiv.org/abs/2611.01859v1)
  > **TL;DR**: Presents Apto, a self-adaptive CPU-GPU hybrid inference system for MoE models on shared PCs. It uses a dynamic dual-ended queue for expert scheduling and cancellable tail racing to mitigate stragglers. Achieves up to 5.97x and 3.45x speedup in prefill/decode under CPU contention.
* `serving` `offloading` `kernel` [CacheWeave: Learning to Recompute for Efficient Position-Independent KV Caching](http://arxiv.org/abs/2611.01735v1)
  > **TL;DR**: Investigates how to maintain accuracy while using position-independent KV caching to accelerate LLM prefill. Proposes CacheWeave, which trains a model-native block selector to identify tokens for recomputation, balancing accuracy and latency. Achieves up to 16.1x lower TTFT versus full prefill with only 1.6% mean accuracy loss.
* `serving` `offloading` `agentic` [DIMWIT: Directly Invoking Models Without Intensive Tuning](http://arxiv.org/abs/2611.01463v1)
  > **TL;DR**: Investigates using pre-trained models instead of custom policies for resource management decisions. Proposes DIMWIT, which directly queries an LLM with system state to make autoscaling and DRAM sizing choices. A small decision model reduces DRAM usage by up to 27.5% while maintaining 95% of baseline performance.
* `serving` `agent` `offloading` [Serving Agentic Robot Fleets: Workload Characterization, KV-Cache Thrashing, and Admission Control](http://arxiv.org/abs/2611.01404v1)
  > **TL;DR**: Investigates how to serve a fleet of agentic robots coupled with long-context LLMs and real-time action models. Characterizes workload properties and proposes admission control to manage KV-cache thrashing. An episode cap restores throughput from 1.30 to 5.55 episodes/min.
* `offloading` `kernel` `serving` [Layer-wise CPU-GPU Scheduling for LLM Inference on Memory-Limited Consumer GPUs](http://arxiv.org/abs/2611.01393v1)
  > **TL;DR**: Addresses high latency from CPU-GPU weight transfers during LLM inference on memory-limited GPUs. Proposes a layer-wise scheduling algorithm that overlaps CPU computation with asynchronous weight prefetching. Accelerates OPT-30B inference by 3.5x over HuggingFace Accelerate.
* `serving` `quantization` [Token-as-a-Utility: A Model-Agnostic Architecture for Metering and Provisioning AI Inference Services](http://arxiv.org/abs/2611.01371v1)
  > **TL;DR**: Proposes Token-as-a-Utility, a model-agnostic architecture for metering and provisioning LLM inference services based on actual resource demand. Introduces Reference Inference Units (RIUs) for cost-reflective accounting and occupancy-indexed ratings. Reduces tenant mispricing from 7.36x to 1.06x compared to flat token counting.

### 2026-10-30
* `hardware` `serving` `kernel` [Matching Workloads to Blackwell: Power-Resolved Benchmarking of NVIDIA B200 and B300 across HPC and AI Workloads](http://arxiv.org/abs/2610.41919v1)
  > **TL;DR**: Evaluates the performance of Blackwell GPUs for AI workloads, isolating per-kernel costs. Benchmarks LLM inference (Llama-70B) and other tasks, finding B300 trails by 24-27% on LLM throughput despite similar power draw. Attributes differences to kernel-level performance and software stack.
* `quantization` `offloading` `serving` [Where KV-Cache Error Lives in Looped Language Models: A Diagnostic Study of Ouro and Huginn](http://arxiv.org/abs/2610.41825v1)
  > **TL;DR**: Diagnoses the impact of quantization errors in the KV-cache of looped LLMs on next-token distributions. Proposes a cell-level allocator based on error analysis to minimize one-step KL divergence. Achieves comparable task accuracy with 25-48% of the BF16 KV-cache bytes.
* `training` `kernel` [MemX: Memory-Aware Automatic Parallelism for Cross-Vendor Heterogeneous GPU Training](http://arxiv.org/abs/2610.41525v1)
  > **TL;DR**: Proposes MemX, a memory-aware system for automatic parallelism in cross-vendor heterogeneous GPU training. It jointly optimizes iteration time and memory usage via a novel profiler, predictor, and search algorithm. Achieves a 12.17% MAPE in performance prediction and finds top configurations 55,000x faster than profiling.
* `serving` `agent` `offloading` [HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads](http://arxiv.org/abs/2610.41508v1)
  > **TL;DR**: Addresses inefficient prefix caching for hybrid LLMs in agentic workloads. Proposes HiState, a hierarchical cache that offloads recurrent checkpoints to SSD while prioritizing KV entries in memory. Achieves up to 5.73x speedup in p99 TTFT.
* `serving` `networking` [ARK: Avoiding Routing Collisions for KV Cache Transfer in Disaggregated LLM Inference](http://arxiv.org/abs/2610.41160v1)
  > **TL;DR**: Addresses network congestion from KV-cache transfers in disaggregated LLM inference. Proposes ARK, a distributed path reservation mechanism that coordinates senders to avoid hash collisions and balance traffic. Reduces P95 flow completion time by up to 34.0%.

### 2026-10-29
* `serving` `kernel` [PhOSv1: Efficient Scaling of Model Sleeping on a Single Server for Autoscaling with GPU-Context Deduplication](http://arxiv.org/abs/2610.39999v1)
  > **TL;DR**: Addresses the GPU memory bloat from model sleeping for autoscaling. Proposes PhOSv1, which uses API remoting to deduplicate CUDA driver context and kernel binaries across sleeping engines. Reduces GPU memory footprint by up to 2x while maintaining vLLM's scale-up speed.
* `RL` `agentic` [Sandman: Building and Operating Sandboxes for Agentic Reinforcement Learning on Shared Kubernetes](http://arxiv.org/abs/2610.39711v1)
  > **TL;DR**: Presents Sandman, a sandbox service for agentic RL tool execution on Kubernetes. Designs pods with a daemon to manage bursts of task environments that persist across calls. Successfully held 11,858 concurrent sandboxes and created 3.1 million for SWE-bench training.
* `training` `quantization` `multi-modal` [Dobb: Shard-Local Preconditioning in Block-Diagonal Eigenbases](http://arxiv.org/abs/2610.39412v1)
  > **TL;DR**: Proposes Dobb, a communication-efficient matrix-aware optimizer for distributed training. It uses shard-local block-diagonal preconditioning to approximate second moments, avoiding all-to-all communication. Reduces optimizer step time from 124.1 ms to 9.2 ms on 32 GPUs while achieving lower validation loss.
* `hardware` `serving` `kernel` [Learning to Formulate: Agentic Hardware-Software Co-Design of AI Infrastructure through Progressive Optimization and Verification](http://arxiv.org/abs/2610.39380v1)
  > **TL;DR**: Proposes Formulaic, an agentic co-design flow to optimize AI infrastructure by jointly formulating chip and software constraints. Uses LLM agents to iteratively refine computation graphs into hardware-aware templates. Achieves 1.075x latency reduction for Qwen3-8B layers on NVIDIA GB10 vs. SGLang.
* `hardware` `training` `serving` [When Does Heterogeneity Pay Off? Understanding GPU-WSE System Complementarity](http://arxiv.org/abs/2610.39222v1)
  > **TL;DR**: Investigates when heterogeneous systems combining GPUs and WSEs yield performance gains versus bottlenecks. Proposes a hierarchical benchmarking methodology and an analytical model to characterize architectural complementarity. Identifies conditions where heterogeneity provides system-level performance improvements.
* `serving` `MoE` `offloading` [PDScope: Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference](http://arxiv.org/abs/2610.39216v1)
  > **TL;DR**: Addresses the prefill-decode scheduling conflict in memory-bound MoE model inference. Proposes PDScope, a phase-aware system that predicts expert activations, adapts GPU/CPU loading policies per phase, and uses static graphs for I/O pipelines. Achieves 2.1-10.3x higher throughput vs. baselines.
* `serving` `offloading` [PhOSv1: Efficient Scaling of Model Sleeping on a Single Server for Autoscaling with GPU-Context Deduplication](http://arxiv.org/abs/2610.39999v1)
  > **TL;DR**: Addresses the GPU memory overhead of keeping multiple models asleep for autoscaling. Proposes PhOSv1, which deduplicates GPU context across sleeping engines via API remoting to a central daemon. Reduces GPU memory footprint while maintaining fast scale-up, improving multi-model serving performance.

### 2026-10-28
* `training` `networking` [MCCL: Training Pytorch models across a fleet of Macs at Skywalker Sound](http://arxiv.org/abs/2610.39029v1)
  > **TL;DR**: Presents MCCL, a new distributed MPS backend for PyTorch to enable multi-node training on Mac fleets. Enables high-performance collective operations over Ethernet via a custom Metal backend. Achieves 95.9% parallel efficiency scaling a 113.5M-parameter ViT across 24 nodes.
* `serving` `offloading` `storage` [FlatCake: A Flat KVCache Storage Architecture for LLM Serving](http://arxiv.org/abs/2610.38355v1)
  > **TL;DR**: Proposes FlatCake, a flat KV cache storage architecture that treats DRAM and SSD as peer media in a unified address space to eliminate read amplification from tiered caching. It places blocks directly on the target medium in session-contiguous order. Reduces mean TTFT by up to 2.4x and eliminates 6.7x read amplification compared to baseline.
* `training` `networking` `kernel` [The Endgame of FSDP Communication: Layout-Aware Collectives on Copy Engines, RDMA, and NVSwitch](http://arxiv.org/abs/2610.38228v1)
  > **TL;DR**: Addresses communication overheads in Fully Sharded Data Parallel (FSDP) training. Proposes TIDE, zero-copy collectives using NVSwitch multicast and RDMA to eliminate layout conversion and reduce kernel interference. On 64 GPUs, reduces step time by up to 27.1% and cuts reduce-scatter SM time by 12.5-14.5x.
* `serving` `multi-modal` `offloading` [GearUp: DAG-aware Acceleration for Serverless Inference Serving via Slack-guided Pre-loading](http://arxiv.org/abs/2610.38196v1)
  > **TL;DR**: Reduces critical path latency for serverless ML DAG inference by pre-loading model weights and CUDA kernels during DAG slack time. GearUp profiles node loading stages and schedules them behind upstream execution, reusing instances. Reduces median end-to-end latency by up to 75.9% and integrated GPU memory by 83.9% vs eager pre-loading.

### 2026-10-27
* `serving` `kernel` [Request-Adaptive Execution for Efficient Hybrid LLM Inference](http://arxiv.org/abs/2610.37432v1)
  > **TL;DR**: Proposes Morph, a serving system enabling request-adaptive hybrid LLM inference. Co-designs model architecture (paired Attention/SSM layers with gating) and runtime (selective batching, hybrid-aware caching) for per-request layer selection. Achieves 3.87x higher serving throughput over static hybrid baselines.
* `serving` `agent` `offloading` [TAO: Tool-Aware Joint Scheduling for LLM-Based Agentic Serving](http://arxiv.org/abs/2610.37230v1)
  > **TL;DR**: Addresses resource wastage and suboptimal scheduling in LLM-based agentic serving by proposing TAO, a joint scheduling framework that considers tool readiness, cache credit, and token footprint. Achieves up to 36.3% reduction in mean time to first token compared to SOTA baselines.
* `kernel` `training` `serving` [PipeLink: Contract-Guided Linking of GPU Kernel Components](http://arxiv.org/abs/2610.37200v1)
  > **TL;DR**: Presents PipeLink, a contract-guided linker for composing GPU kernel components while managing shared SM resources. The system allows separate compilation and linking of components like loaders and epilogues, enabling new compositions. A linked GEMM+SwiGLU kernel runs 1.2x faster on Blackwell than a cuBLAS baseline.
* `training` `serving` `RL` [InfraDev: Can Coding Agents Develop AI Infrastructure, and How Can We Tell?](http://arxiv.org/abs/2610.36589v1)
  > **TL;DR**: Proposes InfraDev, a benchmark to evaluate coding agents on real-world AI infrastructure tasks from pull requests to frameworks like Megatron-LM and vLLM. Introduces hidden probes and a shared execution environment. The best model resolves only 38.9% of tasks, and hidden probes catch 32% of faulty submissions that pass official tests.
* `kernel` `training` [JustGoal: With Only a Goal, the AI Baseline Is Above the Expert Kernels](http://arxiv.org/abs/2610.36434v1)
  > **TL;DR**: Investigates if specialized domain knowledge is necessary for developing high-performance LLM GPU kernels. Proposes JustGoal, a baseline where a general-purpose agent builds an optimization workflow using only the objective and constraints. Outperforms open-source libraries on 8/10 operators with up to 2.34x speedup.

### 2026-10-26
* `video` `offloading` `storage` [WorldPager: Zero-Stall Tiered Memory for Long-Horizon World Models on a Single Consumer GPU](http://arxiv.org/abs/2610.35529v1)
  > **TL;DR**: Addresses the GPU memory capacity bottleneck for long-horizon interactive video generation world models. Proposes WorldPager, a zero-stall tiered memory system that offloads and prefetches KV cache across GPU, DRAM, and NVMe. Generates 37.5 minutes of video continuously with constant host memory.
* `serving` `RAG` `networking` [Governing Enterprise AI Traffic at Scale: Design and Operation of a Policy-Driven, Multi-Vendor LLM Gateway on Envoy](http://arxiv.org/abs/2610.35509v1)
  > **TL;DR**: Presents the design of Cosmos LLM Gateway, a policy-driven system for managing multi-vendor LLM API consumption. It separates I/O-bound control from in-proxy processing (e.g., token metering, caching) to minimize latency. The system handles 200B+ tokens/day with a median added overhead of 4 ms.
* `kernel` `serving` [One Megakernel is Not Enough: Predicting Where to Cut for Streaming Inference](http://arxiv.org/abs/2610.35336v1)
  > **TL;DR**: Investigates the optimal number and placement of megakernels for streaming LLM inference. Proposes a framework to predictively select megakernel compositions from profiles, avoiding monolithic designs. In an NH-TTS model, a three-megakernel design improves throughput by 28% and reduces latency by 21.4% compared to a single megakernel.
* `serving` `networking` [Context Is Not Free: Carbon-Aware LLM Routing for Multi-Turn LLM Web Services across Geo-Distributed Data Centers](http://arxiv.org/abs/2610.35230v1)
  > **TL;DR**: Addresses the carbon cost of multi-turn LLM conversations served across geo-distributed data centers. Proposes CarbonRouter, a framework that uses a cache-aware carbon cost model and a lightweight gate to route queries, minimizing emissions. Reduces CO2 by 16.1% on average versus a state-of-the-art baseline.
* `kernel` `serving` [Waypoint: Analytically Modeling GEMM for CPUs](http://arxiv.org/abs/2610.34914v1)
  > **TL;DR**: Presents Waypoint, an analytical model to automatically find the optimal tiling configuration for GEMM operations on CPUs. The model estimates performance by capturing hardware effects like memory hierarchy and ILP, enabling an automated search. Achieves 1.36-1.98x speedup in CPU-based LLM inference.
* `kernel` `hardware` [When and Why to Use TMA: A Workload-Grounded Characterization of Tensor Memory Acceleration on NVIDIA Hopper GPUs](http://arxiv.org/abs/2610.34907v1)
  > **TL;DR**: Characterizes NVIDIA's Tensor Memory Accelerator (TMA) to guide kernel developers on when to use it versus alternatives like cp.async or DSM. Uses microbenchmarks on H100 GPUs to analyze transfer size, multicast scaling, and KV cache access patterns. Identifies crossover points where TMA outperforms other methods, with speedups dependent on operand size and cluster configuration.
* `serving` [HiLO: Towards Product-Level Graceful Degradation with a Quality-Aware, Load-Aware Control Framework](http://arxiv.org/abs/2610.34844v1)
  > **TL;DR**: Presents HiLO, a product-level graceful degradation framework for LLM serving under overload. It uses a pre-validated product state lattice for deterministic control across services. Deployment in Bing bounds the relevance metric drop to under 0.5 points even under 2x baseline peak load.

### 2026-10-25
* `multi-modal` `storage` `kernel` [Cross-Modal Data Co-Locality for Heterogeneous Storage Systems](http://arxiv.org/abs/2610.34595v1)
  > **TL;DR**: Addresses performance degradation of multi-modal queries in vector stores due to poor cross-modal data locality. Proposes Coloc, a storage-management layer that optimizes data layout for co-accessed vectors using a Cross-Modal Access Graph and a migration manager. Reduces query latency by 48% for multimodal ANN search while moving 5.9x less data during workload shifts.
* `agentic` `GUI` [NovaFabric: A Black-Box Recorder for AI Agents with Sealed, Replayable, Diffable and Auditable Runs](http://arxiv.org/abs/2610.34594v1)
  > **TL;DR**: Presents NovaFabric, a system for recording, sealing, and replaying the complex execution traces of AI agents. It introduces a file-based capsule format and tooling for fail-closed replay, auditing, and dashboard visualization. The system handles over 150 top-level commands.
* `serving` `MoE` `kernel` [Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length](http://arxiv.org/abs/2610.34440v1)
  > **TL;DR**: Proposes a deduplication technique for speculative decoding on MoE models that reads each expert once per pass instead of per token. Derives analytical model for speedup and optimal draft length based on kernel bandwidth. On modified llama.cpp, achieves prediction of optimal draft length within one token in 10 of 12 configurations.
* `serving` `offloading` `quantization` [Prefix Keys and Values Matter Late: RIPE Caching for Self-Speculative Decoding in Looped Language Models](http://arxiv.org/abs/2610.34436v1)
  > **TL;DR**: Proposes RIPE, a KV cache management strategy for looped language models that selectively stores the deepest cache plane plus a window of recent positions. Reduces cache memory to 11.9% for a 1024-token context while achieving a 2.58x self-speculative decoding speedup.
* `RL` `training` `kernel` [ScaleRLT: Exact Log-Probabilities and Fast Deferred Rollouts for Reinforcement Learning on Looped Transformers](http://arxiv.org/abs/2610.34427v1)
  > **TL;DR**: Proposes ScaleRLT, a system for efficient reinforcement learning on looped transformers by using deferred rollouts for speed and a hybrid log-probability computation for bitwise reproducibility. Achieves a 1.47-1.56x rollout throughput increase and maintains training loss accuracy to within 3.1×10^-4 of a float64 reference.
* `serving` [InferScale: Kubernetes-Native Predictive Autoscaling for SLO-Aware AI Inference](http://arxiv.org/abs/2610.34006v1)
  > **TL;DR**: Presents InferScale, a Kubernetes-native autoscaler for AI inference that uses demand prediction and SLO-state control to mitigate slow pod startup times. It improves SLO compliance from 47.8% to 65.3% on a ResNet-50 workload with a 21-second cold start.

### 2026-10-24
* `agentic` `GUI` [Ring-0 by Default: Agents as Operating Systems (AaOS)](http://arxiv.org/abs/2610.33753v1)
  > **TL;DR**: Analyzes LLM agents as de facto operating systems (AaOS) lacking security protections. Maps 116 OS mechanisms to agent components, finding 65 missing, mainly security controls. Tests reveal vulnerabilities in CLI tools, such as bypassing checks and forging transcripts, highlighting weak privilege separation.
* `hardware` `kernel` `serving` [Operating System Support for Accelerators as First-Class Compute Elements in Heterogeneous Systems](http://arxiv.org/abs/2610.33380v1)
  > **TL;DR**: Investigates high software overheads when using hardware accelerators as peripheral devices. Proposes MEERKAT, an FPGA framework with virtual-memory-aware communication, lightweight invocation, and an HA-aware scheduler. Achieves up to 260x faster communication and 2-6x wall-clock time improvement.

### 2026-10-22
* `serving` `edge` `quantization` [Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon](http://arxiv.org/abs/2610.31479v1)
  > **TL;DR**: Evaluates the portability of LLM inference optimizations from NVIDIA GPUs to Apple Silicon for local serving. Analyzes KV-cache pruning, speculative decoding, kernel ports, and quantization on four Apple machines. Finds KV-cache pruning can yield up to 1.75x throughput gain on Apple but degrades performance on desktop NVIDIA GPUs.
* `MoE` `serving` `networking` [Low-Latency MoE Inference in Space Data Centers: A Wireless-Power-Transfer Perspective](http://arxiv.org/abs/2610.30923v1)
  > **TL;DR**: Addresses power supply-demand mismatch for MoE LLM inference in satellite-based data centers. Proposes SpaceWPT, a framework using inter-satellite wireless power transfer to redistribute solar energy, optimized via a two-sided water-filling strategy. Achieves up to 29.25% lower inference latency.
* `kernel` `storage` `serving` [uGDS: A User-Space Development Kit for High-Performance GPU Direct Storage](http://arxiv.org/abs/2610.30868v1)
  > **TL;DR**: Presents uGDS, a user-space GPU Direct Storage library that reduces I/O overhead by moving NVMe command management to user space. Enables PCIe P2P DMA with workload-aware scheduling. Achieves up to 30.69x higher batch-write bandwidth and reduces LLM time-to-first-token by 62.7% in LMCache.
* `agentic` `edge` `serving` [Know When to Escalate: Critic-Guided Adaptive Execution for Cloud-Local Embodied Agents](http://arxiv.org/abs/2610.30587v1)
  > **TL;DR**: Proposes CARE, a framework for embodied agents to dynamically escalate control from a local model to a stronger cloud model based on execution reliability, using a lightweight critic model. Reduces median time-between-action latency by 28.8-82.6% while matching cloud-only performance.
* `serving` `kernel` `quantization` [Repair Changes Which Layers to Remove: Exact Optima for Depth Pruning of Language Models](http://arxiv.org/abs/2610.30552v1)
  > **TL;DR**: Examines how to optimally select layers for depth pruning in LLMs. Proposes a greedy search method guided by a second-order score that accounts for post-pruning linear repair. The method reduces perplexity by 20-66% compared to a baseline, tested on models up to 27B parameters.
* `serving` `offloading` `agent` [SARIA: Persistence-Aware KV Caching with Coordinated DRAM--SSD Reload for LLM Agents](http://arxiv.org/abs/2610.31169v1)
  > **TL;DR**: Addresses SSD endurance and bandwidth limitations for KV caching in multi-turn LLM agents. Proposes SARIA, a system that selectively persists reusable KV blocks to SSD and coordinates DRAM-SSD transfers to accelerate reload. Reduces SSD writes by 57.1-58.9% and TTFT by 42.3-79.7% over baselines.

### 2026-10-20
* `serving` `kernel` `offloading` [Weight Placement Is Not Enough: Synchronization in Multi-Node CPU Decoding of Ternary LLMs](http://arxiv.org/abs/2610.28620v1)
  > **TL;DR**: Investigates synchronization overhead in multi-node CPU decoding of ternary LLMs. Proposes a Megatron-style column splitting strategy to reduce thread wait times at barriers. Achieves 1.5-2.1x faster decoding than ik_llama.cpp with lower energy per token.
* `serving` `kernel` [The Token-Energy Law of LLM Decode: Active Bytes and Realized Time Account for Joules per Token](http://arxiv.org/abs/2610.28576v1)
  > **TL;DR**: Models GPU energy consumption per output token during LLM decoding. Proposes the Token-Energy Law, a linear model based on active bytes (shared weights, KV cache) and realized decode time. On Hopper/Blackwell GPUs, model estimates differ from measurements by at most 3.73%.
* `serving` `quantization` `kernel` [BitMTP: When Multi-Token Prediction Meets Low-Bit Large Language Models](http://arxiv.org/abs/2610.28500v1)
  > **TL;DR**: Presents BitMTP, a system for accelerating ultra-low-bit quantized LLM inference by integrating multi-token prediction directly into the model. Combines specialized quantization execution, CUDA Graph replay, and a hybrid decoding strategy to reduce sequential steps. Achieves 2.0x-3.3x throughput improvements on various GPUs while maintaining task quality.
* `kernel` `video` `sparse` [KPage: Cross-Block Page Compaction for Hardware-Efficient Sparse Attention](http://arxiv.org/abs/2610.28096v1)
  > **TL;DR**: Presents KPage, a hardware-efficient sparse attention kernel that compacts and packs K/V pages across block boundaries during loading for video Transformers. Achieves a geometric mean speedup of 1.77x in forward passes over NVIDIA Block-Sparse Attention on partially occupied 3D layouts.

### 2026-10-19
* `training` `networking` [GeoTrain: Energy-Aware Automatic Parallelism for Foundation Model Training on Heterogeneous Geo-Distributed Resources](http://arxiv.org/abs/2610.26178v1)
  > **TL;DR**: Proposes GeoTrain, an automatic parallelism system that jointly optimizes performance and energy for training on heterogeneous geo-distributed GPUs. It uses a memetic algorithm to select GPUs and configure pipelines under compute, memory, and network constraints. Reduces iteration time by up to 61.4% and energy by 11.7% over SOTA.
* `serving` `edge` `networking` [CEMA-Router: Infrastructure-Aware Batch Routing for LLM Inference in Cloud-Edge Systems](http://arxiv.org/abs/2610.26171v1)
  > **TL;DR**: Addresses optimal batch routing for LLM inference across heterogeneous cloud-edge resources. Proposes CEMA-Router, a memetic algorithm that minimizes quality loss, cost, energy, and completion time. Reduces a weighted objective by up to 86% and energy consumption by up to 33% compared to SOTA.

### 2026-10-18
* `multi-modal` `serving` `offloading` [StreamAhead: Real-Time Streaming Video Question Answering via Adaptive Precomputation](http://arxiv.org/abs/2610.25551v1)
  > **TL;DR**: Addresses high latency in real-time streaming video question answering. Proposes StreamAhead, a system that adaptively precomputes segment representations (features to KV caches) and schedules computation across CPUs/GPUs to overlap with query execution. Achieves up to 10.4x lower time-to-first-token (TTFT) while sustaining 30 FPS.
* `serving` `quantization` `offloading` [ATEST: Adaptive Resource-Aware Test-Time Scaling for LLM Inference](http://arxiv.org/abs/2610.25519v1)
  > **TL;DR**: Addresses inefficient fixed sampling budgets in LLM test-time scaling by proposing ATEST, a framework that dynamically adjusts the sampling budget based on query difficulty and real-time GPU energy costs. Achieves 60.0% accuracy on GSM8K under high load without deferrals, compared to 44.0% for a calibrated baseline, while maintaining an energy budget.
* `training` `networking` `MoE` [An Information-Geometric Framework for OCS-Reconfigurable Interconnect Topology in Large-Scale AI Clusters](http://arxiv.org/abs/2610.25173v1)
  > **TL;DR**: Presents an information-geometric framework for optimizing Optical Circuit Switch (OCS) topologies in AI clusters. Uses a proximal-gradient algorithm to reconfigure interconnects based on traffic. Achieves linear convergence and bounded regret, validated on pipeline, data, and MoE workloads.
* `training` `scheduling` [Ineffective Occupancy in Heterogeneous GPU Clusters: Prediction, Contribution Analysis, and Readiness-Aware Scheduling](http://arxiv.org/abs/2610.25066v1)
  > **TL;DR**: Addresses resource waste from 'ineffective occupancy' in GPU clusters, where jobs hold GPUs but are not ready to run. Proposes Readiness-Aware Scheduling (RAS), a predictor-based admission reordering. Reduces ineffective-occupancy ratio from 43.64% to 27.15%.
* `training` `offloading` `storage` [PlaneZip: Lossless Bit-Plane Compression of Training Activations Offloaded over PCIe](http://arxiv.org/abs/2610.25033v1)
  > **TL;DR**: Proposes PlaneZip, a lossless bit-plane compression method for GPU training activations offloaded over PCIe to reduce rematerialization cost. The system integrates a lightweight codec on the copy path and a planner that budgets for compressed transfers. Cuts rematerialization overhead by up to 73% compared to a baseline.
* `serving` `kernel` `offloading` [Conjugate Compilation: Self-Improving Agentic Co-Compilation for Speculative Decoding](http://arxiv.org/abs/2610.25012v1)
  > **TL;DR**: Improves speculative decoding for LLM serving by jointly optimizing draft and target models via cross-model compilation. Introduces conjugate compilation with interleaved operand layouts and an LLM-driven agentic search for optimization plans. Achieves a geometric-mean speedup of 1.37x over conventional execution on single-GPU setups.
* `agent` `serving` `storage` [AgentLens: Framework-Aware Characterization and Resource Control for Heterogeneous LLM Agents](http://arxiv.org/abs/2610.25231v1)
  > **TL;DR**: Addresses the problem of uncontrolled resource usage by co-located LLM agents. Proposes AgentLens, a framework-aware controller that combines offline fingerprinting and online signals to manage memory via cgroup v2. Reduces P95 allocation latency by 2.1-2.6x compared to static allocation.
* `serving` `offloading` [gKSM: GPU Memory Deduplication at Driver Layer for Serverless LLM Inference](http://arxiv.org/abs/2610.25219v1)
  > **TL;DR**: Proposes gKSM, a GPU memory deduplication framework for serverless LLM inference. It uses CPU-GPU collaborative hashing, zero-copy weight deduplication, and a cross-privilege page fault handler to eliminate duplicate data. Reduces GPU memory usage by 59.8% and improves aggregate throughput by 2.15x.
* `serving` `multi-modal` `offloading` [Visual Cache Reuse for Efficient Multimodal Inference](http://arxiv.org/abs/2610.25136v1)
  > **TL;DR**: Addresses high prefill latency in vision-language model inference from long visual token sequences. Proposes VisMemo, which enables approximate KV cache reuse via an entropy-aware algorithm and differentiated management across GPU/CPU/SSD. Increases cache hit rate from 27.78% to 61.45% and reduces prefill latency by up to 48.3%.

### 2026-10-17
* `serving` `offloading` `kernel` [TideKV: Delayed KV Eviction via Layer-Wise Chunked Prefill for Memory-Efficient Long-Context LLM Inference](http://arxiv.org/abs/2610.24499v1)
  > **TL;DR**: Proposes TideKV, a layer-wise chunked prefill method with delayed KV cache eviction for long-context LLM inference. It processes chunks per layer and evicts KVs at layer end to reduce transient memory. Reduces construction-time memory footprint by 83.89% for a 64K context on A100.
* `serving` `networking` [Koi: Evidence-Guided, Self-Calibrating Planning for Multi-Cloud, Heterogeneous LLM Inference Fleets](http://arxiv.org/abs/2610.24355v1)
  > **TL;DR**: Presents Koi, a self-calibrating planner for heterogeneous, multi-cloud LLM inference fleets. It uses an RLM hierarchy and causal graph to automate accelerator selection, parallelism, and placement decisions. Achieves 1.18x higher goodput and 20% lower $/token versus baselines.

### 2026-10-16
* `serving` `networking` `offloading` [KVCompass: A Discovery Plane for Internet-Scale Prefix Cache Sharing in LLM Serving](http://arxiv.org/abs/2610.24179v1)
  > **TL;DR**: Presents KVCompass, a discovery plane for finding and reusing KV caches across geo-distributed LLM serving clusters. Decouples cache identity from placement via a discovery index for prefix lookups, enabling load-aware request forwarding. Achieves 1.3-14x lower P99 TTFT and up to 4.7x higher throughput versus baselines.
* `training` `serving` `hardware` [Agentic AI for Heterogeneous System Design Across Chip, Scale-Up, and Scale-Out Domains](http://arxiv.org/abs/2610.23724v1)
  > **TL;DR**: Proposes ArchAgent, an LLM-based multi-agent framework to automate the design of heterogeneous AI systems spanning chip, node, and cluster levels. Uses a deterministic analytical evaluator to guide the search, achieving a 1.93x speedup over a homogeneous baseline for mixed AI/HPC workloads under a 1 MW power constraint.
* `training` `MoE` `offloading` [BaGuaLu-2: Taming Dynamic Memory Fluctuation for Efficient MoE Model Training over 10,000 GPUs](http://arxiv.org/abs/2610.23064v1)
  > **TL;DR**: Addresses dynamic memory fluctuation from expert load imbalance in large-scale MoE model training. Proposes BaGuaLu-2, which uses fine-grained, on-demand memory allocation for activations and system optimizations to offset overhead. Trains a 1.04T parameter model on 12,288 GPUs, achieving a 35% MFU and 1.14x throughput over baselines.
* `serving` `kernel` `diffusion` [DIFFLET: A Fast Inference Engine for Diffusion Transformer Models on AWS Trainium](http://arxiv.org/abs/2610.23047v1)
  > **TL;DR**: Presents Difflet, an inference engine for diffusion transformers that uses ahead-of-time compilation, fused attention kernels, and dynamic caching to accelerate denoising steps. Achieves 1.2-4.3x speedup in denoiser steps and 1.5-3.4x faster end-to-end generation over baseline serving.
* `training` `kernel` `sparse` [Scalable Levenberg-Marquardt Training Framework for Deep Learning](http://arxiv.org/abs/2610.22925v1)
  > **TL;DR**: Proposes LeMA, a distributed Levenberg-Marquardt algorithm for large-scale DNN training. It uses an exact dual formulation and Jacobian sharding to avoid materializing the full Jacobian. Achieves a 7.97x speedup and 99.7% strong scaling efficiency on an 8-GPU node.
* `MoE` `networking` [MailRail: Mitigating Incast Congestion with User-Space, Node-Based Flow Control](http://arxiv.org/abs/2610.22890v1)
  > **TL;DR**: Addresses incast congestion in large-scale systems running irregular workloads like MoE models. Proposes MailRail, a user-space, node-based credit flow control system that shifts from per-process to shared per-node credit pools. Achieves up to a 1132x speedup over unconstrained execution at a 4096:1 incast ratio.
* `agent` `serving` `offloading` [Understanding KV Residency in Production-Scale Agentic LLM Workloads](http://arxiv.org/abs/2610.22863v1)
  > **TL;DR**: Analyzes the memory footprint of KV cache in production agentic LLMs with long, stateful sessions. Characterizes workloads and evaluates strategies like idle caps and multi-resolution retention (int4) to reduce the 501.8 TB peak memory requirement, cutting recompute rates from 63% (LRU) to 13.6%.

### 2026-10-15
* `training` `hardware` `kernel` [Architecting for Hardware Diversity: Meta's End-to-End Co-Design for High-Performance AI Training on AMD GPUs](http://arxiv.org/abs/2610.22230v1)
  > **TL;DR**: Presents co-design methods for porting AI training to non-NVIDIA hardware. Uses an analytical performance model for optimal kernel selection and agentic workflows for microarchitecture-aware optimizations. Achieves a 1.5x end-to-end training throughput improvement.
* `serving` `offloading` `edge` [Efficient KV Cache Migration for Geo-Distributed LLM Inference in Collaborative Edge Computing](http://arxiv.org/abs/2610.22172v1)
  > **TL;DR**: Addresses KV cache migration for robust LLM inference in bandwidth-constrained edge networks. Proposes EdgeFlow, a hybrid scheme combining direct transmission with activation-based recomputation. Reduces migration time by up to 45% compared to baseline methods.
* `training` `quantization` [ETH: Data-Balanced Heterogeneous Pipeline Parallelism for Training Large Models](http://arxiv.org/abs/2610.22035v1)
  > **TL;DR**: Proposes Heterogeneous Pipeline Parallelism (HPP) and the ETH system for efficient large model training on heterogeneous devices. Uses a hierarchical workload balancer and block-wise gradient aggregation to achieve fine-grained data balance. Achieves up to 2x training speedup over state-of-the-art systems.
* `serving` `kernel` `training` [Exact Makespan Bounds and the GPipe Homogeneity Bias for Heterogeneous LLM Inference Pipelines](http://arxiv.org/abs/2610.21815v1)
  > **TL;DR**: Provides exact makespan bounds for LLM inference pipelines on heterogeneous GPU clusters, exposing the bias in the homogeneous GPipe model. Theorems decompose latency into computational and communication components, showing stage compute balancing dominates for throughput. Validated with a maximum error of <1e-9 across extensive tests.
* `RL` `agentic` [ReFlow: Replay-Driven Decoupling for Efficient RL Post-Training](http://arxiv.org/abs/2610.21640v1)
  > **TL;DR**: Seeks to improve the efficiency of reinforcement learning (RL) for LLMs. Proposes ReFlow, a framework that uses experience replay for sample reuse and a decoupled architecture with dynamic resource allocation. Achieves up to 2.06x higher training throughput over baseline RL systems.
* `serving` `offloading` `MoE` [When the KV Cache Is Slower Than the GPU: Scaling Remote KV Tiers for Context-Parallel Prefill](http://arxiv.org/abs/2610.21500v1)
  > **TL;DR**: Investigates performance degradation when using a remote KV cache tier for LLM prefill. Proposes a sharded, partitioned cache design with asynchronous loading to increase bandwidth and prevent queue instability. Reduces p99 latency on a hit-heavy workload from 83.32 s to 0.67 s.
* `serving` `edge` `offloading` [HyCo: Hybrid Drafting for Cost-Efficient Mobile-Cloud Speculative Decoding](http://arxiv.org/abs/2610.21436v1)
  > **TL;DR**: Proposes HyCo, a hybrid mobile-cloud speculative decoding framework combining a server's multi-token prediction head with a local small LM to reduce server latency. Achieves a 38.6% reduction in server GPU time per token versus server-side speculation on Spec-Bench.
* `training` `kernel` [Coordination-Free Workload Regularization for Variable-Cost Distributed Training](http://arxiv.org/abs/2610.21162v1)
  > **TL;DR**: Addresses the performance bottleneck of variable-cost data in synchronous data-parallel training. Proposes Batch Cost Lookahead (BCL), a coordination-free data-loader that repartitions a local buffer into cost-balanced packs. Achieves a 1.343x speedup on 4 H200 nodes by reducing per-rank batch-cost variability by up to 82.8%.
* `serving` `offloading` [Characterizing Predictability-Latency Trade-offs of KV-Cache SSD Offloading in LMCache for LLM Serving Systems](http://arxiv.org/abs/2610.21249v1)
  > **TL;DR**: Characterizes the predictability-latency trade-offs in KV-cache SSD offloading systems like LMCache for LLM serving. Compares buffered I/O with page cache versus O_DIRECT with prefix-aware deduplication, finding that O_DIRECT offers stable latency (93 ms TTFT) at the cost of higher average latency versus a potentially faster but unpredictable page cache.
* `serving` `offloading` `kernel` [Range: Decoupling KV-Cache Reuse Granularity from Storage Work](http://arxiv.org/abs/2610.21241v1)
  > **TL;DR**: Addresses the performance bottleneck of restoring large KV-caches from SSD by restructuring the storage engine. Proposes Range, which uses token metadata, byte stripes, and completion-owned transfers to decouple costs from logical objects. Achieves a median TTFT of 1.79s, outperforming a tuned baseline by up to 1.22s.

### 2026-10-14
* `hardware` `storage` [Understanding NVIDIA Grace-Blackwell Unified Memory Through Placement-Controlled Microbenchmarks](http://arxiv.org/abs/2610.20354v1)
  > **TL;DR**: Characterizes the performance variance of NVIDIA GB200's Unified Memory by developing controlled microbenchmarks that isolate memory placement and access patterns. Reveals bandwidth varies from 304 GB/s (host-mapped) to 4.6 TB/s (prefetched HBM), showing performance is governed by placement history and capacity pressure.
* `kernel` `training` [TrimSO(2): Fast and Memory-Efficient Training of Equivariant Interatomic Potentials](http://arxiv.org/abs/2610.20029v1)
  > **TL;DR**: Addresses the high memory and time cost of training SO(2)-equivariant interatomic potentials. Proposes TrimSO(2), which integrates representation transformations into the model's dataflow to avoid materializing intermediate tensors. Achieves 2.07-2.94× faster training and reduces peak memory by 1.53-3.16×.
* `agent` `serving` `offloading` [JointServe: Serving Multi-Model Agents on Memory-Constrained GPUs](http://arxiv.org/abs/2610.19822v1)
  > **TL;DR**: Addresses high latency from GPU memory constraints when serving multi-model agent workloads. Proposes JointServe, a system that unifies memory management for weights and KV cache, using prefetching and preemptive scheduling. Reduces session completion time by up to 49% and improves SLO attainment from 2.8-24.5% to 76.8-100%.
* `serving` `RAG` `offloading` [The Cost of Context: Profiling the Energy Footprint of Input Tokens in Large Language Models](http://arxiv.org/abs/2610.19819v1)
  > **TL;DR**: Profiles the energy footprint of LLM input tokens in long-context and RAG scenarios. Uses high-resolution telemetry to analyze scaling laws, revealing how PagedAttention delays the O(n²) attention bottleneck. Optimized serving with vLLM achieves up to 8.9× better energy efficiency at 112k tokens compared to standard baselines.
* `serving` `kernel` [Delta Tokenizer: Reference-Identical Tokenization of Session Deltas and Segment-Parallelism for Long Prompts on Multicore CPUs](http://arxiv.org/abs/2610.19801v1)
  > **TL;DR**: Addresses the CPU bottleneck of retokenizing identical conversation prefixes for LLM inference. Proposes Delta Tokenizer, which tokenizes only the appended delta and enables parallel encoding of long prompts. Reduces median TTFT by 59% and improves P99 TTFT by 9.5x under load.
* `training` `MoE` [Beyond the Trial-and-Error Loop: Hybrid Projection and Automated Tuning for Distributed Training](http://arxiv.org/abs/2610.19423v1)
  > **TL;DR**: Seeks to automate the selection of distributed training configurations for LLMs to avoid expensive multi-node trial-and-error. Proposes Primus, a system combining a hybrid projection engine (measuring and simulating performance) with an intelligent tuning agent. Achieves projections within ~10% of real throughput and finds a configuration yielding +27% throughput for Mixtral 8x22B.
* `serving` `training` `networking` [Scaling LLM Inference via Parallelism: Throughput-Latency Trade-off](http://arxiv.org/abs/2610.19405v1)
  > **TL;DR**: Presents a framework for selecting LLM inference parallelism (TP, PP) under workload QoS constraints. Systematically constructs throughput-latency Pareto frontiers to identify optimal configurations for TTFT/ITL SLOs. Shows PP excels for prefill-heavy/long-context workloads, enabling up to 6x higher SLO attainment than TP.

### 2026-10-13
* `MoE` `serving` `networking` [FastEEP: Fast Intra-Instance Elastic Scaling for Expert-Parallel MoE Serving](http://arxiv.org/abs/2610.18451v1)
  > **TL;DR**: Proposes FastEEP, a system for fast intra-instance elastic scaling of Expert-Parallel MoE models. It uses Partial Reuse to preserve runtime state (worker execution, GPU memory, comms) during EP group resizing, avoiding instance reconstruction. Achieves 4.5x-11.7x faster scaling than a vLLM-based approach.
* `training` `kernel` [LunaTP: Enabling Efficient and Scalable Tensor Product for Equivariant MLIPs](http://arxiv.org/abs/2610.18393v1)
  > **TL;DR**: Addresses the high computational cost of Clebsch-Gordan tensor product convolutions in equivariant machine learning interatomic potentials. Proposes LunaTP, a parallel execution system exploiting path-group parallelism and multi-level reuse. Achieves up to 28.7x higher training throughput over prior frameworks.
* `training` `kernel` [A Distributed View from a Single GPU: RankLens for Distributed Training](http://arxiv.org/abs/2610.18009v1)
  > **TL;DR**: Proposes RankLens, a single-GPU system for distributed training analysis by emulating one rank and replacing communication with recorded/estimated results. It achieves 100% training-tensor structure match and <5% timing error, reducing analysis resource needs from a cluster to one GPU.
* `serving` `scheduling` [Quota-Based Aging for Prediction-Guided Scheduling in LLM Serving](http://arxiv.org/abs/2610.17795v1)
  > **TL;DR**: Addresses scheduling in LLM serving with heterogeneous response lengths. Proposes a Quota-Based Aging (QBA) policy that combines short-first scheduling with quota-bounded promotion of aged long requests. Reduces long-request tail latency while retaining mean-latency benefits of prediction-guided scheduling.
* `training` `offloading` [DisaggKD: Efficient Knowledge Distillation through Teacher-Student Disaggregation and a Fused Loss](http://arxiv.org/abs/2610.17644v1)
  > **TL;DR**: Proposes DisaggKD, a disaggregated knowledge distillation system that offloads the teacher model to separate nodes to overcome GPU memory limits. It uses a loss decomposition and prefetching to stream hidden states. Achieves successful distillation for a 35B-to-9B model pair where a colocated baseline runs out of memory.
* `edge` `offloading` `quantization` [Capacity over TFLOPS: Memory-Centric Deployment of Large Clinical Language Models on Consumer CPUs](http://arxiv.org/abs/2610.17551v1)
  > **TL;DR**: Proposes deploying large clinical language models on consumer CPUs, treating edge nodes as capacity-enabled via system RAM. Evaluates an INT4-quantized 27B model, showing it loads entirely into RAM while GPUs are OOM, achieving inference at 0.6-2.4 tokens/s.
* `training` `MoE` [ATTUNE: Agentic Throughput Tuning for LLM Training](http://arxiv.org/abs/2610.17528v1)
  > **TL;DR**: Presents ATTUNE, an automated agent for tuning LLM training recipes. It diagnoses runs and adjusts hyperparameters sequentially, guided by past lessons, and validates correctness with a gate. Achieves up to 54.7% throughput gain on GLM-4.5 versus a public H100 recipe.

### 2026-10-11
* `serving` `kernel` [Lightweight Scheduling Policies for Continuously Batched LLLM Serving Across GPU Architectures](http://arxiv.org/abs/2610.15899v1)
  > **TL;DR**: Investigates if lightweight scheduling policies can improve latency-throughput tradeoffs for continuously batched LLM serving. Evaluates eight policies on a custom testbench with real execution across models and GPUs. Shows scheduler choice alone can significantly impact throughput and latency (TTFT) without kernel or model changes.
* `RL` `training` `offline` [Learning based Scalable Multi-Objective Scheduling of Workflows across UD-IaaS-FaaS Systems](http://arxiv.org/abs/2610.15886v1)
  > **TL;DR**: Proposes a learning-based scheduler for workflow optimization. Uses a GNN and multi-sample REINFORCE to place heterogeneous workflow tasks across UD, IaaS, and FaaS resources. Reduces makespan by 10-17.5%, energy by 3-9%, and cost by 4-10% compared to baselines.
* `training` `kernel` `networking` [Multi-GPU Communication Schemes for Iterative Solvers: When CPUs are Not in Charge](http://arxiv.org/abs/2610.15878v1)
  > **TL;DR**: Investigates how to reduce CPU orchestration overhead in multi-GPU systems for iterative solvers. Proposes a CPU-free execution model using persistent kernels and device-initiated communication. Achieves a 58.8% reduction in 3D stencil communication latency on 8 A100 GPUs.
* `serving` `offloading` `kernel` [Native Dual Pools or Shared Paging? Memory Organization for Concurrent Hybrid LLM Serving](http://arxiv.org/abs/2610.15755v1)
  > **TL;DR**: Investigates memory organization strategies for concurrent serving of hybrid attention-SSM models. Proposes and compares four schemes (S0-S2, D0) for managing KV cache and recurrent state. The S2 paging scheme improves completed-output throughput by 1.9x and reduces tail latency by 2.1x over a baseline.
* `training` `networking` [DualColl: Throughput-Optimal Bandwidth-Bound Collective Communications via Fractional Tree Packing](http://arxiv.org/abs/2610.15704v1)
  > **TL;DR**: Presents DualColl, a throughput-optimal algorithm for bandwidth-bound AllReduce collective communication in distributed training. Uses a multiplicative-weights algorithm with a minimum-cost collective-tree oracle for fractional tree packing. Provides provable throughput guarantees of at least (1-ε)² of optimal.
* `serving` `offloading` [Compositional Performance Modeling of LLM Inference Clusters with Hierarchical KV Caching](http://arxiv.org/abs/2610.15366v1)
  > **TL;DR**: Presents a compositional simulator for exploring LLM inference cluster design by modeling hierarchical KV cache interactions. Separates local service costs from shared resource contention, calibrated from minimal deployments. Achieves a 1.34% mean latency error for QA workloads and a 15.33x simulation speedup.

### 2026-10-10
* `RAG` `serving` `storage` [Recall-Bounded Staleness for Filtered Multi-Tenant ANN Graph Indexes under Concurrent Updates](http://arxiv.org/abs/2610.15130v1)
  > **TL;DR**: Presents a graph-based vector index for low-latency, high-recall filtered ANN search under concurrent updates. Combines a tenant-aware staging cache with a scheduler using staleness ceilings for recall guarantees. Achieves elimination of SLA violations while maintaining 99%+ recall@10.
* `training` `kernel` [BSIPipe: Bidirectional Sequence-Level Interleaved Pipeline Parallelism for Long-Sequence Large Language Model Training](http://arxiv.org/abs/2610.14935v1)
  > **TL;DR**: Proposes BSIPipe, a bidirectional sequence-level pipeline parallelism method for long-sequence LLM training. It uses V-shaped interleaved pipelines and basic-unit concatenation to bound activation memory, achieving 1.11× to 1.13× speedup over SOTA baselines.
* `edge` `offline` [Seamless Deployment of Machine Learning Inference at the Far Edge: An Empirical AWS IoT Greengrass Architecture for Industrial Predictive Maintenance](http://arxiv.org/abs/2610.14815v1)
  > **TL;DR**: Presents a hybrid cloud-edge ML architecture with AWS IoT Greengrass for real-time predictive maintenance at the far edge. Evaluates a model deployed for local inference against a cloud baseline, reducing cloud-bound bandwidth by 86.8% and latency by 256x while maintaining high accuracy.
* `agent` `serving` `networking` [AgentWeave: Efficient Distributed Agent Serving via Flow Decomposition](http://arxiv.org/abs/2610.14804v1)
  > **TL;DR**: Addresses the throughput limitations of distributed agent serving caused by pipeline bubbles in disaggregated architectures and request blocking in aggregated ones. Proposes AgentWeave with flow decomposition to break long requests into units, allowing independent progress and dynamic scheduling. Achieves 1.81x higher throughput and 2.45x lower average latency versus baselines.
* `training` `MoE` `networking` [Accelerating MoE Training through Expert Placement and Replica Coordination](http://arxiv.org/abs/2610.14798v1)
  > **TL;DR**: Addresses communication and load imbalance bottlenecks in distributed MoE training. Proposes PlaceMoE, a joint optimizer for expert placement and token-to-copy mapping to minimize hierarchical all-to-all traffic. Achieves up to 6.94x faster communication and 2.33x end-to-end training speedup.
* `agentic` `serving` `networking` [Energy-Aware Agentic Orchestration for Multi-Site Service Deployment](http://arxiv.org/abs/2610.14793v1)
  > **TL;DR**: Investigates the energy overhead of LLM-based decision-making in multi-site service orchestration. Proposes a framework to measure the GPU energy consumption of different agent strategies (ReAct, plan-and-execute) on a distributed Kubernetes testbed. Prefix caching reduced mean ReAct GPU energy consumption by 29.4%.
* `serving` `agentic` `offloading` [Vesta: Queueing-Aware LLM Scheduling for Real-World Workloads](http://arxiv.org/abs/2610.14686v1)
  > **TL;DR**: Proposes Vesta, a queueing-aware scheduler for multi-turn agentic LLM serving that jointly optimizes KV cache locality and load balancing. It decouples cache storage from execution and models queueing externality to migrate requests. Improves throughput by 14.0% and reduces mean TTFT by 57.8%.
* `serving` `networking` [Dissecting the Carbon-SLO Tension in Geo-Distributed LLM Serving](http://arxiv.org/abs/2610.14571v1)
  > **TL;DR**: Investigates how to reduce carbon emissions for geo-distributed LLM serving while meeting latency SLOs. Proposes a simulator and several schedulers, including a MILP-based one that prices energy collectively. Achieves up to 60% carbon reduction with only 3% average SLO violation.
* `agent` `serving` [A Self-Defining Operator for Distributed Applications](http://arxiv.org/abs/2610.14547v1)
  > **TL;DR**: Addresses high operational cost of using LLMs for incident diagnosis by proposing a system that distills experiences into reusable playbooks and detectors. Achieves a 52% reduction in resolution time for recurring faults while keeping per-incident token costs low.
* `kernel` `hardware` `serving` [GMM: Generalized OS Memory Management for Programmable XPUs](http://arxiv.org/abs/2610.14532v1)
  > **TL;DR**: Proposes GMM, a generalized OS memory management subsystem for programmable XPUs (e.g., GPUs) to provide unified, NUMA-aware memory APIs. It enables sharing of advanced memory features and delegation. Achieves up to 22.6x faster inference serving switch latency and reduces XPU memory utilization by 10%.

### 2026-10-09
* `serving` `offloading` `quantization` [Adaptive DHiSparse: Speculative Decoding over a Load-Adaptive KV Hierarchy](http://arxiv.org/abs/2610.13708v1)
  > **TL;DR**: Presents Adaptive DHiSparse, a system for efficient long-context LLM serving with speculative decoding. It uses a hierarchical, load-adaptive KV cache that offloads history to host memory and employs fused retrieval. At 100K context, it achieves 1.45x higher throughput than HiSparse while sustaining 4x concurrency.
* `kernel` [CompileMask: Bridging the Gap Between Expressiveness and Efficiency in Attention Masking](http://arxiv.org/abs/2610.13474v1)
  > **TL;DR**: Addresses the inefficiency of supporting diverse, metadata-dependent attention masks in transformers. Proposes CompileMask, a compiler that generates a mask-specific preprocessing kernel from a high-level DSL (MaskSpec). Achieves up to 3.8x speedup over existing methods.
* `serving` `offloading` `kernel` [Ember: Making Unified Virtual Memory Practical for Discrete-Memory GPUs](http://arxiv.org/abs/2610.13408v1)
  > **TL;DR**: Seeks to make GPU memory oversubscription practical for stock GPUs. Proposes Ember, a UVM framework with counter-driven region promotion and decay-based reclamation for transparent data migration. Achieves 4.7-16x faster LLM token generation at sizes where manual placement fails.
* `serving` `kernel` `agentic` [Taking Tokenization off the Host for Agentic LLM Serving](http://arxiv.org/abs/2610.13325v1)
  > **TL;DR**: Proposes GraphTok, a GPU-based tokenizer implemented as a replayable CUDA graph to eliminate the tokenization bottleneck for agentic LLM serving. Achieves 4.7-6.0x speedup over CPU tokenizers and enables a 2.1-2.4x reduction in mean time-to-first-token when serving with cached prefixes.
* `multi-modal` `edge` `networking` [Multi-Source and Multi-Dimensional Information Fusion in Resource-Constrained Edge Networks](http://arxiv.org/abs/2610.13298v1)
  > **TL;DR**: Proposes Hyper-Slot, a fusion framework for coordinating multi-source, multi-modal semantic information uploading and fusion on resource-constrained edge networks. Uses iterative token-to-slot assignment and an incentive mechanism. Achieves 3.66 pp mAP improvement with >80% parameter reduction.
* `training` [Execution-Feasible Dispatch of LLM Pre-training Loads for Renewable-Dominant AI Data Centers](http://arxiv.org/abs/2610.13047v1)
  > **TL;DR**: Proposes an execution-feasible dispatch framework for LLM pre-training to integrate with renewable energy in data centers. The method models workloads as checkpoint-constrained states and maps them to feasible 3D-parallel GPU modes for scheduling. Achieves a 20.02% reduction in operating cost and lowers renewable curtailment from 1.077 MWh to 0.014 MWh.
* `training` `offloading` `kernel` [SlackSwap: Bandwidth-Aware Activation Swapping and Recomputation for Memory-Efficient DNN Training](http://arxiv.org/abs/2610.13003v1)
  > **TL;DR**: Addresses memory constraints in DNN training by optimizing the trade-off between activation swapping and recomputation. Proposes SlackSwap, a bandwidth-aware scheduler that allocates host-link budget to expensive-to-recompute tensors and uses FIFO offloads with prefetching. Achieves 96-100% of unlimited-memory throughput while using half the activation memory.
* `serving` `edge` `offloading` [Minions: A Dynamic and Distributed Virtual GPU Cloud Built on Idle Apple Silicon Devices](http://arxiv.org/abs/2610.12970v1)
  > **TL;DR**: Proposes a distributed virtual GPU cloud (Minions) for ML inference by pooling idle Apple Silicon GPUs from macOS devices. The system dynamically aggregates resources for task execution with fault tolerance. Enables teams to run workloads without procuring new GPUs.
* `serving` `offloading` `kernel` [Ember: Making Unified Virtual Memory Practical for Discrete-Memory GPUs](http://arxiv.org/abs/2610.13408v1)
  > **TL;DR**: Presents Ember, a UVM framework to make GPU memory oversubscription practical for LLM inference. Uses counter-driven promotion and decay-based reclamation for online data placement. Achieves 4.7-16x faster LLM token generation compared to standard UVM at high oversubscription.
* `storage` `serving` [PredictIO: Decoupling Workload Prediction from OS-Controlled Storage Prefetching](http://arxiv.org/abs/2610.12971v1)
  > **TL;DR**: Investigates how to decouple workload-aware data prefetching from application logic for I/O latency reduction. Proposes PredictIO, a programmable OS interface that separates user-space prediction policies from a kernel-space prefetch executor. Reduces LLM model loading latency by up to 47.9%.

### 2026-10-08
* `kernel` `serving` [PageWeaver: KV-Guided Query Unions for Sparse Attention](http://arxiv.org/abs/2610.11201v1)
  > **TL;DR**: Investigates how to optimize sparse attention computation for GPU efficiency during LLM prefill. Proposes PageWeaver, which forms query groups based on KV-page affinity to maximize reuse and utilizes a two-CTA kernel. Achieves a 1.70x geometric-mean speedup over FlashInfer on H200 hardware with FP8 KV.
* `serving` `MoE` `networking` [Zepp: Accelerating Distributed MoE Serving under Relaxed Balance Constraints](http://arxiv.org/abs/2610.11158v1)
  > **TL;DR**: Investigates how to optimize communication bottlenecks in distributed Mixture-of-Experts (MoE) model serving. Presents Zepp, which uses a placement, routing, and execution strategy with relaxed resource constraints instead of strict load balancing. Achieves up to 6.68x layer speedup over baselines.

### 2026-10-07
* `agent` `kernel` `storage` [LOCAA: An Agentic System for Automated Lossy Compressor Tuning](http://arxiv.org/abs/2610.10487v1)
  > **TL;DR**: Presents LOCAA, an LLM-based agent for automated tuning of lossy compression parameters. Uses tool-integrated execution and persistent memory to search configurations that meet user-defined quality and time constraints. Reduces average evaluation trials by 72.4% compared to binary search.
* `training` `offloading` [Fast and Memory Efficient Offload Training Framework with Hybrid XPU Computation](http://arxiv.org/abs/2610.09657v1)
  > **TL;DR**: Addresses GPU memory bottlenecks in large model training. Proposes MemFerry, a framework using Direct Host Access (DHA) for hybrid GPU-CPU computation and an execution scheduler to overlap communication and computation. Achieves 1.68x faster training and ability to train 1.52x larger models compared to ZeRO-Offload.
* `training` `offline` [Differential Refresh Policies for Models Trained on Lagging Data Snapshots: From a Single-Age Equivalence Limit to an Optimal Per-Segment Allocation](http://arxiv.org/abs/2610.09519v1)
  > **TL;DR**: Identifies that adaptive global staleness triggers for model refresh are operationally equivalent to a uniform timer. Proposes a differential refresh policy that optimally allocates a refresh budget across data segments. In simulation, the policy reduces weighted stale exposure by 8-29% compared to a uniform timer at matched cost.
* `serving` `MoE` `networking` [Democratizing MoE inference on commodity GPUs with CoMoE](http://arxiv.org/abs/2610.09424v1)
  > **TL;DR**: Presents CoMoE, a system for efficient MoE inference on consumer GPUs with limited PCIe bandwidth. It uses a novel host-centric routing design with token multicast and fine-grained aggregation to reduce communication. Achieves 1.46x higher throughput, enabling performance near A800 GPUs at 23.4% of the cost.
* `training` `MoE` `networking` [Expert Coupling in MoE Pretraining: Reducing All-to-All Overhead with Correlated Placement and Token Shuffling](http://arxiv.org/abs/2610.09372v1)
  > **TL;DR**: Addresses the communication overhead of all-to-all collectives in MoE model training. Proposes correlated expert placement and token shuffling to exploit routing correlations, reducing inter-GPU communication. Achieves up to 2.63× lower all-to-all time and 1.41× faster end-to-end step time.
* `serving` `multi-modal` `video` [vLLM-Omni Technical Report: A Unified Serving Runtime for Omni-Modality Generation](http://arxiv.org/abs/2610.09307v1)
  > **TL;DR**: Proposes a unified serving runtime for heterogeneous multi-stage generation pipelines (text, audio, image, video, actions). Introduces a single orchestrator with specialized stage engines and a data plane connector for cross-stage streaming. Improves generation performance over ad-hoc deployments.

### 2026-10-06
* `RL` `training` `networking` [NeMo-DCR: Bit-Exact Delta-Compressed Refit for Scalable Agentic RL at Trillion-Parameter Scale](http://arxiv.org/abs/2610.08430v1)
  > **TL;DR**: Addresses slow policy synchronization in agentic RL by proposing NeMo-DCR, a delta compression protocol for transmitting only changed parameters. Uses bit-exact affine mappings and XOR masks to ensure correctness. Achieves a 12-40x speedup for refitting 30B-1T models.
* `serving` `offloading` `agent` [Lachesis: Lifetime-Aware KV Cache Placement for Agent Serving across HBM and High-Bandwidth Flash](http://arxiv.org/abs/2610.08378v1)
  > **TL;DR**: Addresses HBM/HBF memory placement for KV cache in LLM agent serving to improve flash write endurance. Proposes Lachesis, a lifetime-aware placement layer that writes cache segments to HBM or HBF based on predicted lifetime from agent harness analysis. Extends HBF lifetime by 1.19-3.13x over baseline under continuous operation.
* `serving` `edge` `kernel` [DySCo: Dynamic Sharding for Collaborative Edge-Cloud LLM Inference with Depth-Synchronized Batching](http://arxiv.org/abs/2610.08268v1)
  > **TL;DR**: Addresses inefficiencies in collaborative edge-cloud LLM inference with heterogeneous model split points. Proposes DySCo, a runtime with depth-synchronized batching to batch requests at common suffix layers despite differing execution depths. Improves throughput by 275% over FIFO scheduling at a concurrency of eight.
* `agent` `serving` [Do I Need the Cloud? Uncertainty-Aware Step-Level Handoff for Small Language Model Agents](http://arxiv.org/abs/2610.07816v1)
  > **TL;DR**: Proposes STEPGATE, an uncertainty-aware handoff framework for LLM agents that dynamically escalates challenging steps from a local SLM to a stronger cloud model. Achieves 69.0% multi-turn trajectory success using only 30.0% cloud actions, outperforming local-only and query-level routing.
* `serving` `kernel` `agent` [Persistent Memory in Multi-Agent LLM Inference: What It Costs, What It Buys, and When You Can Tell](http://arxiv.org/abs/2610.07782v1)
  > **TL;DR**: Evaluates the memory costs and accuracy benefits of adding persistent memory to multi-agent LLM inference systems. Analyzes a three-tier architecture, measuring KV cache usage and accuracy. Finds decomposition reduces peak KV cache to 14.3 MiB versus 35.5 MiB baselines, but persistent memory adds cost with no detectable accuracy gain.
* `training` `networking` `storage` [FailBench: Evaluating Fault Tolerance Across Distributed Training Architectures](http://arxiv.org/abs/2610.07688v1)
  > **TL;DR**: Presents FailBench, a unified evaluation framework for fault-tolerance mechanisms across seven distributed training architectures. Evaluates 142 combinations of architectures, mechanisms, and failure traces. Shows mechanisms are not universally optimal, with overheads ranging from 0.5% to 176% depending on the architecture.
* `training` `offloading` `MoE` [TRANSIT: Transparent Scale-in for Multi-Node LLM Training](http://arxiv.org/abs/2610.07593v1)
  > **TL;DR**: Presents TRANSIT, a transparent scale-in framework for multi-node LLM training that uses CPU DRAM as GPU memory extension via a zero-copy data path. Enables training with 50% fewer GPUs while maintaining over 90% of baseline throughput.

### 2026-10-05
* `training` `kernel` [One Global Beam Across Many GPUs: High-Throughput Beam Search at Billion-Record Frontier Scale](http://arxiv.org/abs/2610.06718v1)
  > **TL;DR**: Proposes a distributed beam search algorithm for high-throughput state-space exploration across many GPUs. The system keeps states on GPUs and uses a CPU for coordination, guaranteeing correctness with one global reduction per key. Achieves 74.746 million state generator evaluations per second on 8 H200 GPUs.
* `serving` `quantization` [OrigaMIG: MIG-Aware VM Placement with a Neighborhood-Restricted BILP and Live Migration](http://arxiv.org/abs/2610.06646v1)
  > **TL;DR**: This paper researches how to optimize GPU resource allocation for LLM services using NVIDIA MIG technology. It proposes OrigaMIG, a placement optimizer that uses a neighborhood-restricted BILP formulation and live migration to reduce fragmentation. The system achieves up to 7.8 percentage points more admitted GPU memory while reducing active PMs by 12.5%.
* `serving` `offloading` `kernel` [GPU-Initiated Discrete Simulated Bifurcation: Low-Latency Requests and Streaming Dense Couplings](http://arxiv.org/abs/2610.06622v1)
  > **TL;DR**: Presents a discrete simulated bifurcation architecture to overcome GPU communication bottlenecks for optimization tasks. Uses a persistent GPU service with batched transmission and a streaming solver for models larger than device memory. Achieves median latency of 189 μs at 800k requests/sec, a 6% increase from 400k requests/sec.
* `edge` `video` `serving` [DIALER: A Case for Improving Rare-Class Accuracy in Retraining-Free Edge Video Analytics](http://arxiv.org/abs/2610.06358v1)
  > **TL;DR**: Improves rare-class accuracy for edge video analytics without retraining. Proposes DIALER, a system that uses idle GPU cycles to execute multi-stage correction pipelines for critical misclassified objects. Achieves up to 14.0% rare-class accuracy improvement without interfering with real-time inference.
* `training` `edge` [Fine-Tuning a 3B-Parameter LLM on a Smartphone: Characterizing Sustained Training](http://arxiv.org/abs/2610.06325v1)
  > **TL;DR**: Characterizes the feasibility and performance of fine-tuning a 3B-parameter LLM entirely on a smartphone. Systematically analyzes memory, time, thermal throttling, and energy. A corrected kernel in MLX achieves 1.47x faster training with a third less energy.
* `agent` `serving` `offloading` [Serve Now or Improve Later? Scheduling Self-Evolution in Online Agent Systems](http://arxiv.org/abs/2610.06212v1)
  > **TL;DR**: Addresses scheduling self-evolution (tool building) competing with user requests for GPU resources in online agent systems. Proposes LearnSched, a state-aware scheduler using counterfactual rollout to decide between progress, checkpointing, or waiting. Improves net value by avoiding handoffs, especially when cold recovery is expensive.
* `serving` `offloading` [MOLT: A Fine-Grained GPU Memory Sharing System for LLM Serving with Opportunistic Fine-Tuning](http://arxiv.org/abs/2610.05748v1)
  > **TL;DR**: Addresses inefficient GPU memory usage in LLM serving by proposing MOLT, a fine-grained system that colocates PEFT with inference and allows inference to reclaim individual tuning activations. Achieves 99.7% SLO attainment and 1.9-3.3x more tuning work compared to discard-based sharing.
* `agent` `edge` `serving` [Nexus: An Execution Fabric for AI Agents Across Cloud, Edge, and Devices](http://arxiv.org/abs/2610.05709v1)
  > **TL;DR**: Presents Nexus, a cloud-edge execution fabric for long-running AI agents to address centralized execution and scaling issues. It uses persistent tasks, an OpenWrt-based runtime, and run-scoped delegation. Achieves completion of 24/24 tasks vs. 22/24 for a baseline, with a median 3.88s speedup.
* `kernel` `training` [RESOLVE: Language-Agnostic Validation of GPU Kernels Through Testing, Reduction, and Proof](http://arxiv.org/abs/2610.05683v1)
  > **TL;DR**: Presents RESOLVE, a pipeline for validating GPU kernels by combining testing, concurrency reduction, and formal proof. Aims to ensure kernel correctness without numeric tolerances. Validates kernels from CUTLASS, Triton, and Gluon, finding four previously unreported issues.

### 2026-10-04
* `MoE` `training` `hardware` [Measuring and Reducing Cross-Vendor Mismatch in Language Models](http://arxiv.org/abs/2610.05458v1)
  > **TL;DR**: Investigates cross-vendor GPU mismatch in LLM computations and its impact on training. Analyzes sources like accumulation order and evaluates mitigation costs (FP32 upcasting, LoRA). Shows FP16 can increase error and that distillation produces different models depending on GPU vendor used.
* `serving` `kernel` `networking` [Characterizing Parallelism Strategies in LLM Inference: Fundamental Compute-Communication Trade-offs](http://arxiv.org/abs/2610.05305v1)
  > **TL;DR**: Presents an analytical framework for modeling distributed LLM inference latency under tensor, pipeline, and hybrid parallelism. The model decomposes latency into compute, communication, and pipeline bubbles for prefill/decoding phases. Validated with modern LLMs, it shows PP favors prefill while TP reduces decoding latency, revealing fundamental trade-offs.
* `MoE` `kernel` `serving` [HiNa-MoE: High-Performance, Non-Intrusive MoE Inference on CPUs with Matrix Engines](http://arxiv.org/abs/2610.05123v1)
  > **TL;DR**: Proposes HiNa-MoE, a non-intrusive operator library for CPU-based MoE inference. It uses a micro-kernel with fused layout transforms and NUMA-aware partitioning to exploit Intel AMX without custom memory layouts. Achieves up to 2.09x end-to-end inference speedup over baselines.
* `training` `networking` [CommuteProp: Decoupled Training for Communication Bound Split LLM Fine-Tuning](http://arxiv.org/abs/2610.05105v1)
  > **TL;DR**: Addresses the communication bottleneck in privacy-preserving, split-learning LLM fine-tuning. Proposes CommuteProp, an asynchronous algorithm that decouples training to overlap computation and communication. Achieves substantial throughput gains while maintaining accuracy comparable to synchronous methods.
* `serving` `offloading` [From Overloaded to Guaranteed: High-Throughput Multi-SLO Enforcement for LoRA-Assisted On-Premise LLM Deployment](http://arxiv.org/abs/2610.04956v1)
  > **TL;DR**: Addresses SLO violations when serving multiple LoRA-adapted models on resource-constrained on-premise servers. Proposes HALO, a scheduler with GPU SM partitioning for computational overlap and SLO-aware request decoupling. Reduces SLO violations by up to 84% while improving throughput by 24% over baselines.
* `serving` `quantization` [Static Bootstrap Placement for Encrypted Language Model Decoding](http://arxiv.org/abs/2610.04912v1)
  > **TL;DR**: Presents AR-HE, a system for fully server-side encrypted LLM inference that eliminates client round trips by selecting and consuming tokens under homomorphic encryption. Uses a static bootstrap placement schedule and encrypted KV cache. Reduces token generation cost from 4715 to 544 seconds on an H100.
* `training` `storage` [RetainZ: Reclaim-Time-Aware Placement for AI Checkpoints on Zoned SSDs](http://arxiv.org/abs/2610.05554v1)
  > **TL;DR**: Addresses the overhead of AI checkpointing on Zoned SSDs. Presents RetainZ, a storage backend that uses retention policies to group objects into reclaim epochs for efficient space management. Reduces mean p99 checkpoint latency by 47.5% and host write amplification to 1.003.
* `agent` `offline` [When Agent Context Goes Stale: Incoherence in Volatile Agent Context](http://arxiv.org/abs/2610.05281v1)
  > **TL;DR**: Addresses agent reasoning errors from stale observations of mutable data sources. Proposes Concord, a framework that links observations to sources, detects changes, and applies policies to update context. Reduces token usage by 46.4% compared to strongest baseline while maintaining accuracy.

### 2026-10-03
* `edge` `serving` `offloading` [PhaseGate: Phase-Aware CPU Retrieval Scheduling for On-Device LLMs on Unified Memory](http://arxiv.org/abs/2610.04537v1)
  > **TL;DR**: Proposes PhaseGate, a phase-aware CPU retrieval scheduler for on-device LLMs. It dynamically adjusts concurrency limits for prefill/decode phases using unified memory. Achieves 2.0x higher retrieval throughput while keeping p95 LLM latency within 1.25x baseline.
* `kernel` `training` `hardware` [SyclKittens: A Tile Programming Model for Programmers and Coding Agents on Intel GPUs](http://arxiv.org/abs/2610.04277v1)
  > **TL;DR**: Presents SyclKittens, a tile programming model for Intel GPUs that encodes hardware-efficient methods for kernels. Enables agents/engineers to generate high-performance kernels via hardware-aware operations. Achieves 1.59x faster Llama-3.1-8B inference vs. torch.compile on a single GPU.

### 2026-10-02
* `training` `networking` `offloading` [Cross-Facility LLM Pre-training on HPC: Elastic Aggregation, Data Leasing, and Queue-Aware Placement](http://arxiv.org/abs/2610.03457v1)
  > **TL;DR**: Presents a system for pre-training LLMs across geographically distributed HPC facilities with different hardware. Uses elastic aggregation, a data-leasing protocol, and queue-aware placement to pool resources. Achieved a per-round overhead of ~110s, reducing its share of wall-clock time to 3.1% at H=2000.
* `training` `MoE` `networking` [RailWave: Adaptive Spatial and Temporal Scheduling for Expert-Parallel Communication](http://arxiv.org/abs/2610.03415v1)
  > **TL;DR**: Addresses irregular All-to-All communication bottlenecks in expert-parallel Mixture-of-Experts models. Proposes RailWave, an adaptive communication layer using spatial traffic redistribution and a reusable permutation schedule. Achieves up to 5.84x speedup on H800 over the native implementation.
* `edge` `agent` `serving` [EdgeAgent: Orchestrating On-Device LLM inference for End-User Multi-Agent Systems on CPU-GPU Unified Memory Architectures](http://arxiv.org/abs/2610.03394v1)
  > **TL;DR**: Presents EdgeAgent, a system for efficient on-device inference of multi-agent LLMs on UMA. It uses zero-copy UMA-aware tensor parallelism and dynamic scheduling with asynchronous agent suspension to handle tool-use stalls. Achieves a 1.77x speedup over baselines on an Apple M4 SoC.
* `training` `agent` `RL` [VenusRL: A Fully Disaggregated Agentic RL System with Priority Scheduling and Scalable Interaction](http://arxiv.org/abs/2610.03286v1)
  > **TL;DR**: Addresses bottlenecks in agentic RL training caused by slow trajectories and wasted tool sandbox memory. Proposes VenusRL with a priority-aware scheduler for rollout groups and a memory-sharing manager for sandboxes. Achieves 4.24x end-to-end training speedup and 89% environment cost reduction.
* `agent` `kernel` [D2K-Bench: Can LLM Agents Turn Expert Designs into Efficient GPU Kernels?](http://arxiv.org/abs/2610.03226v1)
  > **TL;DR**: Investigates if LLM agents can implement expert GPU kernel designs efficiently. Presents the D2K-Bench diagnostic benchmark to measure performance gains from providing multi-level design guidance. Guidance raised the geometric mean speedup of generated kernels from 1.69x to 2.49x for frontier models.
* `serving` `MoE` [AFORE: Attention-FFN Disaggregation with Overlapped Reconfiguration of Experts](http://arxiv.org/abs/2610.03203v1)
  > **TL;DR**: Addresses expert load imbalance in Mixture-of-Experts (MoE) serving with attention-FFN disaggregation. Proposes AFORE, a system using timely expert reconfiguration with overlapped migration based on prefetched demand. Improves throughput by up to 17.6% and reduces P95 latency by 9.5% compared to baselines.
* `serving` `agent` `offloading` [Coda: Exploiting Admission Flexibility for Coding-Agent Serving](http://arxiv.org/abs/2610.03088v1)
  > **TL;DR**: Addresses inefficient serving for LLM-based coding agents with long-lived sessions and reusable KV states. Proposes Coda, a system with a readiness-informed admission layer using Tiered-Aging state admission and Compatibility-Aware execution admission. Achieves 70.5% average improvement in SLO-compliant throughput.
* `training` `kernel` `networking` [ByteSplat: Efficient Distributed 3D Gaussian Splatting Training via Intra- and Inter-GPU communication reduction](http://arxiv.org/abs/2610.02851v1)
  > **TL;DR**: Presents ByteSplat, a distributed training framework for 3D Gaussian Splatting that reduces communication bottlenecks. It fuses forward/backward kernels and performs gradient sparsity-based compression for inter-GPU transfers. Achieves up to 6.1x speedup on 8 GPUs with 65.8% lower inter-GPU communication volume.
* `serving` `kernel` [ServeTwin: A Benchmark-Validated Simulator for Distributed LLM Architecture Exploration](http://arxiv.org/abs/2610.02732v1)
  > **TL;DR**: Presents ServeTwin, a simulator for distributed LLM serving that uses analytical timing (iSTAGE) instead of hardware profiling to predict performance. It accurately reproduces serving benchmark behavior, showing a 3.6% mean error in predicting throughput-interactivity tradeoffs.
* `serving` `offloading` [WakeKV: Reactive, Reversible KV Residency for Heads That Change Their Minds](http://arxiv.org/abs/2610.02713v1)
  > **TL;DR**: Proposes WakeKV, a dynamic KV-cache policy that reactively offloads 'cooling' attention heads to CPU based on changing access patterns during generation. Improves throughput on Mistral-7B by reducing cache miss rates compared to static policies like SnapKV while maintaining quality on LongBench.
* `kernel` `hardware` [Annotation-Driven Migration of CUDA Programs to Tenstorrent Blackhole](http://arxiv.org/abs/2610.02658v1)
  > **TL;DR**: Investigates how to automatically migrate CUDA HPC kernels to the Tenstorrent Blackhole architecture. Proposes an MLIR-based compiler that uses declarative annotations to map compute and data movement across distributed cores. Achieves up to a 4.2x speedup for BF16 Gaussian elimination.

### 2026-10-01
* `MoE` `offloading` `serving` [MoE-CORE: Coordinated Expert Offloading and Residency for Memory-Constrained MoE Inference](http://arxiv.org/abs/2610.01950v1)
  > **TL;DR**: Tackles memory-constrained MoE inference by coordinating expert offloading and residency. Proposes MoE-CORE, which uses alternating buffers for prefill and a cache with routing-aware replacement/prefetching for decode. Achieves 38.0 ms mean TPOT vs. 1269.1 ms for vLLM Prefetch on DeepSeek-V4.
* `serving` `quantization` [ePACT: Energy-Performance-Aware Commitment Tracking for LLM Serving](http://arxiv.org/abs/2610.01784v1)
  > **TL;DR**: Addresses the cost of electricity procurement deviations during LLM serving with hourly commitments. Proposes ePACT, a two-level controller that dynamically adjusts serving capacity and GPU clocks to minimize asymmetric deviation cost. Reduces deviation costs by 73.8% while maintaining near-vLLM SLO attainment.
* `MoE` `training` `networking` [GPU-Initiated Communication: Dissecting Down to the Bone](http://arxiv.org/abs/2610.01380v1)
  > **TL;DR**: Dissects the performance of GPU-initiated communication for fine-grained tasks like MoE model training. Compares GPU-direct and CPU-proxy submission paths with minimal transports and industry libraries on modern NVIDIA platforms. Achieves 0.7 μs operation issue time and reveals a 59% NIC message rate drop at ~3000 active connections.
* `serving` `offloading` `MoE` [RapidMoE: Exploiting Cross-Asymmetry via Adaptive Residual Offloading for Large-Scale MoE Inference](http://arxiv.org/abs/2610.01265v1)
  > **TL;DR**: Addresses the inefficiency of serving large-scale Mixture-of-Experts models on heterogeneous CPU-GPU hardware. Proposes RapidMoE, a system using adaptive residual offloading to shift from expert-level to bit-level data handling and computation partitioning. Achieves up to 3.5x decoding speedup over SOTA offloading systems.
* `serving` `agent` [Serving a Revisable World: Versioned Execution for Interruptible Agents](http://arxiv.org/abs/2610.01160v1)
  > **TL;DR**: Addresses how LLM servers handle agent task revisions inefficiently via simple abort-and-restart. Proposes Retire, a control-plane with versioned execution that revokes obsolete work's authority while allowing state inheritance. Reduces revision-to-successor time-to-first-token by a median 17.1%.

### 2026-09-29
* `kernel` `hardware` `training` [RLX: A Unified Multi-Backend Tensor Compiler and Distributed Runtime in Rust](http://arxiv.org/abs/2609.37916v1)
  > **TL;DR**: Presents RLX, a unified tensor compiler and runtime for ML, to simplify the stack and improve performance. Combines compiler and runtime in Rust with a multi-backend IR. Outperforms PyTorch-MPS on all-MiniLM-L6-v2 (16.6ms vs 26.7ms at batch 32) and achieves 946,487 img/s training throughput on MNIST.
* `MoE` `serving` `networking` [Joint Effects of GPU Server Topology, Parallelism, and Congestion Control on MoE Inference: A Controlled Simulation Study](http://arxiv.org/abs/2609.37828v1)
  > **TL;DR**: Investigates how GPU server topology, parallelization strategy, and congestion control affect MoE model inference performance. Uses ASTRA-sim with NS-3 to simulate 32-GPU systems, revealing that exposed communication accounts for 89.9-95.8% of completion time, which is heavily influenced by the choice of collective algorithm and network configuration.
* `kernel` `quantization` `hardware` [FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have](http://arxiv.org/abs/2609.37693v1)
  > **TL;DR**: Investigates how to minimize low-precision GEMM operations for emulating FP64 arithmetic. Proposes a combinatorial program to select moduli and computation methods, deriving new FP6, FP8, and FP4 schemes. Achieves up to 83x speedup over native FP64 on Blackwell GPUs.
* `serving` `networking` `kernel` [SPLASH: Switching Parallel Layouts of Attention with Seamless Handoff for LLM Serving](http://arxiv.org/abs/2609.37626v1)
  > **TL;DR**: Explores how to dynamically switch LLM attention parallelization layouts during serving to handle varying workloads. Proposes SPLASH, a system that performs seamless, low-overhead (0.51% median) layout handoffs by exploiting decoupled KV cache and weight sharding. Achieves 1.3-1.73x throughput gains over fixed-layout deployments.
* `serving` `kernel` `diffusion` [DScale: Scaling Block-Diffusion Speculative Decoding with Adaptive Verification](http://arxiv.org/abs/2609.37532v1)
  > **TL;DR**: Proposes DScale, a system for block-diffusion speculative decoding that introduces path-aware tiling and dynamic verify-length allocation to reduce verification overhead. Achieves up to 48.8% higher throughput and 30.8-52.5% lower decode-step time compared to baselines.
* `hardware` `training` [MEDEM: Multi-Engine DL Accelerator Design Methodology](http://arxiv.org/abs/2609.37399v1)
  > **TL;DR**: Proposes MEDEM, a systematic methodology for designing multi-engine DL accelerators to handle heterogeneous workloads. It defines engine abstractions, co-designs instances, and selects combinations to minimize execution cost under a resource budget. Achieves up to 4.84x improvement in energy-delay product.
* `serving` `kernel` [vSkipper: Translating Dynamic Layer Skipping into LLM Serving Gains](http://arxiv.org/abs/2609.37062v1)
  > **TL;DR**: Presents vSkipper, a virtualization layer enabling dynamic layer-skipping techniques within modern LLM serving engines. It groups tokens by skip decision per layer, using routed execution for profitable cases. Integrated into SGLang, it reduces mean latency by 36.8% on GSM8K and increases throughput by 11.3% under saturation.
* `RL` `multi-modal` [CF-LoRA: Decoupled Factor Aggregation and Adaptation-Aware Client Clustering for Federated LoRA Fine-Tuning](http://arxiv.org/abs/2609.36986v1)
  > **TL;DR**: Addresses data heterogeneity in federated LoRA fine-tuning. Proposes CF-LoRA, which decouples the aggregation of LoRA factors and clusters clients based on adaptation patterns for personalized federated learning. Achieves highest average accuracy on 8 language and vision tasks compared to baselines.
* `training` `MoE` `networking` [Cobalt: Leveraging Expert Co-activation for Efficient Distributed MoE Training](http://arxiv.org/abs/2609.36959v1)
  > **TL;DR**: Addresses the communication and workload imbalance bottlenecks in distributed MoE training. Proposes Cobalt, a framework that co-locates frequently co-activated experts to reduce cross-node traffic and rebalances workloads. Achieves up to 2.41x speedup and reduces cross-node token traffic by up to 99.26%.
* `serving` `kernel` `networking` [Purlin: Separating Orchestration from the Datapath of Collectives](http://arxiv.org/abs/2609.36954v1)
  > **TL;DR**: Presents Purlin, a communication framework separating collective semantics, orchestration, and datapath. Uses the SNAC protocol and hardware-specific Atom primitives for flexible, efficient collectives. Achieves up to 5.14x lower latency and improves LLM serving throughput by up to 1.37x.
* `serving` `agent` `offloading` [Efficient Agentic LLM Serving over SSD-based Sparse KV Storage](http://arxiv.org/abs/2609.36938v1)
  > **TL;DR**: Presents Janus, a serving framework for agentic LLMs that use sparse attention and SSD-based KV storage. It decouples KV selection from inference via pre-computation and prediction to overlap SSD reads with model execution. Reduces time to first token latency by up to 3.69x compared to existing systems.
* `training` `RL` [Reshaping Rollout Workloads for Asynchronous RL Post-Training on Heterogeneous Accelerators](http://arxiv.org/abs/2609.36899v1)
  > **TL;DR**: Addresses scheduling for RL post-training rollouts across heterogeneous hardware. Proposes CadenceRL, which reshapes workloads via pacing and concentration with late-bound KV preparation. Improves decode throughput by up to 48% and reduces P95 trajectory latency by up to 64%.
* `quantization` `serving` [Replay the Curvature: Accurate and Scalable NVFP4 Quantization for Large Language Model Inference](http://arxiv.org/abs/2609.36654v1)
  > **TL;DR**: Proposes an accurate and scalable NVFP4 quantization method for LLM inference. Combines the Schur Replay scale-selection algorithm, which accounts for GPTQ interdependencies, with a memory-tiered execution infrastructure. Achieves 15.17x faster per-layer quantization time on a 397B model compared to ModelOpt.
* `diffusion` `serving` `kernel` [ParaAnya: Accelerating Parallel Diffusion Sampling with Plug-and-Play Output Caching](http://arxiv.org/abs/2609.36522v1)
  > **TL;DR**: Proposes ParaAnya, a plug-and-play output cache for parallel diffusion samplers to eliminate redundant computations on overlapping timesteps. Caches function evaluations and dispatches only new timesteps to GPUs. Achieves 1.30-2.43x speedup over uncached parallel samplers and reduces NFE by up to 70.1%.

### 2026-09-28
* `serving` [Beyond Energy: When Sustainability Dimensions Reshape LLM Serving Decisions](http://arxiv.org/abs/2609.35569v1)
  > **TL;DR**: Investigates how to jointly optimize LLM serving for sustainability across energy, carbon, water, and biodiversity. Proposes PRISM, a framework characterizing configuration vs. deployment impacts and balancing dimensions to minimize regret. Reduces median worst-case regret by 50.2% vs. baselines.
* `training` `MoE` `networking` [TopoEP: Topology-Aware Load Balancing for Expert-Parallel MoE Training](http://arxiv.org/abs/2609.35481v1)
  > **TL;DR**: Addresses load imbalance in MoE training caused by dynamic routing. Proposes TopoEP, a GPU-native, topology-aware load balancer that makes replication and rerouting decisions to minimize hierarchical communication costs. Achieves 6.2%-11.4% higher throughput on a 32-GPU cluster.
* `training` `sparse` [SOLO: Pretraining Billion-Parameter Language Models with Shared-Output Local Learning](http://arxiv.org/abs/2609.35440v1)
  > **TL;DR**: Proposes SOLO, a local learning method for pretraining LLMs without update locking by using a shared readout from the final layer. This allows for smaller activation memory per pipeline stage, achieving up to 1.44x higher throughput than pipeline backpropagation.
* `training` `edge` `networking` [Weaver: A System for AI-RAN Compute Sharing with Foundation Model Training](http://arxiv.org/abs/2609.35276v1)
  > **TL;DR**: Investigates how to harness spare GPU capacity in AI-RAN infrastructure for decentralized FM training. Proposes Weaver, a RAN-first system with compute-aware scheduling and a two-level elastic training framework. Achieves 2.1-3.7x training throughput improvement over baselines.
* `serving` `kernel` [WavePP: High-Throughput Pipeline Parallel LLM Prefill under Prefix Reuse](http://arxiv.org/abs/2609.35263v1)
  > **TL;DR**: Addresses how to improve prefill throughput in pipeline-parallel LLM serving systems under prefix reuse. Proposes WavePP, a runtime that overlaps request admission with execution and dynamically plans chunks to maximize pipeline utilization. Achieves up to 2.91x higher throughput compared to TensorRT-LLM.
* `edge` `GUI` `training` [EdgeCraft: Automated Model Crafting for Edge IoT](http://arxiv.org/abs/2609.35167v1)
  > **TL;DR**: Presents EdgeCraft, an LLM-driven system to automate the creation of deployable ML models for edge IoT from high-level intents. It uses a constraint-aware synthesis tree and a multi-fidelity verifier. Across 50 tasks, it found an SLO-feasible artifact for 45.
* `kernel` `RL` `training` [AReaL-TIK: Stateful Agentic Optimization of Unified RL Kernels through an Optimization IR](http://arxiv.org/abs/2609.35140v1)
  > **TL;DR**: Presents an agentic framework for optimizing unified RL training kernels to avoid numerical discrepancies between rollout and update phases. It uses an optimization IR to coordinate code modifications while preserving bitwise correctness. Achieves a 1.40x average speedup in phase latency across 15 model-GPU pairs.
* `kernel` `hardware` `training` [E3J: An Efficient and Open-Source Backend for Euclidean Equivariant Operations on GPU and TPU](http://arxiv.org/abs/2609.35099v1)
  > **TL;DR**: Presents E3J, an efficient JAX backend for Euclidean equivariant operations on GPUs and TPUs. Combines optimized CUDA/Pallas kernels with algorithmic improvements for tensor products and convolutions. Achieves over 80% of H100 memory bandwidth and up to 34% speed-up in MLIP simulations.
* `serving` `offloading` `kernel` [TempoKV: Timely Staging of LLM KV Caches for Memory-Semantic Flash](http://arxiv.org/abs/2609.35065v1)
  > **TL;DR**: Proposes TempoKV, a timing-aware staging layer for LLM KV caches in memory-semantic flash hierarchies. It delays resource commitment for reusable KV caches based on runtime retrieval estimates. Reduces protected fast-tier byte-time per request by up to 91% and p95 TTFT by up to 48% versus baseline.
* `inference` `kernel` `hardware` [Accelerator Choice Is Not Enough: AlphaFold2 Inference on Cloud TPUs](http://arxiv.org/abs/2609.34818v1)
  > **TL;DR**: Analyzes performance portability and software overheads for AlphaFold2 inference across CPUs, GPUs, and TPUs. Investigates JAX compilation time, batching (vmap), and multi-device parallelism (pmap). Finds TPU is 28x faster than GPU per chip, but default software setup leaves 7/8 of TPU slice idle.
* `diffusion` `kernel` `video` [WaveAlign: Cache-Aware Query-Row Scheduling for Sparse Attention in Long-Video Generation](http://arxiv.org/abs/2609.34814v1)
  > **TL;DR**: Proposes WaveAlign, a cache-aware query-row scheduler for sparse attention in long-video diffusion transformers. It reorders rows to increase K/V cache locality and reduce HBM traffic via pattern grouping and GPU-wave-aware sorting. Achieves up to 1.25x kernel speedup and reduces HBM traffic by 92.11%.
* `offloading` `kernel` `hardware` [Torch-PIM: Automated Profile-Guided PIM Offloading for PyTorch](http://arxiv.org/abs/2609.34657v1)
  > **TL;DR**: Presents Torch-PIM, a PyTorch compiler framework that uses profile-guided optimization to automatically decide which loop nests to offload to processing-in-memory hardware. It assesses work volume and memory boundedness from the MLIR lowering. Achieves up to 5.1x speedup on GPT-J-6B over CPU-only execution.
* `RL` `training` `kernel` [Nereus: Adaptive Parallelism for LLM Post-Training](http://arxiv.org/abs/2609.34645v1)
  > **TL;DR**: Investigates dynamic resource adaptation for RL post-training of LLMs on GPU clusters. Proposes Nereus, a cost-aware runtime that uses Elastic Model Units and a transition graph to reconfigure parallelism and GPU assignments online. Achieves 27.7% lower average step latency and 2.14-7.27x higher throughput vs. baselines.
* `agent` `edge` [AgentWare: Automating the Lifecycle of Agentic Applications across the Edge-to-Cloud Continuum](http://arxiv.org/abs/2609.34586v1)
  > **TL;DR**: Proposes AgentWare, an AgenticOps framework that automates provisioning, deployment, observability, and evaluation of distributed LLM-agent applications on the Edge-to-Cloud continuum. It enables automatic deployment and generates unified evaluation reports. Reduces manual effort for deployment and analysis in experiments.
* `serving` `agent` `RL` [Semantics, Workflows, and Infrastructure: Understanding Agent Serving at Production Scale](http://arxiv.org/abs/2609.34432v1)
  > **TL;DR**: Characterizes production-scale LLM agent serving by analyzing 11.7M requests. Examines task semantics, workflow patterns, and infrastructure demands from a trace of a 10k+ GPU platform. Identifies skewed session volumes and context reuse to guide efficient agent system design.
* `serving` `offloading` `quantization` [DPS: Dual-Mode Precision LLM Serving with Semi-Unified Memory](http://arxiv.org/abs/2609.34380v1)
  > **TL;DR**: Addresses how to adapt LLM serving to bursty workloads by making model weight memory elastic. Proposes DPS, a dual-precision system using Semi-Unified Memory to dynamically switch weight precision and repurpose memory for KV cache. Improves sustained throughput by 2.1-3.3x over a static baseline.
* `serving` `kernel` [Spexis: Speculative Lookahead Scheduling for LLM Inference](http://arxiv.org/abs/2609.34370v1)
  > **TL;DR**: Proposes a multi-GPU LLM inference framework, Spexis, that improves efficiency by introducing speculative parallelism as a new axis alongside pipeline/tensor parallelism. It uses lookahead scheduling to predict speculation quality and manage memory. Achieves up to 34% speedup over an optimized baseline on vLLM.
* `MoE` `serving` `networking` [VarioPath: Workload-Aware All-to-All Communication for PCIe GPU Clusters](http://arxiv.org/abs/2609.34340v1)
  > **TL;DR**: Addresses inefficient AlltoAllv communication for MoE model inference in PCIe GPU clusters. Proposes VarioPath, a scheduler combining an offline topology analyzer with an online demand-aware scheduler. Achieves average AlltoAllv speedups of 5.88x and reduces Qwen3 inference latency by up to 27.2%.
* `training` `sparse` [HyDra: Demystifying and Taming Dynamic Context Parallelism at Production Scale](http://arxiv.org/abs/2609.34318v1)
  > **TL;DR**: Addresses computational imbalance in long-context LLM training caused by dynamic context parallelism. Proposes HyDra, a load-driven scheduler with a nested parallelism engine to balance workloads. Achieves up to 2.48x higher throughput and reduces pipeline bubbles from 36% to 14% in production.
* `training` `kernel` `quantization` [Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training](http://arxiv.org/abs/2609.34272v1)
  > **TL;DR**: Investigates numerical instability in BF16 training with fused attention kernels. Diagnoses a broken conservation law in softmax gradients and proposes GProj, a rank-one correction method. Restores median query gradient error from 219% to 0.34% for a 4.7% time overhead, matching FP32 attention loss.
* `training` `MoE` `networking` [Arachne: Learning to Plan Parallel Training on Dynamic Heterogeneous Clusters](http://arxiv.org/abs/2609.34244v1)
  > **TL;DR**: Proposes Arachne, a learning-based planner for efficient parallel training on dynamic, heterogeneous GPU clusters. It reduces the search space by focusing on pipeline structure templates learned offline, achieving up to 84.5% higher throughput on dense models and 4.6x on MoE models.
* `training` `offloading` [SlideDP: Scaling Host-Resident LLM Fine-Tuning Across Multiple GPUs](http://arxiv.org/abs/2609.34162v1)
  > **TL;DR**: This paper tackles the host resource contention problem in multi-GPU, host-resident LLM fine-tuning. It introduces SlideDP, a synchronous data-parallel runtime that pipelines parameter delivery and gradient aggregation while managing a single host state. The system achieves geometric-mean throughput improvements of 1.46-2.64x over prior methods.
* `serving` `offloading` [Kafila: Serving Large Language Models on a Trusted Set of Heterogeneous Commodity Machines](http://arxiv.org/abs/2609.34045v1)
  > **TL;DR**: Proposes Kafila, a system for serving LLMs on a trusted set of heterogeneous commodity machines. It uses a planner to optimally partition the model based on device capabilities and a ring-based protocol for communication. Achieves up to 5.2x reduction in the slowest pipeline stage latency compared to an even model split.
* `agent` `kernel` [Argus: Agentic, Reference-Calibrated, Tree-Guided, System-Software-Level Bottleneck Localization](http://arxiv.org/abs/2609.35508v1)
  > **TL;DR**: Presents Argus, an LLM-based system for automated OS kernel bottleneck localization. It uses reference calibration and a tree-guided agent to pinpoint specific code paths from performance data. Reduces incorrect deep-path diagnoses by 19x compared to baseline while maintaining low diagnosis time (~31s).
* `agent` `storage` [Planarian: Managing Agent State with Statepoints](http://arxiv.org/abs/2609.35366v1)
  > **TL;DR**: Proposes Planarian, an agent runtime with state management using 'statepoints' to snapshot and restore both local and remote environment state. It introduces snapshots, rollbacks, and forks to enable error recovery and parallel exploration. Achieves task quality improvement of up to 15x with 3% overhead.
* `edge` `kernel` `offloading` [Dynamic Flow, Static Graph: KV Cache Reuse for Efficient LLM Serving on Mobile NPUs](http://arxiv.org/abs/2609.34727v1)
  > **TL;DR**: Proposes a system for efficient KV cache reuse on memory-constrained mobile NPUs. The design includes static graph computation, a hierarchical KV manager, and a pipeline overlapping KV operations with execution. Reduces time-to-first-token by 40-60% compared to baseline methods.

### 2026-09-27
* `kernel` `training` `sparse` [Validating Memory-Optimal Transformer Kernels on Real Hardware: From Formal Derivation to Measured Performance Across Two HPC Clusters](http://arxiv.org/abs/2609.33916v1)
  > **TL;DR**: Validates formally-derived, memory-optimal transformer kernels on HPC clusters. Measures performance of kernels for attention, MLP, and fused forward+backward passes against theoretical predictions. Reports a 2.5x speedup after fixing an atomic contention issue in a fused GPU kernel.
* `training` `agent` `RL` [QwenGyre: An Elastic Reinforcement Learning Framework for Training xLong-Horizon Agents](http://arxiv.org/abs/2609.33848v1)
  > **TL;DR**: Addresses training inefficiency for LLM agents on extreme-long-horizon tasks with high variance and trajectory redundancy. Proposes QwenGyre, an elastic RL framework with dynamic GPU reallocation and trajectory deduplication. Achieves up to 1.85x speedup over baseline methods.
* `serving` `offloading` `agent` [EfficientAgent: What Makes KV Cache Offloading Work for Concurrent Agents?](http://arxiv.org/abs/2609.33762v1)
  > **TL;DR**: Analyzes why KV cache offloading is inconsistently effective for concurrent LLM agents. Proposes EfficientAgent, which models the reuse working set to size a host tier and uses a runtime write-filtering policy. Cuts recomputed tokens by 93% and end-to-end time by 39% on SWE-bench.
* `kernel` `serving` [FoldAttention: Declared-Reference Softmax for Fast Decode and Deterministic Backward](http://arxiv.org/abs/2609.33410v1)
  > **TL;DR**: Presents FoldAttention, a softmax formulation that pre-declares a normalization reference for faster, more deterministic attention. The method gates KV cache reads and enables additive composition of partial results, achieving up to 3.09x faster inference on H100 while maintaining accuracy.
* `MoE` `offloading` `diffusion` [OLED-MoE: Accelerating MoE-Based dLLM Inference via Inter-Iteration Locality-Aware Expert Offloading](http://arxiv.org/abs/2609.33385v1)
  > **TL;DR**: Addresses high latency in MoE-based diffusion LLM inference due to ineffective expert loading. Proposes OLED-MoE, which uses confidence-guided inter-iteration expert retention and CPU-GPU cooperative execution instead of intra-iteration prefetching. Reduces time per output token by up to 7.93x and achieves near-full performance with only 40% expert GPU memory.
* `agent` `serving` `offline` [AgentLoop: Runtime Control of Slot-closed Execution Loops for Tool-augmented LLM Agents](http://arxiv.org/abs/2609.33315v1)
  > **TL;DR**: Investigates runtime inefficiency in tool-augmented LLM agents that continue executing after task completion. Proposes AgentLoop, a state-driven controller that verifies answer completeness using slot closure to limit iterations. Reduces total token cost by up to 88.44% and average service invocations by 76.85%.
* `serving` `MoE` `kernel` [CascadeEP: Asynchronous Expert Execution for MoE Prefill under Attention Imbalance](http://arxiv.org/abs/2609.33252v1)
  > **TL;DR**: This paper tackles the prefill latency problem in MoE serving caused by imbalanced attention computation across replicas. It proposes ASYNCEP, an execution engine with asynchronous expert processing, token streaming, and opportunistic weight fetching. It achieves up to 1.48x speedup in p95 time-to-first-token.
* `serving` `agentic` `kernel` [PackServe: SLO-Aware Request Scheduling for Agentic LLM Serving at Scale](http://arxiv.org/abs/2609.33224v1)
  > **TL;DR**: Presents PackServe, a scheduler for agentic LLMs that reduces GPU footprint while meeting token-level latency SLOs. It uses white-box latency models to pack requests, trading latency headroom for throughput. Deployment on 1000+ GPUs showed a 34.7% reduction in resource footprint.
* `kernel` `serving` `quantization` [MpFA: Hardware-Efficient Train-Free QK4V8 FlashAttention Kernels on Blackwell GPUs](http://arxiv.org/abs/2609.33135v1)
  > **TL;DR**: Presents MpFA, a training-free FlashAttention kernel for NVIDIA Blackwell GPUs using mixed-precision QK4PV8. The kernel employs rank-one smoothing compensation and optimizations for data movement and parallelization. Achieves 2.81x higher end-to-end throughput over a BF16 baseline for 128K contexts.
* `training` `RL` `kernel` [Splitting Prompt Prefill from Response Replay for Context-Parallel Long-Context LLM Post-Training](http://arxiv.org/abs/2609.33133v1)
  > **TL;DR**: Addresses the inefficiency of recomputing prompt KV states in RL-based long-context LLM post-training. Proposes AugTree, a context-parallel execution scheme that decouples prompt prefill from response replay and uses an online planner. Achieves up to 7.08× speedup in training step time.
* `serving` `kernel` `offloading` [SketchSSM: Write to the Full State, Read from a Compact Sketch](http://arxiv.org/abs/2609.33051v1)
  > **TL;DR**: Proposes SketchSSM to reduce state-read bottlenecks in hybrid-attention model inference. Uses a fixed basis to precompute outputs into a compact sketch, avoiding full-state reads per query. Achieves up to 7.78x kernel speedup and 10x reduction in state-access traffic.

### 2026-09-26
* `serving` `RAG` `agent` [Tessera: Demand-Driven KV Cache Management for Retrieval-Augmented LLM Serving](http://arxiv.org/abs/2609.32999v1)
  > **TL;DR**: Proposes Tessera, a disaggregated LLM serving system that uses retrieval as a control plane to manage KV cache for RAG and agent workloads. It coordinates caching and routing based on demand to enable reuse of recurring content. Reduces mean Time-To-First-Token by up to 3.6x over baselines while matching quality.
* `RAG` `agent` [Ask Without Telling: Local SLMs Consult Cloud LLMs Without Revealing Task Intent](http://arxiv.org/abs/2609.32642v1)
  > **TL;DR**: Addresses how to consult cloud LLMs for local SLMs without revealing user task intent. Proposes PriCon, an end-to-end framework that transforms the task via recoverable mathematical reformulation. Reduces cloud-side task-intent inference accuracy to near 0% while preserving utility.
* `agent` `RL` `training` [SCLATE: a Substrate for Continual-Learning Agent Training and Evaluation](http://arxiv.org/abs/2609.32391v1)
  > **TL;DR**: Presents SCLATE, an execution substrate for training and evaluating continual-learning agents by unifying event scheduling. It enables efficient multi-session rollouts with hybrid time compression and was used for post-training, resulting in a 16.7-point improvement in SWE-bench pass rate.
* `agent` `serving` [AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking](http://arxiv.org/abs/2609.32283v1)
  > **TL;DR**: Proposes AgentReplay, a trace record-and-replay framework for LLM agents to eliminate workload variation from different execution trajectories during serving system benchmarking. It forces recorded tokens and MoE selections during replay, enabling fair comparisons. Experiments show it eliminates variation that greedy decoding and length-wise replay cannot.
* `serving` `agent` `offloading` [RR-Evict: Fine-Grained Prefix Cache Eviction beyond LRU for Agentic LLM Serving](http://arxiv.org/abs/2609.32278v1)
  > **TL;DR**: Studies the problem of prefix cache eviction skew under LRU for LLM-based agents, causing high TTFT outliers. Proposes RR-EVICT, a fine-grained policy that evicts tail chunks from agents in round-robin. Reduces P99 TTFT by up to 75.4% versus LRU.
* `video` `diffusion` `networking` [SparSP: Exploiting Communication Sparsity for Sequence-Parallel Video DiTs](http://arxiv.org/abs/2609.32197v1)
  > **TL;DR**: Proposes SparSP, a communication system for scaling video Diffusion Transformer inference. It co-designs token placement, sparse KV routing, and asynchronous execution to exploit attention sparsity for reduced communication. Achieves 1.17-1.69x end-to-end speedup and 12.54-23.05% reduction in communication volume.
* `agent` `edge` `storage` [REBASE: Device-Cloud Experience Coherence for GUI Agents Across App Updates](http://arxiv.org/abs/2609.32130v1)
  > **TL;DR**: Proposes REBASE, a protocol to maintain GUI agent experience coherence across app updates via cloud replay and device verification with evidence-based patching. Reduces data transfer by 708x and restores success rate to match fresh experience after an episode.
* `edge` `kernel` `serving` [Empowering Hybrid Attention Models on NPUs](http://arxiv.org/abs/2609.32114v1)
  > **TL;DR**: Enables efficient hybrid attention LLM inference on edge NPUs. Proposes HA-NPU, a system with core-, operator-, and tensor-level dataflow reorganization for linear attention layers. Achieves 2.03x faster end-to-end latency and a 35.95x kernel speedup.

### 2026-09-25
* `serving` `multi-modal` `offloading` [EAServe: Encode-Aware Disaggregated Serving for Multimodal Large Language Models](http://arxiv.org/abs/2609.31551v1)
  > **TL;DR**: Addresses resource imbalance in the three-stage Encode-Prefill-Decode pipeline for multimodal LLM serving. Proposes EAServe with an encode-aware runtime for micro-batching and partial offload, and a configuration layer for GPU allocation. Achieves up to 4.3x higher goodput than NVIDIA Dynamo under SLO constraints.
* `agent` `serving` [Authority at Commit Time: Reject-and-Rerun Semantics for Governed Agentic Systems](http://arxiv.org/abs/2609.31490v1)
  > **TL;DR**: Proposes a commit-time protocol to ensure institutional authority for long-running enterprise AI agents by validating proposals against a current state snapshot before effect dispatch. The system uses dependency checks and semantic verification, with evaluation showing correct effect detection during reconciliation.
* `training` `storage` [Deduplication-while-Training: A Resilient Paradigm for Privacy-Preserving Cross-Client Deduplication in Federated Learning](http://arxiv.org/abs/2609.31262v1)
  > **TL;DR**: Proposes Deduplication-while-Training (DwT), a resilient paradigm for concurrent deduplication and model training in federated learning. Designs DwT-FL with a state-claim mechanism and dual-queue scheduling for online deduplication. Reduces failure recovery time by up to 93.04%.
* `serving` `agent` [DynBranch: Speculative Subgraph Reuse for Dynamic Agentic LLM Serving](http://arxiv.org/abs/2609.31047v1)
  > **TL;DR**: Proposes DynBranch for speculative subgraph reuse to break the branch-resolution barrier in agentic LLM workflows. A two-level controller runs predictable subgraphs early and reuses results, reducing mean latency by up to 32% over prior systems.
* `edge` `serving` `networking` [Predictive Rolling-Horizon Optimization for Commitment-Aware Model-Parallel Inference under Spatio-Temporal Edge Dynamics](http://arxiv.org/abs/2609.31018v1)
  > **TL;DR**: Addresses how to schedule model-parallel LLM inference on resource-dynamic edge systems while honoring service commitments. Proposes PROMISE, a predictive rolling-horizon optimizer using future workload estimates for scheduling. Achieves robust performance under diverse system scales and dynamics.
* `serving` `offloading` `quantization` [The KV Cache Is the New Memory Wall](http://arxiv.org/abs/2609.30854v1)
  > **TL;DR**: Analyzes the LLM inference memory wall, identifying the KV cache as the bottleneck at long contexts. Systematically evaluates KV cache compression techniques (quantization, eviction, paging, prefix caching, tiering) under a unified protocol. Derives arithmetic intensity models showing KV compression achieves speedups near the roofline bound when its traffic dominates weights.
* `training` `hardware` `storage` [Job Class Thermal Intent Aware Liquid Cooling Allocation for AI Data Centers](http://arxiv.org/abs/2609.30785v1)
  > **TL;DR**: Proposes Job-Class Thermal Intent (JCTI) to coordinate AI job scheduling with liquid cooling in data centers. Feeds job class and thermal signature from the scheduler to pre-stage coolant, reducing thermal lag. Achieves 56.4% fewer thermal violations and 60.2% less cumulative temperature overshoot.
* `RL` `agentic` [WeEnv: The Environment for Agentic Reinforcement Learning at WeChat](http://arxiv.org/abs/2609.30766v1)
  > **TL;DR**: Addresses the high environment tax in agentic RL, where environment management consumes most iteration time. Proposes WeEnv, a lifecycle solution for environment packaging, on-demand initialization, and elastic resource provisioning. Cuts environment's share of iteration time from 53.4% to 9.1%.
* `agent` `serving` `offloading` [ActKV: Efficient LLM Agents through Action-Guided KV Cache Management](http://arxiv.org/abs/2609.31395v1)
  > **TL;DR**: Proposes ActKV, a KV cache compression framework for agentic LLM inference, using action-guided eviction and confidence-driven budget allocation to reduce memory overhead. Achieves 3.97x higher token throughput while retaining 98.53% accuracy with only 25.98% of the original cache size.

### 2026-09-24
* `kernel` `serving` [KernelOPT: Dispatch-Aware Agentic Search for GPU Kernel Optimization](http://arxiv.org/abs/2609.30059v1)
  > **TL;DR**: Presents KernelOPT, a multi-agent system for optimizing GPU kernels in compiled models. It selectively targets Triton sub-kernels using five LLM agents and a four-gate verification cascade to re-stitch the model. Achieves geometric mean speedups of up to 1.40x over torch.compile.
* `kernel` `training` [KREX: Concurrent Kernel Benchmarking on Shared GPUs via Region-Granular Exclusivity](http://arxiv.org/abs/2609.30057v1)
  > **TL;DR**: Presents KREX, a runtime that enables concurrent GPU kernel benchmarking for LLM agent-driven optimization by enforcing exclusivity only in timing-critical regions. It achieves up to 3.4x higher benchmarking throughput with minimal p95 timing inflation (<3.9%).
* `serving` `multi-modal` [Cross-Model Autoscaling for Shared LLM Serving](http://arxiv.org/abs/2609.29160v1)
  > **TL;DR**: Presents TRE, a control-plane framework for autoscaling in shared LLM serving clusters. It introduces a calibrated Token Service Share signal to coordinate capacity reallocation across models under a fixed GPU budget. Reduces P95 latency by up to 79.0% compared to a state-of-the-art autoscaler.
* `agent` `serving` [MeshHeal: Two-Timescale Self-Healing for Gray Failures in Decentralized LLM Agent Networks](http://arxiv.org/abs/2609.29015v1)
  > **TL;DR**: Proposes a two-timescale self-healing framework, MeshHeal, for detecting and mitigating gray failures in decentralized LLM agent networks. It uses peer review for fast correction and ability-conditioned detection for slow agent exclusion/integration. Achieves 0.839 accuracy using 51k tokens per task, vs. 0.807 with 115k for a baseline.
* `serving` `kernel` `offloading` [When Fancy Eviction Fails: Rethinking Cache Replacement For LLM Prefix Reuse](http://arxiv.org/abs/2609.28870v1)
  > **TL;DR**: Investigates prefix-cache replacement policies for LLM inference with growing contexts. Analyzes production traces and finds LRU performs nearly as well as complex policies due to regular session pacing. Proposes enhancements like compute-aware partial eviction, achieving up to 40% of the performance of an optimal offline oracle.
* `kernel` `serving` `hardware` [KREX: Concurrent Kernel Benchmarking on Shared GPUs via Region-Granular Exclusivity](http://arxiv.org/abs/2609.30057v1)
  > **TL;DR**: Presents KREX, a runtime enabling concurrent kernel benchmarking for LLM optimization agents. Achieves exclusivity only for timing-critical regions, isolating CPU/GPU execution, while allowing concurrency elsewhere. Increases throughput by 3.4x with <4% p95 timing inflation for short kernels.
* `agentic` `kernel` `edge` [Hard Stop: Kernel-Level Preemption and Containment for Rogue Agentic Execution](http://arxiv.org/abs/2609.29808v1)
  > **TL;DR**: Presents a system architecture to prevent rogue agent actions by implementing out-of-band supervisory control and microsecond-scale kernel-level preemption. The proposed method achieves deterministic containment with a 4.8 μs median latency for interrupt handling.

### 2026-09-23
* `serving` `offloading` [The KV Cache Working Set: Online Capacity Planning for LLM Inference Systems](http://arxiv.org/abs/2609.27746v1)
  > **TL;DR**: Addresses how to determine the minimum KV cache capacity needed for a target hit rate in LLM serving. Proposes KVSET, an online analyzer using the Mattson stack algorithm to estimate working sets. Validation on production traces shows estimates closely match real deployments.
* `RL` `training` `kernel` [EBRL: Asynchronous Embodied RL by Multi-Grained Resource Management](http://arxiv.org/abs/2609.27547v1)
  > **TL;DR**: Improves resource utilization for embodied reinforcement learning, which involves LLM-based policies. Proposes EBRL, an asynchronous training system with a pipelined scheduler and fine-grained resource manager. Achieves 1.30-3.47x higher end-to-end rollout throughput than SOTA systems.
* `edge` `agent` [From PyTorch to the NPU: LLM-Agent-Driven Model Conversion Across Heterogeneous Inference Runtimes](http://arxiv.org/abs/2609.27249v1)
  > **TL;DR**: Presents an LLM agent-driven approach to automate AI model deployment across heterogeneous edge runtimes (e.g., OpenVINO, RKNN, TensorRT). It decomposes deployment into stages with runtime-specific knowledge injection. Successfully converted PyTorch models to target runtimes with a focus on FP16 deployment verification.
* `training` `storage` [LayerCheck: Adaptive Layer-wise Checkpointing for Large Language Model Post-training](http://arxiv.org/abs/2609.27193v1)
  > **TL;DR**: Proposes LayerCheck, an adaptive layer-wise checkpointing framework for LLM training. It selectively persists layers whose weight updates exceed a threshold, distributing I/O writes. Reduces total checkpoint size by up to 22.6x and end-to-end training time by 1.31x compared to state-of-the-art.
* `training` `offloading` [ZOCheck: CPU-Shadow Checkpointing for Zeroth-Order LLM Fine-Tuning](http://arxiv.org/abs/2609.27189v1)
  > **TL;DR**: Proposes ZOCheck, a fault-tolerant system for zeroth-order LLM fine-tuning that uses a CPU shadow process to asynchronously replay logged updates and materialize checkpoints, reducing checkpoint overhead by 219.7x and recovery latency by 1.55x.
* `serving` `offloading` `kernel` [xTier: Intelligent Tiering for CXL-Enabled Memory](http://arxiv.org/abs/2609.27266v1)
  > **TL;DR**: Presents xTier, a kernel-resident learned memory-tiering system for CXL-enabled servers. It uses eBPF and a quantized MLP to score pages at microsecond latency for optimal DRAM/CXL placement. At a 1:15 DRAM:CXL ratio, it is fastest in 14/18 configurations and moves 22% fewer pages.

### 2026-09-22
* `serving` `agent` [Crossflow: Prefill-Decode Elasticity for Agentic LLM Serving](http://arxiv.org/abs/2609.27085v1)
  > **TL;DR**: Introduces Crossflow, a system for elastic resource allocation between prefill and decode phases in agentic LLM serving to handle fluctuating demand. Key design is a short-lived, revocable lease from decode nodes to temporarily borrow capacity. Improves token throughput by up to 43.4% at high load and reduces mean TTFT.
* `serving` `offloading` [EMA: Elastic and Performance Transparent Memory Across GPUs](http://arxiv.org/abs/2609.27040v1)
  > **TL;DR**: Addresses GPU memory underutilization in multi-GPU servers during LLM inference. Proposes EMA, an elastic memory sharing system using prefetching to hide remote access latency and on-demand reclamation. Achieves up to 52% higher user throughput while maintaining baseline latency.
* `serving` `agent` `networking` [SARA: SLO-Aware Resource Allocation for Disaggregated Agentic LLM Services](http://arxiv.org/abs/2609.26763v1)
  > **TL;DR**: Presents SARA, an analytical framework for SLO-aware resource allocation in disaggregated LLM serving systems. It models the serving pipeline via queuing theory to optimize goodput under cost constraints. Achieves 26.6% higher goodput than baselines with SLO prediction errors below 5%.
* `serving` `edge` `networking` [DHSched: Stateless Control for Stateful Real-Time Avatar Serving](http://arxiv.org/abs/2609.26363v1)
  > **TL;DR**: Addresses the challenge of elastic control for long-lived, stateful avatar sessions during real-time serving. DHSched introduces a stateless control plane using generation-based ownership to manage session migrations and execution authority. Achieves 98.3 ms P99 latency for session creation and handles 9,927 migrations with zero dual-owner conflicts.
* `training` `networking` [Flux: Optimal Scheduling of Optical Circuit Switches for LLM Training](http://arxiv.org/abs/2609.25949v1)
  > **TL;DR**: Investigates the inefficiency of scheduling optical circuit switches independently of compute in LLM training. Proposes Flux, a scheduler that optimally provisions circuits by aligning reconfigurations with the workload's communication timeline. Reduces training iteration time by up to 10x and peak NIC buffer requirements by over 1000x.
* `video` `edge` `networking` [Lizard: Bandwidth-Adaptive Real-Time Video Analytics through Content-Aware Packet Discarding at Last-Mile Edge Routers](http://arxiv.org/abs/2609.25817v1)
  > **TL;DR**: Proposes Lizard, a system for real-time video analytics that addresses latency from bandwidth drops at edge routers. It uses content-aware RTP extensions and priority-based packet discarding to drop less important frame blocks. Achieves 53.2% lower latency and 27.1% higher accuracy.
* `hardware` `networking` `serving` [Co-Fabric: Breaking Host-Domain Boundaries for Unified xPU Interconnection](http://arxiv.org/abs/2609.25560v1)
  > **TL;DR**: Proposes Co-Fabric, a bus-based interconnect that breaks host-domain boundaries for unified xPU communication. Uses a streamlined 4-layer protocol stack and unified addressing to reduce latency and overhead. Achieves 30%-80% faster DeepSeek R1 inference and 50% lower inter-node latency vs. RoCE.

### 2026-09-21
* `serving` `quantization` [Who Pays for the KV Cache? Attributing Shared AI Inference Spend Across Kubernetes and LLM Provider Bills](http://arxiv.org/abs/2609.24991v1)
  > **TL;DR**: Investigates how to accurately attribute inference costs, specifically KV cache usage, in multi-tenant LLM serving. Proposes unalloc, a tool to join cost data from Kubernetes and API providers. In a vLLM-based scenario, different metering rules shifted a tenant's cost share by 12-14 percentage points.
* `serving` `edge` `hardware` [SPECTRA: Adaptive Execution of Speculative Decoding on a Runtime-Reconfigurable Tiled Architecture](http://arxiv.org/abs/2609.24847v1)
  > **TL;DR**: Investigates how to efficiently execute speculative decoding for LLM inference on resource-constrained edge devices. Proposes SPECTRA, a reconfigurable tiled architecture that dynamically adapts parallelism and compute modes between GEMV and GEMM. Achieves up to 2.09x speedup over fixed designs on an FPGA prototype.
* `serving` [Analytical Power-Aware Provisioning for Prefill-Decode Disaggregated AI Inference](http://arxiv.org/abs/2609.24639v1)
  > **TL;DR**: Develops an analytical framework for provisioning prefill-decode disaggregated inference systems under power constraints. Models serving capacity and power consumption based on workload distribution and hardware limits, capturing KV-cache coupling. Enables selection of deployments on the capacity-power Pareto front.
* `training` `RL` `networking` [Conduit: An Experience Data Plane for Distributed Reinforcement Learning](http://arxiv.org/abs/2609.24456v1)
  > **TL;DR**: Addresses the bottleneck of the experience data path in distributed reinforcement learning. Proposes Conduit, a framework-agnostic runtime with an Experience Data Plane for optimized experience placement and scheduling. Reduces exposed experience-path latency by up to 97% and scales to 1,024 GPUs.
* `kernel` `serving` `hardware` [Dissecting How Die Scaling Breaks GPU Fine-grained Scheduling](http://arxiv.org/abs/2609.24270v1)
  > **TL;DR**: Addresses performance degradation from GPU die-scaling asymmetries. Proposes a lightweight characterization method to uncover per-chip topology/memory affinity, enabling asymmetry-aware fine-grained scheduling. Improves multiplexed LLM inference performance by up to 14.3%.
* `training` [A principled approach for energy-efficient training via phase-aware GPU frequency tuning](http://arxiv.org/abs/2609.24205v1)
  > **TL;DR**: Addresses high energy consumption in AI model training due to pipeline bottlenecks. Proposes PAFT, a system that monitors training phases and dynamically reduces GPU clock frequencies during stalls to match bottlenecked devices. Achieves energy savings of up to 46% with an average overhead of 4%.
* `agent` `edge` [MCP-GRANITE Benchmark: GRANularity Interface TEsting for MCP-Based LLM Agents](http://arxiv.org/abs/2609.24161v1)
  > **TL;DR**: Investigates how tool-interface granularity affects the performance of MCP-based LLM agents in edge/IoT scenarios. Proposes the MCP-GRANITE benchmark to systematically evaluate different granularity levels. Results show a 4-tool interface improves task completion by up to 33.6% over baselines.

### 2026-09-18
* `training` `MoE` `kernel` [HyperParallel-FSDP: Topology-Aware Fully Sharded Training with Layout-Driven Muon on Ascend SuperPods](http://arxiv.org/abs/2609.21594v1)
  > **TL;DR**: Presents HyperParallel-FSDP, a system for topology-aware sharded training that introduces dual-mode DTensor execution and a cross-layer backward pipeline. On Ascend SuperPods, it sustains 421k tokens/s for a 505B MoE model, reducing mean step time by 29.7% vs. PyTorch FSDP2.
* `MoE` `kernel` `serving` [Weave: Fine-Grained Dynamic SM Scheduling in an MoE Megakernel for Compute-Communication Overlap](http://arxiv.org/abs/2609.21483v1)
  > **TL;DR**: Addresses resource underutilization during Mixture-of-Experts inference. Proposes Weave, a system with intra-kernel dynamic schedulers that partition SMs for communication and computation per layer. Achieves a 2.89x geometric-mean speedup for MoE layers over state-of-the-art baselines.

### 2026-09-17
* `serving` `diffusion` `networking` [PixelFlow: Token-Level Workload Management for Efficient Distributed DiT Serving](http://arxiv.org/abs/2609.20723v1)
  > **TL;DR**: Investigates how to efficiently serve Diffusion Transformers (DiTs) under latency SLOs. Proposes token-level workload management, partitioning requests into image tokens for fine-grained batching and GPU-group-based scheduling with communication-computation overlap. Achieves up to 2.8x higher goodput than state-of-the-art systems.
* `serving` `networking` [A Kubernetes-Native Request Router for Quality-Aware Inference Serving in the Computing Continuum](http://arxiv.org/abs/2609.20497v1)
  > **TL;DR**: Presents ASRB, a dynamic request router for Kubernetes to optimize ML inference serving across distributed infrastructure. It balances requests based on combined QoS metrics (latency, accuracy), adaptively controlling monitoring overhead. Achieves up to 70% lower monitoring cost and 10 ms lower mean response time versus SOTA.
* `training` `networking` [Accelerating Sharded Data Parallelism at Scale with Federated Learning](http://arxiv.org/abs/2609.20359v1)
  > **TL;DR**: Proposes hybrid algorithms (FL+FSDP, FL+HSDP) combining sharded data parallelism with federated learning principles to reduce communication overhead in large-scale LLM training. On 512 GPUs, achieves 8.04x faster data processing and 4.48x lower perplexity compared to baseline FSDP/HSDP.
* `training` `networking` [The Life of a Token: from Words to Bits on the Wire](http://arxiv.org/abs/2609.19924v1)
  > **TL;DR**: Investigates how tokenized text translates into network traffic patterns during large-scale LLM training. Uses analytical models and case studies to illustrate how model architecture and parallelism shape inter-accelerator communication. Provides quantitative characterization of network requirements for multi-accelerator training systems.
* `training` `edge` [Xronos: Heterogeneity-Aware Tensor Parallelism for Collaborative LLM Fine-Tuning on Edge CPUs](http://arxiv.org/abs/2609.19909v1)
  > **TL;DR**: Proposes Xronos, a heterogeneity-aware tensor parallelism framework for collaborative LLM fine-tuning on CPU-based edge devices. Uses lightweight profiling and optimized tensor partitioning to mitigate stragglers. Reduces fine-tuning time by up to 56% and device idle time by ~5.9x over SOTA methods.
* `training` `storage` `quantization` [Sketching the Error, Not the Product: Post Hoc Fault Recovery for Half Precision GPU Matrix Multiplication](http://arxiv.org/abs/2609.19758v1)
  > **TL;DR**: Presents FP-Sketch, a post-hoc fault recovery method for half-precision GPU matrix multiplication. It uses sum and moment sketches to detect and localize silent data corruption without kernel modification. It restores perplexity damage recovery on Llama-2-7B from 0.402 to 1.000 by adapting to run-time noise.
* `kernel` `quantization` `hardware` [Syndrome Decoding for Silent Data Corruption in Quantized Integer GPU Arithmetic](http://arxiv.org/abs/2609.19743v1)
  > **TL;DR**: Presents SProbe, a kernel for detecting and correcting silent data corruption in quantized integer GEMM operations on GPUs. Uses randomized Freivalds' algorithm and Reed-Solomon decoding for error diagnosis. Adds 30% throughput overhead while eliminating corruptions in an INT8 LLM.

### 2026-09-16
* `serving` `agent` `offloading` [Ask the Tool, Don't Guess: Agent Tool Calls Hold Their Progress, and the Serving System Should Read It](http://arxiv.org/abs/2609.18849v1)
  > **TL;DR**: Addresses the inefficiency of LLM agent serving where KV cache is held during tool calls. Proposes explicit progress reporting from tools to inform cache offloading decisions. Achieves a 20.7% reduction in p90 TTFT after a tool call compared to an LRU baseline.

### 2026-09-15
* `training` `networking` `hardware` [Nested Parallel von Neumann Architecture and Nested BSP](http://arxiv.org/abs/2609.16787v1)
  > **TL;DR**: Proposes a Nested BSP model and a corresponding Nested Parallel von Neumann Architecture for million-scale AI computing. The design advocates recursive nesting of parallel work phases and a unified, memory-semantic interconnect for peer-to-peer communication. Claims to enable scalable parallelism under a single system image.
* `training` `serving` [DeepShare: Assurance-Driven Deep Learning Job Scheduling for Multi-Tenant Clusters](http://arxiv.org/abs/2609.16682v1)
  > **TL;DR**: Presents DeepShare, a scheduler for multi-tenant GPU clusters that uses a continuous tenant-assurance signal to coordinate elastic quotas, preemption, and colocation. It improves average GPU utilization by 29.5% over baselines and reduces average queueing delay by 46%.
* `serving` `MoE` `agent` [PipeSwift: Revisiting Pipeline Parallelism for Large-Scale Completion-Oriented Agentic Serving](http://arxiv.org/abs/2609.16491v1)
  > **TL;DR**: Investigates how to optimize serving for LLM agents with completion time objectives. Proposes PipeSwift, a pipeline-parallel runtime with JCT-aware scheduling, improving the prefill-decode trade-off. Achieves up to 2.33x lower job completion time over vLLM on 360B+ MoE models.

### 2026-09-14
* `serving` `kernel` `RAG` [BOA: Beamwidth Online Adaptation for Filtered-ANNS on a GPU](http://arxiv.org/abs/2609.16175v1)
  > **TL;DR**: Addresses the inefficiency of using a fixed, high beamwidth for filtered approximate nearest neighbor search (ANNS) queries on a GPU. Proposes BOA, an engine that uses online beamwidth adaptation and overlapping multi-phase search. Increases throughput by 7x-12.5x while maintaining high recall (94.05%-99.96%).
* `training` `networking` `hardware` [Cnuas: A Software-Defined AI/HPC Rack-scale Emulation Platform and Hyperscale Data Center Facility Twin](http://arxiv.org/abs/2609.15889v1)
  > **TL;DR**: Presents Cnuas, a software-defined rack-scale emulation platform for AI/HPC systems. It uses functional emulation of OCP Open Rack v3 specs, including RDMA networking and GPU fabrics, for system-level software development. Enables experimentation with rack management and accelerator interfaces on commodity hosts.
* `training` `edge` `networking` [CIDERS: Cloud-Edge LLM Collaborative Learning via Accelerating Personalized Bilevel Optimization](http://arxiv.org/abs/2609.15664v1)
  > **TL;DR**: Addresses the challenge of balancing global model consensus with local personalization in cloud-edge LLM systems. Proposes CIDERS, a bilevel optimization framework and solver using consensus-variate correction and task-aware distillation. Achieves 3.1x and 1.7x gains on mathematical reasoning and code generation tasks.
* `serving` `MoE` `kernel` [DeepSeek-V4-Flash on AMD gfx90a: Correctness Recovery and Inference Performance Engineering](http://arxiv.org/abs/2609.15627v1)
  > **TL;DR**: Enables and optimizes inference for the DeepSeek-V4-Flash MoE model on AMD MI250 GPUs. Corrects a weight layout error and employs kernel-level optimizations like packed FP4 weights and INT8 quantization. Achieves ~74.5 tok/s decode throughput and ~2,234 input tok/s prefill speed on four GCDs.
* `hardware` `kernel` `training` [FlashGPU-sim: Enabling GPU Modeling for Modern Architectures and AI Workloads](http://arxiv.org/abs/2609.15311v1)
  > **TL;DR**: Presents FlashGPU-sim, an execution-driven GPU simulator for modeling modern AI workloads and architectures. It supports features like tensor cores and asynchronous data movement, with a Triton front-end. Achieves a 5.24% cycle-level MAPE accuracy and a 7.86x simulation speedup.
* `serving` `hardware` `kernel` [ETCInfer: An Energy-efficient Thermal-aware Cooling-joint Scheduler for LLM Inference in AI Datacenters](http://arxiv.org/abs/2609.15230v1)
  > **TL;DR**: Proposes ETCInfer, a joint cooling-computing scheduler for LLMs to minimize datacenter energy. It uses physics-informed models and a learning-based controller to adapt CRAC setpoints, GPU frequency, and micro-batch size. Reduces total job energy by up to 33.1% while keeping SLO violations below 0.7%.
* `serving` `offloading` [Shared KV Caching for Replicated 27B Inference: Correctness Failures and Performance Boundaries](http://arxiv.org/abs/2609.15021v1)
  > **TL;DR**: Investigates correctness and performance of shared host-memory KV caching for replicated LLM inference. Proposes validation methods and uses a modified vLLM with a packed-page patch and stream-correct pointer handling. Reduces median cross-replica time to first token from 92s to 0.79s for 256k inputs.
* `serving` `offline` [Agentic Autoscaling through Worker-Pool Orchestration for LLM-driven Text Classification in Cloud Computing Environments](http://arxiv.org/abs/2609.14898v1)
  > **TL;DR**: Proposes an agentic autoscaling framework for LLM-driven batch text classification. Uses a dynamic worker-pool orchestration with priority queues and real-time metrics to manage bursty workloads. Achieves high accuracy (e.g., 99.5% on SMS Spam) while improving resource efficiency over static allocation.

### 2026-09-13
* `serving` `networking` [CATS: A Carbon-Aware Task Simulator for Reducing AI Data Center Emissions](http://arxiv.org/abs/2609.14775v1)
  > **TL;DR**: Presents CATS, a carbon-aware task simulator for reducing AI data center emissions from inference workloads. It uses a trace-driven framework to evaluate spatial and temporal scheduling of tasks based on grid carbon-intensity. Achieves 38.4% CO2 reduction via spatial shifting vs. a speed-first baseline.
* `serving` `RAG` `offline` [TriCalRAG: A Three-Strategy, Retrieval-Augmented Benchmark for On-Premise LLM-Based Root Cause Analysis in AIOps](http://arxiv.org/abs/2609.14762v1)
  > **TL;DR**: Evaluates on-premise LLM serving for AIOps RCA to avoid cloud costs/privacy issues. Benchmarks vLLM-served models on a single GPU, comparing prompting strategies and quantization. Achieves 41x throughput scaling with batching and 20% latency reduction via 4-bit quantization without accuracy loss.
* `edge` `serving` `offloading` [MANE: A Multi-Path Adaptive Network for Edge Onloading of Deep Neural Networks](http://arxiv.org/abs/2609.14660v1)
  > **TL;DR**: Addresses how an edge server can efficiently serve multiple concurrent DNN inference requests without SLO violations. Proposes MANE, a framework with a multi-path tail model, joint distillation training, and a hysteresis-based scheduler. Achieves over 80% SLO satisfaction rate with up to 40 concurrent devices, versus baseline failures.
* `MoE` `serving` `offloading` [BigMoMo: Efficient Inference of Large-Scale MoE with Speculative Decoding on Mobile Devices](http://arxiv.org/abs/2609.14643v1)
  > **TL;DR**: Addresses slow MoE inference on mobile devices from fragmented expert offloading. Proposes BigMoMo, which uses speculative decoding to decouple expert transfers from execution for weight reuse and load-compute overlap. Achieves a mean 4.83x speedup over on-demand autoregressive offloading.
* `serving` `MoE` `offloading` [Physically Partitioned KVCache Format for CPU--GPU Load Balancing in MoE Inference](http://arxiv.org/abs/2609.14507v1)
  > **TL;DR**: Addresses CPU-GPU load imbalance during long-context MoE inference with KV cache spilling. Proposes InplaceKVCache, a physically partitioned KV format enabling dynamic load balancing via a four-region layout and WriteScope scheduler. Achieves 1.4×–2.5× speedup over baselines while supporting 1M-token contexts within 32GB VRAM.
* `training` `MoE` `offloading` [Flattening Every Memory Peak in Long-Context Mixture-of-Experts Training](http://arxiv.org/abs/2609.14306v1)
  > **TL;DR**: Addresses memory peak challenges in long-context MoE training via four memory-bounding schedules. Methods include pipelined expert dispatch, a ring-based projection, selective CPU offloading, and a pipelined optimizer. Increases trainable context length by 8-32x and throughput by up to 10.4x over FSDP2.
* `serving` `kernel` `networking` [OpWeave: Flexible Operator Disaggregation for Heterogeneous LLM Serving](http://arxiv.org/abs/2609.14237v1)
  > **TL;DR**: Presents OpWeave, a framework for operator-disaggregated LLM serving across heterogeneous devices. It uses an analytical cost model and regularity-aware planner to optimize operator partitioning and deployment. Achieves up to 1.89x lower serving cost compared to baselines while meeting latency SLOs.
* `edge` `kernel` `serving` [Partition-Aware Scheduling for Mobile Heterogeneous Inference Co-Execution](http://arxiv.org/abs/2609.14213v1)
  > **TL;DR**: Investigates how to schedule DAG-based inference on mobile heterogeneous platforms. Proposes an online iterative search framework that jointly optimizes operator partitioning, device assignment, and execution order. Achieves latency close to an offline optimal solution with scheduling overhead kept to a fraction of model initialization cost.
* `agent` `edge` [ECAS: An Edge-Controlled Agentic System for Validation-Gated Scientific Application Execution](http://arxiv.org/abs/2609.14211v1)
  > **TL;DR**: Presents ECAS, a system that separates LLM reasoning on the cloud from execution control on an edge agent to automate scientific computing. It uses validation-gated execution and edge-resident skills to ensure safety. Validation gating prevented all 3 target-scale failures in experiments.
* `agent` `RL` [LLM Agent Capabilities Should Follow Task Intent and Context Source](http://arxiv.org/abs/2609.14631v1)
  > **TL;DR**: Proposes IntentCap, a system that scopes LLM agent capabilities to the current task intent by composing authority from multiple context sources. It generates short-lived leases enforced by a deterministic checker. Blocks all tested security violations without rejecting benign actions.

### 2026-09-12
* `serving` `kernel` `training` [Affinity-Aware Sharding for Delayed Tensor Parallelism](http://arxiv.org/abs/2609.13846v1)
  > **TL;DR**: Investigates how to optimize model sharding for Delayed Tensor Parallelism (DTP) inference. Proposes an affinity-aware sharding method that co-locates KV heads and FFN neurons to maximize inter-device affinity. Reduces distillation steps by 33-50% compared to naive layouts for models like Qwen3-0.6B.
* `training` `kernel` [ForgeTrain: Forging Production-Grade Training Frameworks via Harness-Driven AI Development](http://arxiv.org/abs/2609.13645v1)
  > **TL;DR**: Presents ForgeTrain, a method to build specialized training frameworks per scenario via AI code generation to avoid the overhead of general-purpose frameworks. It uses a harness-driven approach with monotonic correctness relaxation. Achieves 4.7–33.2% higher Model FLOPs Utilization (MFU) compared to Megatron-LM.

### 2026-09-11
* `serving` `offloading` `kernel` [BOOST: Concurrent Access to Host Memory and HBM to Accelerate LLM Inference](http://arxiv.org/abs/2609.13592v1)
  > **TL;DR**: Proposes BOOST, a runtime system to accelerate LLM inference by enabling concurrent, bandwidth-proportional data access to both GPU HBM and host memory. It uses wave-aware page placement for static weights and KV cache management. Achieves 31% higher throughput and 4.3% lower TPOT compared to HBM-only serving.
* `training` `kernel` `networking` [mKernel: Fast Multi-GPU, Multi-Node Fused Kernels](http://arxiv.org/abs/2609.13585v1)
  > **TL;DR**: Addresses communication bottlenecks in distributed training. Proposes mKernel, a library of multi-GPU/Node fused kernels overlapping computation and RDMA at tile-level with adaptive SM partitioning. Achieves up to 1.88x speedup on Ring Attention.
* `kernel` `training` [PEAT: Pseudo-Error Assessment for GPU Kernel Validation in DNN Training](http://arxiv.org/abs/2609.13544v1)
  > **TL;DR**: Proposes PEAT, a framework for validating GPU kernel correctness in DNN training flows. Uses fault injection to profile and analyze differences between kernel implementations and golden references. Achieves lightweight inspection with 90% reduction in storage costs compared to exhaustive validation.
* `serving` `MoE` `offloading` [Dynamic HBM Repartitioning for Multi-Turn MoE Serving](http://arxiv.org/abs/2609.13537v1)
  > **TL;DR**: Addresses the problem of KV-cache eviction in multi-turn MoE serving due to static GPU memory partitioning. Proposes VAMP, a framework that dynamically repartitions HBM between expert weights and KV-cache using CUDA virtual memory. Reduces p90 TTFT from 26.1s to 1.10s (23.6x) while increasing throughput by 20.7%.
* `training` `RL` [Adaptive Phase-Switching for Communication-Efficient Federated LoRA Fine-Tuning](http://arxiv.org/abs/2609.13512v1)
  > **TL;DR**: Proposes ReverseAdaptive, an adaptive phase-switching method for federated LoRA fine-tuning to reduce communication costs. It switches aggregation phases based on relative loss improvement, achieving a 40.5% round-trip communication saving over FLoRA with minimal loss degradation.
* `serving` `kernel` [Dissecting GPU Utilization for LLM Inference on Nvidia Hopper](http://arxiv.org/abs/2609.12923v1)
  > **TL;DR**: Analyzes the misleading nature of single-metric GPU utilization for LLM inference. Proposes a multi-view profiling methodology using Nsight Compute to attribute utilization gaps to specific mechanisms like fragment fill and occupancy. Identifies that small-batch decode kernels on H100 achieve only 5-15% FP16/32 utilization due to small-row GEMMs.
* `training` `multi-modal` [4D Parallelism Unlocks Exascale Bayesian Neural Networks for High-Fidelity Atmospheric Modeling](http://arxiv.org/abs/2609.12815v1)
  > **TL;DR**: Investigates how to train a massive Bayesian Swin Transformer for atmospheric forecasting. Proposes a novel 4D-parallelism scheme combining domain-tensor and uncertainty parallel methods. Achieves a peak performance of 3.96 EFLOP/s and generates ensembles 3-4x faster than the current-best AI model.
* `serving` `kernel` [RoofLang: Enabling AI-Driven Architecting of LLM Inference Systems](http://arxiv.org/abs/2609.12551v1)
  > **TL;DR**: Proposes RoofLang, a DSL enabling architecture-level AI optimization of LLM inference systems with a verifiable mutation space, to overcome profiling-bound search limitations. Identified DeepSeek V4 designs achieving 3.5-39.5x higher throughput and an agent-discovered architecture improving throughput by up to 50.1%.
* `serving` `edge` `hardware` [HeatCache: Thermal-aware Energy-efficient LLM Inference Scheduling for Chassis-level Liquid Cooling in Sustainable Edge Server Rooms](http://arxiv.org/abs/2609.12449v1)
  > **TL;DR**: Addresses thermal throttling and energy waste in edge LLM inference at high ambient temperatures. Proposes HeatCache, a scheduler that uses AIO liquid cooling loops as a heat buffer and a thermal estimator (HeatiTS). Reduces computing energy by up to 18.0% and thermal-throttle exposure by 81.7%.
* `edge` `quantization` `serving` [HoliBench: A Cross-Platform Benchmarking and Deployment Toolkit for Foundation Models in CPS-IoT Applications](http://arxiv.org/abs/2609.12412v1)
  > **TL;DR**: Addresses the lack of deployment-aware evaluation for foundation models on edge/CPS-IoT devices. Proposes HoliBench, a toolkit for cross-platform benchmarking of accuracy, latency, and energy across devices, quantization levels, and backends. Quantization reduces latency up to 60% on devices with low-precision support.
* `serving` `kernel` [OneLA: Scaling Linear-Attention Decoding to Large Beams in Generative Recommendation](http://arxiv.org/abs/2609.12399v1)
  > **TL;DR**: Addresses the high memory and traffic overhead of large-beam decoding for generative recommendation with linear attention. Proposes OneLA, a framework using a shared prompt state and compact transition records with a fused GPU kernel. Achieves 1.54-2.46x faster decoding and reduced memory use.
* `serving` `kernel` `offloading` [ForgeMegakernel: A General Framework for Efficient Auto-Regressive Model Decode Megakernels](http://arxiv.org/abs/2609.12379v1)
  > **TL;DR**: Presents ForgeMegakernel, a framework to auto-generate high-performance, correct CUDA megakernels for auto-regressive LLM decoding. Uses a knowledge base of structural milestones and a test oracle to ensure correctness. Achieves 1.21x-1.54x speedup over baselines and up to 85.9% memory bandwidth utilization.
* `kernel` `training` `serving` [Unleashing the Power of Equality Saturation for Tensor Program Superoptimization](http://arxiv.org/abs/2609.12330v1)
  > **TL;DR**: Presents EqiForge, a tensor program superoptimizer using equality saturation to jointly optimize high-level algebra and low-level GPU execution. It automatically generates fused kernels, achieving up to 1.87x speedup over FlashAttention and 5.84x over torch.compile on transformer layers.
* `kernel` `training` `RL` [Argus: Orchestrating Cross-Layer GPU Performance Measurements around Semantic Regions](http://arxiv.org/abs/2609.12299v1)
  > **TL;DR**: Presents Argus, a system for automated, interference-aware performance measurement of semantic code regions on GPUs. It orchestrates compilation, execution, and profiling across backends using region identity. Improves a TinyLlama-1.1B decode kernel speed from 4.92 ms/token to 1.65 ms/token.

### 2026-09-10
* `serving` `offloading` `storage` [Building py-kvcache: A Performance Characterization of External KV Caching for vLLM with NVMe SSDs](http://arxiv.org/abs/2609.11744v1)
  > **TL;DR**: Presents py-kvcache, a system for external KV cache offloading to CPU/NVMe in vLLM. It optimizes I/O with async direct I/O, staging, and scheduler-aware preloading. Loading from disk is 2.0x faster than LMCache, and it performs within 4% of vLLM's native offload.
* `training` `kernel` `networking` [Entwine: Coordinating Tiled Computation and Fine-Grained Communication across GPUs](http://arxiv.org/abs/2609.11562v1)
  > **TL;DR**: Addresses limited computation-communication overlap in tiled tensor computations on GPUs. Proposes Entwine, which coordinates tile computation order, fine-grained SM-based communication, and resource allocation. Achieves a geomean speedup of 1.232x over cuBLAS+NCCL on tensor-parallel LLM workloads.
* `kernel` `training` [Taming Bitwise Behavior in GPU Kernels with Tensor Core: Black-Box Reconstruction, Compiler Enforcement, and Static Verification](http://arxiv.org/abs/2609.11356v1)
  > **TL;DR**: Addresses bitwise non-determinism in GPU kernels for ML, focusing on GEMM operations crucial for LLM training. Proposes a descriptor for reduction order, enforces balanced-tree compilation, and develops static equivalence checkers. Enables bitwise matching with cuBLAS while maintaining within 10% performance of free-order kernels.
* `serving` `MoE` [Phase-Decoupled, Model-Calibrated Power Control for Disaggregated LLM Serving](http://arxiv.org/abs/2609.11133v1)
  > **TL;DR**: Proposes a phase-decoupled, model-calibrated power controller for disaggregated LLM serving to convert SLO headroom into energy savings. It configures prefill and decode lanes independently with automatic latency-gated calibration. On an 8x B200 node, it achieves +20.4% tokens/J at +3.5% mean latency, a Pareto improvement over NVIDIA's Max-Q.
* `edge` `multi-modal` `offloading` [EMMI: Edge Multi-Modal Intelligence for Communication-Efficient MLLM Inference via Fused Representation Compression](http://arxiv.org/abs/2609.11058v1)
  > **TL;DR**: Presents EMMI, a system for MLLM inference on edge devices that reduces communication by fusing and compressing sensor data into a compact latent representation before offloading to a server. Achieves a 32x reduction in communication payload.
* `serving` `agent` `offloading` [Memory Compression for High-Fanout Agent Sandboxes](http://arxiv.org/abs/2609.11294v1)
  > **TL;DR**: Investigates the memory inefficiency of high-fanout AI agent sandboxes. Proposes AgentZip, a system that uses template-relative and cross-sandbox compression, prefetching, and LLM-waiting-period-aligned scheduling. Reduces sandbox-owned memory by up to 8.7x while limiting slowdown to 1.40x.

### 2026-09-09
* `kernel` `hardware` [PASCAL: A Phase-Aware Shared-Cache Model for Parallel Scans](http://arxiv.org/abs/2609.10515v1)
  > **TL;DR**: Investigates how to reduce cache misses and DRAM traffic in AI accelerators for parallel scan patterns like attention and GEMM. Proposes PASCAL, a phase-aware shared-cache model that predicts miss rates by modeling progress divergence across cores. Achieves a MAPE of 13.84% vs. 54.16% for SDCM.
* `agent` `serving` `offline` [Avatar: Toward Autonomous End-to-End Orchestration of Scientific Workflows using LLMs](http://arxiv.org/abs/2609.10509v1)
  > **TL;DR**: Investigates autonomous orchestration of scientific workflows using LLMs. Proposes Avatar, an actor-based architecture with pluggable decision policies (rule-based or LLM-backed) for an orchestrator, executor, and monitor. Achieves a 55% reduction in compute wastage and a 40% cut in GPU-busy time.
* `serving` `MoE` `diffusion` [Epoch: Compiling Diffusion Blocks for Sparse MoE Serving](http://arxiv.org/abs/2609.09748v1)
  > **TL;DR**: Presents Epoch, a system for efficiently serving MoE-based diffusion language models. It compiles a block plan for the iterative refinement process, optimizing expert routing and computation for live tokens. Achieves up to 2.7x speedup in end-to-end execution time compared to baseline systems.
* `edge` `serving` `quantization` [PELM: Power Efficient On-Device LLM Inference with Speculative Decoding and Dynamic Voltage Frequency Scaling](http://arxiv.org/abs/2609.09662v1)
  > **TL;DR**: Addresses power efficiency for on-device LLM inference under thermal constraints. Proposes PELM, combining DVFS with speculative decoding and variable verification depth to reduce computational workload. Achieves 52.4% energy reduction and 23.1% speedup while maintaining task accuracy.

### 2026-09-08
* `training` `networking` `sparse` [Tools-CC-Bench: a Benchmark Suite for Collective Communication with Compression in HPC and AI Workloads](http://arxiv.org/abs/2609.08739v1)
  > **TL;DR**: Measures the impact of communication compression on the performance of distributed HPC and LLM training. Proposes CC-Bench, a benchmark suite using declarative modeling and hardware monitoring to evaluate libraries. Reveals accuracy-performance trade-offs and bottlenecks on CPU/GPU clusters.
* `kernel` `serving` `sparse` [Sample-Guided Exact Top-K Selection for Long-Context Sparse Attention](http://arxiv.org/abs/2609.08450v1)
  > **TL;DR**: Addresses the inefficiency of exact Top-K selection in sparse attention for long contexts. Proposes a sample-guided selector that uses a fixed-stride view to propose a coarse boundary, certified by a full-row pass. Achieves a 1.55× geometric-mean speedup over the fastest baseline.
* `serving` `edge` `quantization` [A Measurement Study of LLM Inference Trade-offs Across Edge Continuum Hardware](http://arxiv.org/abs/2609.08307v1)
  > **TL;DR**: Presents a measurement study of LLM inference trade-offs on edge hardware. Benchmarks latency, energy, and accuracy of various models and quantization levels on a Jetson Orin and a near-edge server. Shows GPU-enabled server has lowest latency (4.8ms/token) but Jetson is more energy-efficient (5.8 Joules for 128-token output).
* `training` `networking` `MoE` [SemBridge: Compiling Consumer Observations into Cross-Stack Communication Plans](http://arxiv.org/abs/2609.08231v1)
  > **TL;DR**: Proposes SemBridge, a compiler that generates cross-stack communication plans to ensure correct consumer observations between distributed ML runtimes. A symbolic checker validates backend-neutral plans for CUDA/NCCL and CANN/HCCL. On a 1-GbE deployment, it reduces result traffic by >99.97% and increases throughput by up to 80.20% for MoE workloads.

### 2026-09-07
* `MoE` `serving` `kernel` [Analytical Resource Management for Fine-grained MoE Computation-Communication Overlap](http://arxiv.org/abs/2609.07536v1)
  > **TL;DR**: Proposes an analytical model for resource management to optimize computation-communication overlap in distributed Mixture-of-Experts inference. The method selects communication-CTA counts and resource partitions at launch time using a wave-quantized model. Achieves up to 4.22x speedup over baselines at the operator level.
* `training` [Parallelism Strategy Chaining for Fast Training Convergence](http://arxiv.org/abs/2609.07236v1)
  > **TL;DR**: Addresses the suboptimal time-to-perplexity of large language model training due to static parallelism strategies. Proposes CONA, an online method that dynamically switches strategies using a throughput and gradient-based surrogate metric. Achieves 1.4-9.6x faster convergence to target perplexity compared to state-of-the-art.
* `serving` `RL` `offloading` [Online Draft Co-Training for Speculative Decoding in Large-Scale, Long-Context RL Post-Training](http://arxiv.org/abs/2609.07108v1)
  > **TL;DR**: Presents an end-to-end system for online draft co-training to accelerate RL post-training for large, long-context models. Introduces extended zigzag ring attention for branch attention and TapChannel for cross-stage feature transport. Achieves substantial rollout speedups and strong scaling at 256K tokens.
* `serving` `edge` `offloading` [Unified AI Gateway: A Framework for Joint Model Routing and KV Cache Management](http://arxiv.org/abs/2609.06940v1)
  > **TL;DR**: Proposes the Unified AI Gateway for joint LLM model routing and KV cache management across edge and cloud. It performs online selection of model, execution site, and cache action, with background cache optimization. Achieves TTFT speedups of 1.25x-13.28x and input-cost benefits of 1.20x-6.16x.

### 2026-09-06
* `MoE` `serving` `offloading` [EStream: Fast and Memory-Efficient MoE Prefill through Expert Virtualization on Mobile NPUs](http://arxiv.org/abs/2609.06551v1)
  > **TL;DR**: Proposes EStream, a system for fast MoE model prefill on mobile NPUs using expert virtualization to handle dynamic routing and a UFS-NPU pipeline for memory-efficient expert loading. Achieves 2.25-27.57x speedup in time-to-first-token and reduces peak memory by 1.19-12.29x compared to baselines.

### 2026-09-05
* `training` `kernel` [Poseidon: DAG-Guided Parallelism Search for LLM Pre-Training on Heterogeneous Clusters](http://arxiv.org/abs/2609.06086v1)
  > **TL;DR**: Addresses inefficient parallelism search for LLM pre-training on heterogeneous clusters. Proposes Poseidon, which uses a DAG-based training time model and efficient search strategies including stage-level pruning and ridge-pattern mapping. Achieves up to 2.76x higher training throughput over SOTA.
* `offloading` `kernel` `serving` [AutoUVM: Automated Prefetching Framework for LLMs under UVM Oversubscription](http://arxiv.org/abs/2609.06172v1)
  > **TL;DR**: Addresses the performance overhead of GPU memory oversubscription for LLMs using NVIDIA UVM. Proposes AutoUVM, a framework that exposes tensor-level access information to drive fine-grained prefetching. Achieves an average 3.1x speedup over baseline UVM.

### 2026-09-04
* `serving` `kernel` [Adaptive Context Parallelism for Production LLM Serving](http://arxiv.org/abs/2609.04774v1)
  > **TL;DR**: Addresses the high computational cost of long-context LLM serving by proposing Vertumnus, a system with adaptive context parallelism, dynamic request routing, and a global prefix-cache. Achieves up to a 28.1% reduction in mean TTFT under high load.

### 2026-09-03
* `training` `kernel` [Every Kernel Is a Join: Automatic Multi-GPU Parallelism for AI Computations in Einsummable](http://arxiv.org/abs/2609.03905v1)
  > **TL;DR**: Automates distribution of AI computations (e.g., LLaMA transformer blocks) across multi-GPU servers without manual annotations. Models operations as tensor joins/aggregations and synthesizes topology-aware exchange programs. Achieves 8.97 ms geometric-mean runtime vs. 13.80 ms for hand-tuned PyTorch.
* `training` `inference` `kernel` [FlowTT: Exploiting Computation Flow Reuse in Irregular Tensor-Train Embedding](http://arxiv.org/abs/2609.03459v1)
  > **TL;DR**: Optimizes Tensor-Train embedding lookup by exploiting partial computation reuse. Proposes FlowTT, a GPU framework with flow-aware index grouping, fused execution, and persistent-thread scheduling. Reduces inference latency by up to 42.2% and training latency by up to 49.2%.
* `serving` `agentic` `networking` [Latency-Aware Orchestration for Multi-Agent LLM Workflows on Heterogeneous GPUs](http://arxiv.org/abs/2609.03335v1)
  > **TL;DR**: Proposes a prediction-guided runtime for multi-agent LLM workflows that forecasts execution metrics to optimize physical execution graphs. Achieves up to 36.8% reduction in end-to-end makespan compared to state-of-the-art schedulers on heterogeneous GPU pools.
* `edge` `inference` `networking` [Iapetus: Content-Aware Hierarchical Scheduling for Collaborative ViT Inference in LEO Satellite Networks](http://arxiv.org/abs/2609.03318v1)
  > **TL;DR**: Addresses efficient collaborative Vision Transformer inference in satellite edge networks. Proposes Iapetus, a hierarchical scheduler that performs content-aware token compression and adaptive layer offloading to balance latency, energy, and quality. Reduces mean latency by 53.0% and battery draw by 70.8% while achieving 91.6% task completion.

### 2026-09-02
* `edge` `serving` `networking` [AceSpec: An Asymmetric Edge-Cloud Collaborative Framework for Communication-Efficient LLM Inference](http://arxiv.org/abs/2609.02514v1)
  > **TL;DR**: Aims to reduce communication bottlenecks in edge-cloud speculative LLM inference over volatile WANs. Proposes AceSpec, which uses edge-side state caching and an asymmetric protocol to avoid pipeline stalls. Achieves a 3.52x throughput speedup and maintains performance with 50 Kbps bandwidth.
* `serving` `kernel` [MeanField Surrogate Modeling for Scalable Runtime Scheduling of Concurrent Heterogeneous AI Inference on Shared GPUs](http://arxiv.org/abs/2609.02109v1)
  > **TL;DR**: Addresses the high profiling cost for runtime scheduling of concurrent heterogeneous AI inference on shared GPUs. Proposes a MeanField surrogate model that predicts performance from local config and aggregate GPU state. Achieves high accuracy (R²≈0.96) with a linear empirical sample budget, enabling a GA scheduler that is 5× faster than exhaustive search.
* `RAG` `kernel` [RT-HiSS: Ray Tracing Accelerated High Dimensional Vector Similarity Searches](http://arxiv.org/abs/2609.01975v1)
  > **TL;DR**: Proposes RT-HiSS, a high-dimensional vector similarity search algorithm that leverages GPU ray tracing cores for fast index construction and search, followed by CUDA core refinement. Achieves up to 8.37× speedup over state-of-the-art GPU algorithms for exact nearest neighbor search.

### 2026-09-01
* `training` `edge` `offloading` [Just Talk Once: Communication-Efficient Split Federated LLM Fine-Tuning on Edge Devices](http://arxiv.org/abs/2609.01457v1)
  > **TL;DR**: Proposes L-shaped SFT, a federated LLM fine-tuning framework that eliminates bidirectional communication by supervising server-side activations with target embeddings. Allows one-shot client participation by caching activations. Reduces communication costs by up to 90% compared to baselines on heterogeneous edge devices.
* `multi-modal` `edge` `networking` [Contribution-Aware Bandwidth Allocation for Multimodal Split Learning](http://arxiv.org/abs/2609.01406v1)
  > **TL;DR**: Addresses inefficient bandwidth allocation for multimodal split learning at the edge. Proposes ModalShare, an allocator that uses server-computed Shapley scores to set per-modality keep-ratios under a fixed uplink budget. Improves accuracy by up to 15.4 percentage points on CREMA-D at 5x compression.
* `edge` `offloading` `serving` [mzCache: On-Device LLM Memory Management under Multitasking](http://arxiv.org/abs/2609.01338v1)
  > **TL;DR**: Addresses LLM inference latency degradation from memory eviction during app switching on mobile devices. Proposes mzCache, a system with fine-grained, GPU-CPU shared memory buffers and hybrid swap policies for concurrent eviction/restoration. Achieves 2.1-5.5× reduction in Time-to-First-Token.
* `serving` `RL` `MoE` [AInfer-PD: Communication-Safe In-Place Prefill-Decode Multiplexing for Distributed MoE Rollouts](http://arxiv.org/abs/2609.00993v1)
  > **TL;DR**: Addresses interference between prefill and decode phases in distributed MoE model rollouts for RL. Proposes AInfer-PD, a system that ensures communication safety for concurrent execution by coordinating collective order and isolating protocol state. Reduces rollout completion time by 18.0-35.3% over baselines.
* `training` `networking` [Characterizing the Scalability and Performance of Large-Scale AI Training Under Multi-Tenancy](http://arxiv.org/abs/2609.00817v1)
  > **TL;DR**: Characterizes scalability and interference of large-scale AI training jobs in multi-tenant HPC clusters. Evaluates performance up to 2400 GPUs using a benchmark suite across different parallelization strategies and interconnects. Quantifies communication overheads and job interference using a designed noise model.
* `edge` `offloading` `kernel` [mzCache: On-Device LLM Memory Management under Multitasking](http://arxiv.org/abs/2609.01338v1)
  > **TL;DR**: Addresses slow responsiveness in on-device LLM inference when multitasking causes memory eviction. Proposes mzCache, a system that uses fine-grained shared buffers and hybrid swap policies for elastic KV cache management. Achieves 2.1-5.5× reduction in Time-to-First-Token compared to storage-backed offload.

### 2026-08-30
* `serving` `agent` [Bridging Agent Semantics with Spot Capacity: An Elastic and Recoverable Service Model](http://arxiv.org/abs/2608.29581v1)
  > **TL;DR**: Proposes SemSpot, a semantics-aware service model for LLM agents to utilize spot capacity from inference platforms. It uses short-lived offers based on price and completion probability that agents select via task state. An audit of 1,535 agent cases shows varied cost and service-time tradeoffs.

### 2026-08-28
* `training` `RL` `MoE` [HARTS: Efficient Agentic Reinforcement Learning for Hybrid-Attention Models over Arbitrary Rollout Trees](http://arxiv.org/abs/2608.28158v1)
  > **TL;DR**: Presents HARTS, a system for efficient agentic RL training on hybrid-attention models by eliminating redundant computation in irregular rollout trees through joint scheduling and prefix compression. Achieves 4.81-4.87x speedup in forward/backward/gradient passes on SWE-bench workloads.
* `hardware` `training` `serving` [AI Hardware Accelerators for Large Language Models: Architectures and the Memory Wall](http://arxiv.org/abs/2608.28048v1)
  > **TL;DR**: Reviews AI hardware accelerators for LLMs, analyzing constraints via roofline models. Identifies the memory bandwidth as the decisive bottleneck, especially for autoregressive decoding. Compares architectures on compute, memory, energy, and scalability, finding domain-specific ASICs excel for high-volume workloads.
* `serving` `MoE` [Characterization of Request and Token Energy Costs for LLM Inference Workloads on GPU Platforms](http://arxiv.org/abs/2608.28044v1)
  > **TL;DR**: Characterizes the mismatch between token-based pricing and energy consumption in LLM inference. Proposes a decomposed energy model with fixed prefill/generation setup costs and marginal token costs. Shows increasing output length from 10 to 512 tokens reduces token energy by 10x on H200, but increases total request energy by 5x.
* `training` `MoE` `networking` [TerraceMoE: A Cost Model for Hierarchical MoE All-to-All Communication](http://arxiv.org/abs/2608.27874v1)
  > **TL;DR**: Presents a cost model for evaluating hierarchical two-hop dispatch to reduce slow-fabric traffic in MoE training. The model includes validation gates and routing constraints to screen communication-call trade-offs. For a specific geometry, it finds a corrected breakeven hierarchy ratio of 3.98 for the measured PyTorch implementation.

### 2026-08-27
* `training` `RL` `thinking` [Performance Foundations of Parallel & Distributed Reasoning Language Models](http://arxiv.org/abs/2608.27046v1)
  > **TL;DR**: This paper analyzes the massive computational demands of training Reasoning Language Models (RLMs) via RL-style post-training. It systematizes RL-for-LLM paradigms and develops a taxonomy of parallelism strategies for multi-model RLM training, aiming to provide guidelines for building scalable and cost-effective RLM systems.
* `serving` `training` `hardware` [Benchmarking Confidential Computing Performance on NVIDIA Blackwell GPUs](http://arxiv.org/abs/2608.26575v1)
  > **TL;DR**: Quantifies the performance overhead of confidential computing for LLM inference/training on NVIDIA Blackwell GPUs. Uses microbenchmarks to isolate costs from encrypted boundaries and NVLink traffic. Achieves 1-3% throughput overhead with optimized configuration, down from 30-40%.
* `serving` `MoE` `kernel` [VPP: Virtual Pipeline Parallelism for Efficient Chunked Prefill in Long-Context LLM Inference](http://arxiv.org/abs/2608.26523v1)
  > **TL;DR**: Proposes Virtual Pipeline Parallelism (VPP), a pipeline scheduling method for long-context LLM prefill that uses a virtual-stage layout to balance attention costs. VPP reduces pipeline bubbles from 6.4% to 0.1% on a 512K-token workload, improving throughput by up to 13.1% over prior methods.

### 2026-08-26
* `training` `agent` `offloading` [psRL: Efficient Training for Agentic AI via Training-Time Prefix Sharing](http://arxiv.org/abs/2608.25683v1)
  > **TL;DR**: Addresses the bottleneck of the update phase in agentic AI training by exploiting prefix redundancy across samples. Proposes psRL with novel workload scheduling and a dynamic KV cache manager for distributed training. Achieves up to 5.2x higher throughput compared to existing systems.

### 2026-08-25
* `serving` `offloading` `hardware` [FLINT: Efficiently Leveraging High Bandwidth Flash for Capacity-Scalable LLM Inference Acceleration](http://arxiv.org/abs/2608.25062v1)
  > **TL;DR**: Addresses the memory capacity constraint in LLM inference by using high-bandwidth flash (HBF). Proposes FLINT, a hardware substrate with a burst-buffer controller, phantom-plane refresh, and a read-only FTL for efficient weight offloading. Achieves 97% of HBF's peak bandwidth and hides flash latency, enabling larger models on capacity-limited accelerators.
* `edge` `serving` [Hydra: Phase-Aware Workload Characterization of LLM Inference across Edge SoC Generations, Backends, and Quantization Levels](http://arxiv.org/abs/2608.25053v1)
  > **TL;DR**: Investigates how backend, hardware, and quantization affect LLM inference latency and efficiency on edge SoCs. Presents Hydra, a framework for phase-aware workload characterization that fuses software timing with hardware telemetry. Analysis shows quantization reduces memory traffic and energy by up to a factor of two, but aggregate latency hides key deployment effects.
* `hardware` `serving` [Maia 200: A Software Defined Dataflow System for Large-scale AI Acceleration](http://arxiv.org/abs/2608.24664v1)
  > **TL;DR**: Presents Maia 200, a software-defined dataflow AI accelerator designed for high-throughput inference. The architecture shifts from thread-centric to data-movement-centric design with specialized memory engines. Achieves 10,145 Tflop/s FP4 performance within a 750W power envelope.
* `training` `networking` `edge` [SatDL: Jointly Optimizing Data Redistribution and Training for Satellite-Based Distributed Learning](http://arxiv.org/abs/2608.24516v1)
  > **TL;DR**: Seeks to minimize total learning time and energy for distributed ML training on satellite constellations with non-IID data. Proposes SatDL, a framework that jointly optimizes data redistribution and training by modeling transfer delay and convergence time. Reduces total end-to-end learning time by up to 18.6%.
* `training` `quantization` `sparse` [Compression Trinity: Exploring Sparsity, Quantization, and Low-Rank Approximations for LLM Compression](http://arxiv.org/abs/2608.24070v1)
  > **TL;DR**: Proposes Compression Trinity, a unified framework combining sparsity, quantization, and low-rank approximations for LLM pre-training and compression. Techniques include optimizer acceleration and dynamic/static masking to reduce computational cost. Achieves up to 1.85x faster convergence and 5.66% higher accuracy over SOTA compressed models.
* `RAG` `serving` [Analyzing and Reducing Search Quality Differences in Vector Similarity Search](http://arxiv.org/abs/2608.25185v1)
  > **TL;DR**: Addresses search quality disparities in vector similarity search, a key RAG component. Proposes RCheck, a runtime system that dynamically adapts per-query search effort to meet target recall. Increases queries meeting target recall by 8-47% at equivalent throughput compared to global tuning.

### 2026-08-24
* `training` `networking` `kernel` [ShardMeter: Sharded and Geo-Distributed Training Without the Guesswork](http://arxiv.org/abs/2608.23840v1)
  > **TL;DR**: Proposes ShardMeter, an analytical model to predict performance for sharded, geo-distributed training of transformers. It models tightly coupled factors like model size, GPU memory, and bandwidth to estimate runtime and cost. Predicts bottlenecks and identifies configurations 10x faster than exhaustive benchmarking.
* `serving` `offloading` `MoE` [Memory-Sovereign Inference: Output-Exact Execution Beyond Full Residency](http://arxiv.org/abs/2608.23805v1)
  > **TL;DR**: Proposes a falsifiable certification method for exact output in memory-constrained LLM serving, specifically for Mixture-of-Experts models. Validates a storage-backed inference system that correctly offloads experts, demonstrating exact results while staying within a 11 GiB host memory budget versus a 34 GiB full-residency requirement.
* `quantization` `inference` [FAMPWQ: Fisher Information-based Adaptive Mixed Precision Weight Quantization for Effective LLM Inference](http://arxiv.org/abs/2608.24945v1)
  > **TL;DR**: Proposes FAMPWQ, an adaptive mixed-precision quantization method that uses a novel Fisher information metric and a reinforcement learning allocator to assign layer-wise bit-widths for LLMs. Achieves up to 6.87% higher accuracy compared to baselines on commodity GPUs.
* `training` `networking` `sparse` [CED-EF: Compressed Exact Diffusion with Error Feedback for Multi-Agent Learning](http://arxiv.org/abs/2608.23013v1)
  > **TL;DR**: Proposes CED-EF, an exact diffusion method with error feedback for decentralized multi-agent learning under compressed communication. Achieves improved convergence with a stochastic term of O(σ/√(NK)) and reduces transient time dependencies on compression and network topology.

### 2026-08-23
* `edge` `offloading` `sparse` [NeuroPrefetcher: Storage-Aware Sparse LLM Inference via Delta Prefetching](http://arxiv.org/abs/2608.22643v1)
  > **TL;DR**: Addresses LLM inference when the model exceeds device memory by exploiting temporal locality in sparse MLP activation. Proposes NeuroPrefetcher, which uses a small predictor to prefetch only delta weights from storage. Achieves a 7.9-12.0x speedup over llama.cpp on edge hardware.
* `training` `networking` [Understanding the Synchronization Tax in GPU Scale-Up Domains](http://arxiv.org/abs/2608.22503v1)
  > **TL;DR**: Analyzes the performance penalty from GPU synchronization delays in large-scale ML training. Uses kernel tracing and extreme value theory to model the 'synchronization tax' caused by GEMM kernel time variation. Shows the tax consumes over 50% of communication time in an 8-GPU domain, limiting interconnect scaling returns.

### 2026-08-19
* `serving` `offloading` `storage` [The Lazy Pod That Lies: Deferred Cost and Failure Semantics of Lazy Container Image Pulling for Model Serving on Kubernetes](http://arxiv.org/abs/2608.19412v1)
  > **TL;DR**: Evaluates lazy container-image pulling for LLM serving on Kubernetes, assessing cost deferral and failure semantics. Compares eStargz and AWS SOCI systems, finding lazy pulling enables size-independent cold starts (17s vs. 575s eager) but introduces node-level cache exhaustion causing pod read failures under sustained load.
* `serving` `networking` `edge` [Pre-Compiled Pipeline Shards for Distributed LLM Inference on Intel AI PC Fleets](http://arxiv.org/abs/2608.19147v1)
  > **TL;DR**: Proposes a pipeline parallelism system for distributed LLM inference on Intel AI PCs. Splits models into pre-compiled shards and uses speculative decoding and request interleaving over a network. A 2-node pipeline serves 2 concurrent users at 1.79x the single-user throughput of the unsplit model.

### 2026-08-18
* `serving` `offloading` `storage` [Bounded-State Restoration: Decoupling Local Restore Capacity from External LLM State](http://arxiv.org/abs/2608.17826v1)
  > **TL;DR**: Proposes a method to decouple LLM state restoration capacity from local GPU memory by introducing a bounded restoration working set. The BSR technique installs state in chunks of size W, achieving a 64x external-to-local state ratio while reducing restore time-to-first-token from 43.1s to 17.6s.

### 2026-08-17
* `edge` `multi-modal` `MoE` [AdaSprite: Resource-efficient Online Co-Adaptation for V2I Systems Under Large-scale Data Drifts](http://arxiv.org/abs/2608.16188v1)
  > **TL;DR**: Presents AdaSprite, a system for resource-efficient online adaptation of Vision Mixture-of-Experts (V-MoE) models in vehicle-infrastructure (V2I) systems. The method combines cooperative elastic scaling and multi-level multiplexing to optimize DRAM usage and I/O. On a weak edge device, it supports 17 concurrent tasks (vs. 6 for baselines) and improves throughput by 2.1x.

### 2026-08-14
* `RL` `multi-modal` `training` [Rollplex: Cross-Phase GPU Spatial Sharing for Vision Language Model Post-Training](http://arxiv.org/abs/2608.14498v1)
  > **TL;DR**: Presents Rollplex, a runtime for vision-language model reinforcement learning post-training that enables cross-phase GPU spatial sharing. It overlaps prefix processing with rollout decoding via phase-aware memory management and parallelism-aware weight sharing. Achieves 1.23x-2.24x speedup over baselines on 32 H800 GPUs.

### 2026-08-13
* `serving` `offloading` `kernel` [vToken: Token-Level Virtualization for Reclaimable KV Caches](http://arxiv.org/abs/2608.13263v1)
  > **TL;DR**: Addresses intra-block fragmentation in KV cache management by proposing vToken, a token-level virtualization layer that decouples logical tokens from physical blocks for asynchronous repacking. Reduces retained KV blocks per request by up to 72.3% and improves throughput by 1.37x.

### 2026-08-11
* `serving` `edge` `offloading` [MemSpec: Memory-Aware Runtime for Adaptive Draft Scheduling in Speculative Decoding on Edge Devices](http://arxiv.org/abs/2608.10362v1)
  > **TL;DR**: Proposes MemSpec, a memory-aware runtime for adaptive speculative decoding on edge devices. It uses a predictor for draft effectiveness and a scheduler for proactive model loading to reduce switching overhead. Achieves 40.7% higher throughput over adaptive baselines on a Jetson Orin Nano.

### 2026-08-10
* `training` `RL` `edge` [Rethinking Factor Sharing in Federated LoRA: A Rank-Aware Adaptive Approach](http://arxiv.org/abs/2608.09742v1)
  > **TL;DR**: Investigates which LoRA factor (A or B) to share in federated fine-tuning of LLMs. Proposes FedAS-LoRA, which uses a Rank-Aware Shared-Subspace Sufficiency metric to pre-select the optimal sharing strategy. Improves downstream task accuracy by up to 4.0% across various data distributions.
* `serving` `kernel` [Depth-adaptive Inference of Looped Language Models via Continuous Depth Batching](http://arxiv.org/abs/2608.09444v1)
  > **TL;DR**: Enables efficient batching for looped LMs with adaptive depth. Proposes Continuous Depth Batching, which schedules individual loop iterations and boundary stages separately. Achieves 1.5-1.9x higher offline throughput and 45-90% lower latency versus baseline.
* `edge` `sparse` `kernel` [UnionSparse: An Index-Efficient Sparsity Framework for Low-Bit Sparse LLM Inference on Edge](http://arxiv.org/abs/2608.09291v1)
  > **TL;DR**: Addresses the bottleneck of sparse metadata overhead in quantized LLM inference on edge devices. Proposes UnionSparse, a framework combining index-efficient bitmap encoding and a custom SpMM kernel optimized for small batches. Achieves up to 3.46x speedup over cuBLAS Tensor Core under W4A4 quantization.
* `training` `kernel` `networking` [SwiftQK: Fast and Communication-Efficient Tensor Parallelism for Query-Key Normalization](http://arxiv.org/abs/2608.09160v1)
  > **TL;DR**: Addresses the communication overhead of Query-Key Normalization under Tensor Parallelism. Proposes SwiftQK, a persistent kernel that exchanges scalar statistics and overlaps P2P reduction with computation. Reduces QK-Norm latency by up to 93.9% and TPOT by 29.5%.

### 2026-08-08
* `RAG` `serving` `networking` [OpRAG: A Resource-Deterministic Runtime for GPU-Backed Multi-Stage RAG Workflows](http://arxiv.org/abs/2608.08340v1)
  > **TL;DR**: Presents OpRAG, a distributed runtime for multi-stage RAG workflows that models stages as resource-aware operators to reduce orchestration overhead. It lowers workflows into communication-aware graphs with overlapped execution, reducing end-to-end latency by 52-60% while maintaining recall.
* `RAG` `serving` [SAGE: SLO-Aware Adaptive Retrieval for Production RAG Systems](http://arxiv.org/abs/2608.08237v1)
  > **TL;DR**: Proposes SAGE, a system to dynamically adjust the number of passages retrieved per query in a RAG pipeline to meet latency SLOs. It uses lightweight features and imitation learning for an adaptive retrieval policy. Achieves 95% SLO compliance vs. 30% for best static baseline, with 36% lower P95 latency.
* `serving` `offloading` `kernel` [OasisKV: Scaling In-Decode KV Cache Beyond HBM with Lookahead Sparse Prefetching](http://arxiv.org/abs/2608.08097v1)
  > **TL;DR**: Addresses the memory bottleneck of KV cache in LLM inference. Proposes OasisKV, a system that uses lookahead sparse prefetching to keep only relevant KV entries in HBM, offloading the rest. Achieves 1.69x throughput over dense vLLM with <0.1 accuracy loss on reasoning workloads.
* `kernel` `edge` [Effect of Abstractions and Prompting Strategies on LLM-Guided High-Performance Optimizations](http://arxiv.org/abs/2608.08085v1)
  > **TL;DR**: Investigates if traditional code abstractions improve LLM-guided HPC optimization. Compares LLM performance when generating C code versus using high-level framework schedules on PolyBench. LLM-generated C code achieves better performance and validity rates than framework-based approaches.
* `training` `edge` [ZeroLock: Concurrent Memory-Efficient LLM Training via Modular Update Decoupling](http://arxiv.org/abs/2608.07974v1)
  > **TL;DR**: Proposes ZeroLock, a backpropagation-free fine-tuning algorithm that decouples model updates into independent chunks to break update locking. Enables concurrent training, reducing memory usage by 26.5% and improving throughput by 4.9% on edge devices in prototype evaluations.
* `training` `offline` `kernel` [ElastiCo: Elastic Configuration and Interference-Aware Orchestration for GPU Clusters](http://arxiv.org/abs/2608.07971v1)
  > **TL;DR**: Addresses GPU underutilization from rigid allocation of training and offline LLM inference jobs. Proposes ElastiCo, an orchestration framework using resource transformation, shadow pricing, and interference-aware co-location. Increases cluster throughput by 2.02x and GPU utilization from 25% to 46%.
* `training` `RL` [Directed Neuro-Symbolic Stochastic Execution for Verification of Distributed Parallel AI Programs](http://arxiv.org/abs/2608.07947v1)
  > **TL;DR**: Proposes DNSSE, a testing framework for distributed parallel AI programs that uses an LLM to guide schedule exploration with symbolic solving and stochastic mutation, targeting concurrency bugs. Increases branch coverage from 68.6% to 91.6% and detects 2.9% more bugs than baselines.

### 2026-08-05
* `agent` `kernel` `sparse` [SparseDitto: Customizing GPU Kernels for Different Sparsity Patterns with LLM-Based Agentic System](http://arxiv.org/abs/2608.05033v1)
  > **TL;DR**: Addresses the high GPU performance variability of sparse matrix kernels across different sparsity patterns. Proposes SparseDitto, an LLM-based agentic system that generates and verifies custom kernels for each matrix and operator. Achieves a geometric-mean speedup of 2.68x over cuSPARSE on an NVIDIA RTX PRO 6000 GPU.
* `serving` `networking` `quantization` [RAC: Reference-Aware Activation Compression for Communication-Efficient Split LLM Inference](http://arxiv.org/abs/2608.04991v1)
  > **TL;DR**: Addresses the communication bottleneck in split LLM inference for agents by proposing RAC, a reference-aware codec that compresses boundary hidden states using historical retrieval and quantization. Achieves 1.24-2.72x speedup in time-to-first-token and time-per-output-token ratios.
* `serving` `offloading` `edge` [AsymSpec: Efficient Cloud-Edge Speculative Decoding over Asymmetric Networks](http://arxiv.org/abs/2608.04974v1)
  > **TL;DR**: AsymSpec improves cloud-edge speculative decoding under constrained uplink bandwidth. It introduces an asymmetric verification protocol to minimize uplink data and a confirmed-prefix pipeline to hide verification latency. Achieves 2.82-28.03x higher output-token throughput versus baselines.
* `serving` `MoE` `offline` [AFD-Ledger: Deployment Provisioning for Attention--FFN Disaggregation](http://arxiv.org/abs/2608.04502v1)
  > **TL;DR**: Addresses whether AFD deployment provides higher throughput than collocated deployment for MoE models under constraints. Proposes AFD-Ledger, an analytical provisioning system with an execution model and bounded hardware search. Reduces deployment evaluations by 68.8%-83.5% while recovering the optimal deployment.
* `agentic` `serving` `hardware` [Architectural Implications of Agentic AI Workflows](http://arxiv.org/abs/2608.04458v1)
  > **TL;DR**: Characterizes the architectural bottlenecks of agentic AI workflows (fragmented, heterogeneous execution across CPU/GPU). Proposes Agora, a server prototype with dynamic CPU harvesting, GPU memory oversubscription, and role-based core pooling. Increases server throughput by 2.8x while preserving tail latency.

### 2026-08-03
* `serving` `quantization` `offloading` [Efficiency and Cost Alignment in Batched LLM Serving via Resource-Fair Scheduling](http://arxiv.org/abs/2608.02244v1)
  > **TL;DR**: Addresses resource unfairness in batched LLM serving where short requests are penalized by the long request's KV-cache cost. Proposes the ISJL scheduling algorithm to bound KV-cache disparity among co-batched requests. Achieves a 3/4 competitive ratio and balances throughput with cost alignment.
* `training` `kernel` [DEFT: Joint Task Placement and DVFS for Energy-Efficient Multi-GPU Runtimes](http://arxiv.org/abs/2608.02122v1)
  > **TL;DR**: Presents DEFT, an energy-aware scheduler for multi-GPU systems that jointly optimizes task placement and DVFS settings. It uses a cost model integrating execution time, data movement, and DVFS overheads. Reduces energy consumption by 14.8% and 4.8% on L40S and L4 GPUs while maintaining performance within 1.5%.
* `serving` `edge` `offloading` [Learning-Based Collaborative MEC for LLM Inference with Soft-Deadline Awareness via Transformer-Enhanced PPO](http://arxiv.org/abs/2608.02031v1)
  > **TL;DR**: Addresses scheduling LLM inference tasks with soft deadlines across collaborative mobile edge servers. Proposes a transformer-enhanced PPO algorithm to optimize task migration and minimize deadline extensions while respecting dependencies. Improves task completion rate by up to 20% over conventional PPO.
* `edge` `multi-modal` `serving` [TALSC: Timeliness-Aware Large-Small VLM Collaboration for Infrastructure-Assisted Autonomous Driving](http://arxiv.org/abs/2608.01998v1)
  > **TL;DR**: Proposes TALSC, a scheduling framework for infrastructure-assisted autonomous driving that balances the accuracy of large VLMs and the timeliness of small VLMs by modeling Age of Information. Uses a Lyapunov-based online algorithm, achieving a 12.6% improvement in Micro-F1 score.
* `serving` `offloading` `kernel` [Energy-Efficient LLM Serving via Disaggregated Attention--FFN and Flexible Frequency Scaling](http://arxiv.org/abs/2608.01891v1)
  > **TL;DR**: How to reduce LLM serving energy consumption via fine-grained frequency scaling. Proposes AFlex, a framework for disaggregated Attention/FFN serving with operator-level DVFS and an interleaved pipeline. Reduces energy per token by up to 49% over prior disaggregated serving while meeting SLOs.
* `serving` `multi-modal` [HorizonServe: Coordinating Request Scheduling with GPU Sharing for Omni-Model Serving](http://arxiv.org/abs/2608.01785v1)
  > **TL;DR**: Addresses GPU scheduling for omni-models with heterogeneous SLOs across shared backbone and divergent output stages. Proposes HorizonServe, coordinating request admission and GPU allocation via latency profiling and SM throttling. Improves SLO attainment by up to 7.0x and reduces first-response latency by 38.4-63.7%.
* `kernel` `training` `sparse` [LongCat Sparse Attention: Taming the Lightning via Streaming-aware Hierarchical Cross-Layer Indexing](http://arxiv.org/abs/2608.01662v1)
  > **TL;DR**: Improves the efficiency of sparse attention for long-context LLM training. Proposes LongCat Sparse Attention, a co-designed framework with streaming-aware, cross-layer, and hierarchical indexing. Achieves full-attention parity while enabling native training on one-million-token contexts and underpinning the 1.6T-parameter LongCat-2.0.
* `serving` `offloading` [Preserving Admission Responsibility in Multi-Tenant Large Language Model Prefix Caches](http://arxiv.org/abs/2608.01657v1)
  > **TL;DR**: Addresses the admission-responsibility gap in multi-tenant LLM prefix caching where one tenant's new KV blocks evict another's reusable state. Proposes PrefixShield, a caching system that meters block materialization and uses projected debt for eviction. Improves victim cache hit ratio by up to 79.95 percentage points over LRU at scale.
* `serving` `offloading` `RAG` [PrefixPlace: Provable Prefix Key-Value Placement for Large Language Model Serving under Heterogeneous Compute and Transfer Costs](http://arxiv.org/abs/2608.01655v1)
  > **TL;DR**: This paper addresses the challenge of optimally placing Prefix Key-Value (KV) caches for LLM serving under heterogeneous compute and network transfer costs. The proposed system, PrefixPlace, is an epoch-level planner that formulates placement as a facility-location problem, solved with an efficient algorithm. It achieves up to 40.4% materialization-cost savings over baselines in RAG workloads.
* `serving` `kernel` `RL` [Bole: Efficient Tree Speculation for Hybrid-Attention Language Models](http://arxiv.org/abs/2608.01651v1)
  > **TL;DR**: Presents Bole, a kernel-runtime co-design for efficient tree speculative decoding on hybrid-attention LLMs. It transforms the linear-attention recurrence for parallel node verification and losslessly encodes state updates to reduce memory. Achieves up to 4.72x higher throughput and 67.6% lower TTFT over baselines.
* `training` `kernel` `edge` [Meganeura: Portable GPU Training and Inference through Vulkan and Metal](http://arxiv.org/abs/2608.01563v1)
  > **TL;DR**: Investigates if a single compiler can span LLM training and inference on consumer GPUs. Presents Meganeura, a native compiler with a static graph and runtime for Vulkan/Metal. Achieves median valid training latency 1.8x PyTorch, with compilation in 0.1-2.4s vs. 6-96s.
* `agent` `training` `serving` [AtumAI: A Principled Framework for Agentic Generation of Datacenter Control-Plane Policies](http://arxiv.org/abs/2608.02569v1)
  > **TL;DR**: Presents AtumAI, an agentic AI framework for generating datacenter control-plane policies. Combines an LLM with a compiler for formal task specification and an evolutionary loop for search. The framework reduces policy onboarding from months to writing a description and generates policies outperforming expert baselines.

### 2026-07-30
* `serving` [Queue-Theoretic Admission Control for Multi-Tenant GPU Clusters](http://arxiv.org/abs/2607.28223v1)
  > **TL;DR**: Presents a queue-theoretic model for GPU cluster admission control to provide wait time bounds. Formalizes the problem as a multi-class, multi-resource queueing network and proves structural decomposition for workload quotability. Validation on Kueue shows the proposed model correctly identifies bottlenecks and Little's Law holds exactly.
* `serving` `offloading` `networking` [SmartGen: Seamless Disaggregated LLM Inference with Selective KV Cache Transfer](http://arxiv.org/abs/2607.28150v1)
  > **TL;DR**: Addresses the network bottleneck of transferring KV caches in disaggregated LLM serving. Proposes SmartGen, a KV cache transfer engine using profile-based proactive, parallel on-demand, and speculative transfer paths. Reduces time-to-second-token by up to 4.3x compared to full KV cache transfer.

### 2026-07-29
* `serving` `offloading` `kernel` [InferScale: GPU-Native KV Injection for Personalized LLM Serving](http://arxiv.org/abs/2607.27090v1)
  > **TL;DR**: Presents InferScale, a GPU-native system to reduce TTFT in LLM serving with persistent context by precomputing and injecting reusable KV cache entries for retrieved memories. Introduces Chunked RoPE for position embedding. Achieves 72-79% lower TTFT at k=50 retrieval compared to prefilling.
* `serving` `diffusion` `multi-modal` [ServerlessT2I: Efficient Text-to-Image Workflow Serving on a Serverless Platform](http://arxiv.org/abs/2607.26566v1)
  > **TL;DR**: Investigates how to efficiently serve dynamic text-to-image workflows on serverless platforms. Proposes ServerlessT2I, which decomposes workflows into model functions with per-model scaling and uses slack GPU memory for a fast data plane. Achieves 2x higher request rates or 3x lower GPU cost while meeting SLOs.
* `serving` `offloading` [DualDecoder: Accelerate Long Context LLM Inference by Predictive Prefetch](http://arxiv.org/abs/2607.26475v1)
  > **TL;DR**: Addresses GPU memory overhead from auxiliary states in sparse KV cache offloading for long-context LLM inference. Proposes DualDecoder, which uses speculative token-based prediction to prefetch critical KV entries, overlapping transfer with computation. Achieves up to 2.62x higher decoding throughput.
* `training` `serving` `networking` [StrataCL: Fabric-Native Communication Library for Production Supernodes](http://arxiv.org/abs/2607.26444v1)
  > **TL;DR**: Addresses communication bottlenecks in distributed AI training and inference across hundreds of accelerators. Proposes StrataCL, a fabric-native library with registration-on-allocation and workload-balanced NPU-core partitioning for direct buffer communication. Improves LLM inference throughput by 1.9x and reduces P99 TTFT by 2.2x on production workloads.

### 2026-07-28
* `training` `MoE` `networking` [Incast-Free MoE Rate-Based Scheduling](http://arxiv.org/abs/2607.26340v1)
  > **TL;DR**: Addresses the fabric oversubscription bottleneck in MoE training caused by round-robin scheduling. Proposes a proactive, rate-based fair scheduling framework to prevent exponential incast. Reduces Collective Completion Time and maintains near-100% link utilization in simulations.
* `serving` `kernel` `networking` [The Fabric Is the Cluster Driver: Cross-Layer eBPF Policies for GPU-CXL Fabrics](http://arxiv.org/abs/2607.26335v1)
  > **TL;DR**: Introduces fabric_ext, an eBPF-based middleware to optimize data movement for compute kernels (e.g., LLM prefill) across GPU-CXL fabrics. It compiles a semantic movement graph into verified eBPF programs for efficient dataflow. Demonstrates optimization for attention and FFN kernel streams in LLM serving.
* `serving` `MoE` `quantization` [Route-Block Membership Selects Packed-AWQ Arithmetic: A Controlled Single-Fixture Mechanism Study](http://arxiv.org/abs/2607.26316v1)
  > **TL;DR**: Investigates the causal impact of token-to-expert routing decisions on the exact arithmetic trajectory of packed AWQ kernels in MoE models. Uses controlled perturbations on a Qwen3-Coder layer to show routing alignment selects kernel execution path. Achieves bitwise equivalence by forcing a specific grid construction.
* `hardware` `inference` `kernel` [MDTransformer: A Hardware-Software Co-Design of Mode-Division Photonic Transformer Accelerator with Inverse-Designed Coherent Crossbar](http://arxiv.org/abs/2607.26016v1)
  > **TL;DR**: Proposes a photonic accelerator for efficient Transformer inference. Co-designs hardware using inverse-designed, mode-division optical components to create a compact tensor core for matrix multiplication. Achieves 63.6% power saving and 40.6% energy saving over a state-of-the-art photonic accelerator.
* `training` `networking` [PowerScale: Energy-Efficient Geo-Distributed Model Training with Federated Datacenter Power](http://arxiv.org/abs/2607.25650v1)
  > **TL;DR**: Addresses the energy inefficiency of geo-distributed LLM training. Proposes PowerScale, a hierarchical aggregation system using regional clusters and adaptive sync to reduce WAN communication. Achieves comparable accuracy while reducing energy consumption by up to 3.9x.

### 2026-07-27
* `serving` `edge` `networking` [Denial of Deadline: Network-Driven Accuracy Collapse in Distributed Inference Pipelines](http://arxiv.org/abs/2607.24692v1)
  > **TL;DR**: Investigates network-driven attacks on distributed ML inference pipelines with fast (edge) and slow (cloud) paths. Describes how burst requests cause resource contention, delaying slow-path results past deadlines and causing accuracy collapse. Demonstrates a p99 latency increase from 92ms to 2s, reducing object tracking quality by 7.0 HOTA points.
* `agent` `serving` `offloading` [SpecBox: Speculative Sandbox Scheduling for Efficient LLM Agent Serving](http://arxiv.org/abs/2607.23933v1)
  > **TL;DR**: Investigates how to reduce latency and memory overhead for LLM agents using external tools (sandboxes). Proposes SpecBox, a system that speculatively prewarms sandboxes based on intent prediction and optimizes data transfer. Achieves 2.9x lower P99 latency and 45.9% lower memory use.

### 2026-07-25
* `diffusion` `kernel` [X-Stage: An Overlooked Pipeline Stage for Communication-Computation Overlap in DiT Inference](http://arxiv.org/abs/2607.23264v1)
  > **TL;DR**: Addresses unpredictable communication backpressure in distributed DiT inference by modeling the post-issue 'X-Stage' pipeline. Proposes a Burst-Gap model to guide kernel redesign, enabling computation-communication overlap. Achieves up to 1.62x kernel speedup by restructuring fused kernels to place computation between remote-store bursts.
* `training` `kernel` [Libra: Taming Attention Workload Skew in Long-Context LLM Training with Bounded Sequence Pool](http://arxiv.org/abs/2607.23250v1)
  > **TL;DR**: Addresses load imbalance in long-context LLM training caused by skewed attention workloads in sequence packing. Proposes Libra, which groups sequences into fixed-size pools and uses variance-reduced placement to balance attention costs. Achieves up to 2.54x end-to-end throughput improvement over Ulysses.
* `serving` `networking` `offloading` [Gleam: Adaptive Network-Efficient CUDA API Remoting for Cross-Device GPU Sharing over LANs](http://arxiv.org/abs/2607.23115v1)
  > **TL;DR**: Proposes Gleam, a framework for network-efficient GPU sharing across LANs via CUDA API remoting. It reduces bandwidth via weight caching, uses asynchronous execution for latency, and dynamically schedules API remoting. Achieves up to 1.79x higher system throughput.
* `serving` `hardware` `networking` [Application-Driven Architecture Exploration for Cross-Layer Heterogeneous Systems](http://arxiv.org/abs/2607.23042v1)
  > **TL;DR**: Seeks to automate the design of cross-layer hardware systems for workloads like LLM inference. Proposes CHASE, a framework that decouples workload mapping and hardware optimization using a graph-based search and simulation. For LLMs, the resulting designs achieve a 2.12x geomean speedup while reducing cost and power.

### 2026-07-21
* `serving` `agent` [Keeping the Cache Warm Pays: Keepalive Economics for Agentic Workloads](http://arxiv.org/abs/2607.19214v1)
  > **TL;DR**: Proposes a client-side keepalive strategy to maintain LLM cache warmth during agentic workloads with long pauses, preventing costly prefix re-processing. Analyzes cost-optimal ping frequencies relative to provider TTLs. Achieves up to 12.5x cost reduction compared to idle baseline eviction.
* `agent` `serving` [ARBITER: Guarded Agentic Control for SLO-Oriented Kubernetes Remediation](http://arxiv.org/abs/2607.19182v1)
  > **TL;DR**: Presents ARBITER, a guarded control plane for SLO remediation in Kubernetes. It uses an LLM-backed planning harness with a finite action interface, deterministic checks, and safety gates to select and execute remediation actions. In evaluations, it correctly identified and targeted a downstream service for remediation where HPA failed.
* `serving` `kernel` [InstantInfer: Enabling Fast LLM Cold Start with Communicating Finite Automata](http://arxiv.org/abs/2607.18957v1)
  > **TL;DR**: Addresses slow LLM inference cold starts caused by sequential initialization and fine-grained I/O. Proposes InstantInfer, which uses a Communicating Finite Automata abstraction to safely refactor component execution for concurrency and I/O merging. Achieves up to 7.2x speedup in cold start time.
* `MoE` `training` `serving` [Searching for Plans You Can Actually Build: A Realizability-Aware Full-Space Optimizer for MoE Training and Serving](http://arxiv.org/abs/2607.18631v1)
  > **TL;DR**: Presents moefs, a full-space optimizer for MoE that ensures deployment realizability by co-optimizing parallelism, schedule, and kernels. It generates plans for both Megatron training and SGLang serving stacks. On 8x H800, the serving plan achieves a throughput ratio of 1.0304 vs. a hand-tuned baseline.

### 2026-07-20
* `serving` `offloading` [HyMCache: A KV Cache Framework for Multi-Turn LLM Serving with CXL-Hybrid Memory](http://arxiv.org/abs/2607.18141v1)
  > **TL;DR**: Addresses high cost of scaling KV-cache capacity for multi-turn LLM serving. Proposes HyMCache, a framework using CXL-hybrid memory (DRAM+SSD) with prefetching and write buffering. Achieves 3.0x higher throughput than LMCache under the same DRAM budget.
* `serving` `MoE` `kernel` [ExpertPlex: A High-Goodput Disaggregated Serving System for MoE LLMs with Adaptive Persistent Kernels](http://arxiv.org/abs/2607.18002v1)
  > **TL;DR**: Presents ExpertPlex, a disaggregated serving system for MoE LLMs to avoid resource mismatch and weight duplication. It shares experts across prefill/decode phases and uses adaptive persistent kernels for tile-granular scheduling. Achieves up to 2.01x goodput improvement over instance-level disaggregation.
* `training` `offloading` [AutoEncoder-Compressed Parallel Split Learning for Pre-trained Model Fine-Tuning](http://arxiv.org/abs/2607.17913v1)
  > **TL;DR**: Reduces communication overhead in distributed fine-tuning of foundation models on edge devices. Proposes AE-PSL, which uses a lightweight AutoEncoder and two-stage alignment to compress activations/gradients sent to a server. Achieves up to 7.7x communication reduction with minimal performance drop.
* `training` `quantization` [Mobius Learning: Cyclic Depth Folding in Transformers](http://arxiv.org/abs/2607.17843v1)
  > **TL;DR**: Proposes Mobius Learning, a training architecture using cyclic depth folding to reuse a single block group in different sequence positions. This reduces memory usage by storing only one block group per worker, achieving lower validation loss than a fixed-order looped model on a 124M parameter GPT-2.
* `training` `kernel` [A Training-Memory Regression in MLA Sequence Parallelism: Why Megatron-Core Forbids Absorption, and LAGA -- a Communication-Efficient Fix](http://arxiv.org/abs/2607.17644v1)
  > **TL;DR**: Investigates a memory regression when using the communication-efficient 'absorbed' form of Multi-head Latent Attention during LLM training. Proposes LAGA, which reconstructs per-head K/V locally from a gathered latent to retain communication savings. On 8x Ascend 910B, LAGA reduces collective communication by 1.98x and improves throughput by up to 1.24x.
* `agent` `offline` [TRIM: Reducing AI-Generated CodeSlop via Agent Trajectory Minimization](http://arxiv.org/abs/2607.18161v1)
  > **TL;DR**: Addresses the problem of redundant code (CodeSlop) generated by AI agents during iterative search. Proposes TRIM, an algorithm that minimizes agent trajectories to identify and remove functionally unnecessary edits. Reduces CodeSlop by 17.9%-32.9% with roughly half the validation cost of baselines.

### 2026-07-19
* `serving` `offloading` `agent` [Talaria: Session-Aware Serverless Serving of Hundred-Billion-Parameter LLMs](http://arxiv.org/abs/2607.17181v1)
  > **TL;DR**: Proposes Talaria, a serverless LLM serving system for agentic sessions that require session continuity. Jointly optimizes placement and admission to preserve KV cache locality during tool-using interactions. Reduces median session completion time by 5.3x and P95 by 2.6x for 100B+ parameter models.
* `edge` `serving` `networking` [LMEdge: QoS-Aware LLM Inference Orchestration on Edge Clusters](http://arxiv.org/abs/2607.17175v1)
  > **TL;DR**: Addresses efficient LLM serving on resource-constrained edge clusters. Proposes LMEdge, an orchestrator that uses ML predictors and a heuristic to solve a BILP problem for joint model-placement decisions. Reduces latency by up to 40% compared to baseline schedulers.
* `serving` `MoE` `edge` [OrderMoE: An expert similarity driven distributed edge MoE inference](http://arxiv.org/abs/2607.17154v1)
  > **TL;DR**: Addresses high communication costs for Mixture-of-Experts (MoE) model inference on edge clusters. Proposes OrderMoE, which groups similar experts and deploys them together, using a runtime algorithm to substitute remote experts with local ones. Reduces average latency by 53.6% and cross-server traffic by 66.7% with minimal quality loss.
* `edge` `multi-modal` `serving` [EdgeCoInfer: Hierarchical Collaborative Inference for On-Device Multimodal Large Models](http://arxiv.org/abs/2607.17143v1)
  > **TL;DR**: Proposes EdgeCoInfer, a framework for concurrent multimodal LLM inference on edge devices, combining inter-model module sharing and intra-model partitioning via hybrid evolutionary hierarchical reinforcement learning. Achieves 100% task completion rate and 76% system cost reduction.
* `hardware` `MoE` `serving` [ThAME: 3D Memory-Enabled Heterogeneous Accelerator for LLM Mixture of Experts](http://arxiv.org/abs/2607.17074v1)
  > **TL;DR**: Proposes ThAME, a 3D heterogeneous multi-chiplet accelerator for MoE LLM inference. It combines FeFET and DRAM memory chiplets with a co-designed compute mapping and a specialized Network-on-Chip to handle non-deterministic token routing. Achieves 15.7x speedup and 9.8x higher energy efficiency over SOTA.
* `agent` `training` `RL` [WAR: Workload-Aware Rollouts for Synchronous Agentic Reinforcement Learning](http://arxiv.org/abs/2607.17299v1)
  > **TL;DR**: Addresses the bottleneck of long-horizon rollout generation in synchronous agentic RL. Proposes WAR, a runtime system that combines suffix-based speculative decoding under low load and cache-aware scheduling under high load. Improves agentic rollout throughput by up to 1.6x.

### 2026-07-18
* `kernel` `training` `serving` [Technical Report: AI-Assisted Gated DeltaNet Optimization on NVIDIA Blackwell](http://arxiv.org/abs/2607.16831v1)
  > **TL;DR**: Explores AI-assisted GPU kernel optimization as a full systems problem, using the Gated DeltaNet model. The MSInfer submission optimized decode and prefill kernels for NVIDIA Blackwell, achieving a 1.58x speedup with latencies of 9.315μs (decode) and 239.48μs (prefill).
* `serving` `edge` [Roomie: Interference-Aware Colocation for Efficient Model Serving](http://arxiv.org/abs/2607.16784v1)
  > **TL;DR**: Proposes Roomie, an orchestration system for colocating DNN models on GPUs that predicts kernel-level interference. It uses offline kernel profiling and an occupancy-based analytical model for online prediction, reducing SLO violations (latency) by up to 3x compared to state-of-the-art.
* `edge` `quantization` `multi-modal` [Task-Oriented Communication with Hybrid-Precision Models](http://arxiv.org/abs/2607.16766v1)
  > **TL;DR**: Proposes a hybrid-precision task-oriented communication framework for edge inference to balance transmission, computation, and accuracy. Uses a binarized front-end on the device and a full-precision back-end on the server with channel-aware transmission and knowledge distillation. Achieves superior trade-offs on ImageNet compared to existing edge solutions.
* `serving` `storage` `networking` [Cold-Start Model Delivery in Kubernetes Inference Serving: An Empirical Study of OCI-Based Distribution and Its Integrity](http://arxiv.org/abs/2607.16596v1)
  > **TL;DR**: Studies model weight delivery as a bottleneck for Kubernetes-based LLM inference serving. Proposes and evaluates OCI-based distribution methods vs. traditional downloads, introducing node-cached image volumes. Achieves 208x faster warm replica startup (11.7s vs. 40.7 min) for a 70B model.
* `MoE` `edge` `networking` [AirMoE: Statistic-Augmented Over-the-Air MoE for Collaborative Intelligence](http://arxiv.org/abs/2607.16562v1)
  > **TL;DR**: Studies how to efficiently deploy Mixture-of-Experts models over bandwidth-limited wireless networks. Proposes AirMoE, a system that uses local feature retrieval for client selection and over-the-air computation for expert output aggregation. Reduces uplink traffic by 10x compared to baselines while maintaining performance.
* `serving` `kernel` [Roomie: Interference-Aware Colocation for Efficient Model Serving](http://arxiv.org/abs/2607.16784v1)
  > **TL;DR**: Addresses DNN inference interference from GPU colocation. Proposes Roomie, an orchestration system that uses kernel-level profiling and an analytical model to predict interference for online placement. Reduces SLO violations by up to 3x compared to state-of-the-art.

### 2026-07-17
* `agentic` `RL` [The Honest Quorum Problem: Epistemic Byzantine Fault Tolerance for Agentic Infrastructure](http://arxiv.org/abs/2607.16109v1)
  > **TL;DR**: Investigates how to achieve safety and liveness in BFT consensus with reasoning agents that may endorse invalid transitions. Proposes Epistemic BFT, adding separate fault budgets for invalid endorsements and degraded liveness. Derives quorum conditions and shows adding agents helps only if it reduces correlation of errors.
* `serving` `kernel` [Every Microsecond Matters: Achieving Near Speed-of-Light Latency in GPU Collectives](http://arxiv.org/abs/2607.16100v1)
  > **TL;DR**: Proposes low-latency GPU collective algorithms optimized for LLM inference, using barrier-free synchronization and symmetric memory. Achieves latency for small messages within 7% of the speed-of-light hardware lower bound, improving LLM token generation.
* `multi-modal` `RL` `training` [JoyNexus: Service-Oriented Multi-Tenant Post-Training for VLA Models](http://arxiv.org/abs/2607.16074v1)
  > **TL;DR**: Presents JoyNexus, a service-oriented system for multi-tenant post-training (SFT, RL) of Vision-Language-Action models. It decouples services into APIs with shared base models and introduces group batching for heterogeneous data. Reduces aggregate GPU time versus isolated execution via cross-tenant scheduling.
* `agent` `serving` `RAG` [Scalable LLM Agent Tool Access in the Cloud](http://arxiv.org/abs/2607.15593v1)
  > **TL;DR**: Presents a cloud gateway system for scalable LLM agent tool access via the Model Context Protocol (MCP). The design manages legacy service integration, tool recommendation, and session-aware routing. Reduces tool selection time by 8.9x and token usage by 23.8x while scaling to 3000+ tools.

### 2026-07-16
* `RL` `training` `MoE` [LongStraw: Long-Context RL Beyond 2M Tokens under a Fixed GPU Budget](http://arxiv.org/abs/2607.14952v1)
  > **TL;DR**: Enables RL post-training for million-token contexts under fixed GPU memory. Proposes an execution stack that evaluates prompts without autograd and replays short response branches sequentially. Achieves RL on 2.1M-token prompts with only a 0.21 GB memory increase per group size on 8 H20 GPUs.
* `video` `edge` `offloading` [CODA: Algorithm-Hardware Co-design for Edge Video Diffusion via NMP-Enabled Compute-Cache Operator Disaggregation](http://arxiv.org/abs/2607.14908v1)
  > **TL;DR**: Proposes CODA, an algorithm-hardware co-design to accelerate Video Diffusion Model inference on edge devices. It disaggregates and offloads cache operators to a near-memory engine to reduce PCIe overhead. Achieves up to 1.80x end-to-end speedup while preserving generation quality.

### 2026-07-14
* `edge` `kernel` `serving` [Cross-Core Inference Offload as an Operating-System Service on Dual-Core Microcontrollers](http://arxiv.org/abs/2607.12620v1)
  > **TL;DR**: Presents an OS service for cross-core inference offloading on asymmetric dual-core microcontrollers. Uses lock-free ring buffers in shared SRAM for zero-copy tensor staging and message passing between application and AI runtime cores. Achieves round-trip latencies of 15 µs typical and 81 µs worst-case.
* `edge` `kernel` `serving` [Inference Pipelines as Operating-System Objects: Priority Scheduling and Constant-Footprint Streaming for Microcontroller Neural Inference](http://arxiv.org/abs/2607.12614v1)
  > **TL;DR**: Presents an OS-level inference engine for microcontrollers that treats multi-stage pipelines as schedulable objects. Proposes a priority job scheduler and constant-footprint memory management for streaming execution. Achieves a frame time of 4.63 ms (215.8 FPS) for a face-detection pipeline, with constant 2,784-byte memory use.
* `edge` `kernel` `serving` [SynapticOS: An Inference-First Runtime Architecture for Neural Processing Units on Resource-Constrained Microcontrollers](http://arxiv.org/abs/2607.12606v1)
  > **TL;DR**: Presents SynapticOS, an OS runtime for efficient LLM inference on microcontrollers. It introduces a tensor-aware memory allocator and NPU abstraction layer for zero fragmentation and deterministic scheduling. Achieves constant-time allocation (~154 cycles) on an NXP MCXN947.

### 2026-07-13
* `serving` `kernel` `quantization` [Decomposing Runtime, Kernel, and Quantization Speedups via a Matched FP16 Intermediate: A Hardware-Conditioned Case Study on Four NVIDIA RTX A5000 GPUs](http://arxiv.org/abs/2607.11368v1)
  > **TL;DR**: Decomposes LLM serving speedups by isolating runtime from quantization/kernel gains using a matched FP16 intermediate. On four GPUs, the full 2.58x speedup is mostly attributed to runtime, with kernel/quantization contributing ≤1.5%. Quantization also extends concurrent user capacity 4x past a memory cliff.
* `hardware` `kernel` [GPU-Tile-Sim: A Tile-Centric GPU Simulation Framework for LLM Hardware-Software Co-Design](http://arxiv.org/abs/2607.11262v1)
  > **TL;DR**: Proposes GPU-Tile-Sim, a tile-centric GPU simulation framework for LLM kernel performance modeling. It models execution as a warp-level tile graph to capture dependency structures for co-design. Achieves high accuracy (MAPE 1.22%-8.71%) on A100/H100 for GEMM, attention, and inference workloads.
* `serving` `diffusion` `offloading` [Xema: Efficient Diffusion Serving through Fine-Grained Memory Management and Auto-Configuration](http://arxiv.org/abs/2607.11136v1)
  > **TL;DR**: Addresses GPU memory bottlenecks in diffusion model serving for high-resolution images and long videos. Proposes Xema, which uses trace-guided memory optimization for precise, interval-based offloading and a statically planned runtime. Achieves up to 3.7x higher SLO attainment and reduces planning time from hours to seconds.
* `serving` `agent` `networking` [[AAFLOW+] Stateful Operator Abstraction with Zero-Copy Distributed KV Cache Orchestration for Multi-Agent Workflows](http://arxiv.org/abs/2607.10987v1)
  > **TL;DR**: Addresses the inefficiency of repeated context recomputation in multi-agent LLM workflows. Proposes AAFLOW+, a system with stateful operators for zero-copy, distributed KV cache orchestration and transfer. Reduces Time to First Token by up to 50.2x and compute cost by 7.63x for 16-agent scale workloads.

### 2026-07-11
* `serving` `offloading` `networking` [Stateful Worlds, Stateless Elasticity: Exact-State Serving for Interactive World Models](http://arxiv.org/abs/2607.10389v1)
  > **TL;DR**: Presents Stateful Worlds, Stateless Elasticity, a system for live migration of interactive world models while preserving bit-identical state. It moves the multi-gigabyte KV cache across GPUs with a guarantee of exact-state transfer, achieving 92.1-94.8 Gb/s bandwidth and completing same-node migrations in 18.8 ms.
* `serving` `offloading` `edge` [Automated Tensor Scheduling for Hybrid CPU-GPU LLM Inference on Consumer Devices](http://arxiv.org/abs/2607.10183v1)
  > **TL;DR**: Proposes ATSInfer, a system for LLM inference on resource-constrained consumer devices that uses fine-grained tensor scheduling and load-aware dynamic transfer between CPU and GPU. Improves decode throughput by up to 3.29x compared to existing offloading systems.

### 2026-07-09
* `serving` `agent` [SMetric: Rethink LLM Scheduling for Serving Agents with Balanced Session-centric Scheduling](http://arxiv.org/abs/2607.08565v1)
  > **TL;DR**: Investigates LLM request scheduling for agentic workloads where high KV cache reuse creates load imbalance. Proposes SMETRIC, a session-aware scheduler that routes a session's first request for load balance and subsequent requests for cache locality. Increases cluster tokens-per-second by 10-34% over state-of-the-art schedulers while maintaining low latency.
* `storage` `hardware` `networking` [Who Needs DRAM? We Have Fiber](http://arxiv.org/abs/2607.08407v1)
  > **TL;DR**: Proposes Fiber Memory, an optical broadcast delay-line architecture using multi-core fiber to store and distribute large immutable data like LLM weights across accelerators. Eliminates redundant weight storage for 10,000 accelerators and reduces weight-delivery energy by over 70% versus HBM3e.
* `kernel` `hardware` [Empirical Analysis of GPU Frequency Behavior Under ML Workloads](http://arxiv.org/abs/2607.08307v1)
  > **TL;DR**: Investigates how GPU frequency scaling behavior under ML workloads violates the assumption of independent kernel latencies. Empirically analyzes frequency dependence on recent workload history (~80ms window). Challenges existing predictors and suggests kernel reordering could improve latency estimation and scheduling.
* `serving` `MoE` `multi-modal` [On the Limitations of Non-GPU AI Accelerators for Large-Model Inference: A Field Study of MoE and Multimodal Serving on Huawei Ascend](http://arxiv.org/abs/2607.08215v1)
  > **TL;DR**: Analyzes the real-world engineering challenges of serving large MoE and multi-modal models on non-GPU AI accelerators. Presents a field study of serving DeepSeek-V4-Flash models on Huawei Ascend using vLLM-Ascend, detailing required patches and system limitations. Quantifies integration effort and benchmark quality for reliable deployment.

### 2026-07-08
* `training` `quantization` `networking` [GIFT: Geometry-Informed Low-precision Gradient Communication for LLM Pretraining](http://arxiv.org/abs/2607.07494v1)
  > **TL;DR**: Proposes GIFT, a geometry-informed gradient scaling method that transforms gradients for low-precision communication. It uses a near-isotropic transformation to reduce quantization error, reducing Llama-600M pretraining time by 7.6% on 64 NVIDIA GH200 Superchips.
* `serving` `agentic` `RL` [Progressive Crystallization: Turning Agent Exploration into Deterministic, Lower-Cost Workflows in Production](http://arxiv.org/abs/2607.07052v1)
  > **TL;DR**: Addresses the high cost of repeatedly using LLM agents for similar tasks. Introduces a lifecycle that converts successful, repeated agent behaviors into deterministic workflows. Reduced per-incident agent costs by 70% and increased deterministic execution to 45% in production.
* `edge` `serving` `multi-modal` [Voltron: Enabling Elastic Multi-Device Execution of LLM Inference for Empowered Edge Intelligence](http://arxiv.org/abs/2607.07046v1)
  > **TL;DR**: Proposes Voltron, a framework for distributed LLM inference across multiple edge devices to overcome single-device resource limits. It enables elastic model execution by utilizing available local resources cooperatively. Achieves up to 16.5% higher accuracy than single-device models while meeting QoS.

### 2026-07-07
* `MoE` `serving` `networking` [UBEP: Re-architecting Expert Parallelism Communication Library for Production Superpods](http://arxiv.org/abs/2607.06202v2)
  > **TL;DR**: Addresses communication bottlenecks (execution serialization, synchronization overhead, load imbalance) for MoE inference on high-bandwidth superpods. Proposes UBEP, a communication library that optimizes All-to-All primitives. Reduces All-to-All latency by up to 52.4% and inference TPOT by up to 11.1%.
* `training` `sparse` [MatrixFSDP: communication-free matrix optimizers under ZeRO-3 parameter sharding](http://arxiv.org/abs/2607.05895v1)
  > **TL;DR**: Presents MatrixFSDP, a method to efficiently run matrix-based optimizers like Muon under ZeRO-3 without communication overhead. It introduces a novel sharding layout where one rank holds entire weight matrices, enabling local optimizer steps. Achieves a 54.6x reduction in optimizer-step latency over stock FSDP2-Muon on 8 nodes.
* `serving` `offloading` `MoE` [Think Before You Grid-Search: Floor-First Triage for LLM Serving](http://arxiv.org/abs/2607.05876v2)
  > **TL;DR**: Proposes Floor-First, a triage workflow for LLM serving that uses analytical modeling to estimate latency floors (based on HBM, FLOPs, network, KV capacity) instead of profiling. Applied to a 671B MoE model, it explains capacity limits and optimal layout choices (e.g., EP16+DP-attention achieves ~644 concurrent requests vs. TP16's ~70).

### 2026-07-06
* `serving` `RL` [Adaptive Inference Batching using Policy Gradients](http://arxiv.org/abs/2607.05272v1)
  > **TL;DR**: Investigates using RL for adaptive batching and routing in LLM inference serving. Trains REINFORCE and PPO agents on a simulator to create policies based on queue state and GPU availability. In multi-GPU routing, the learned policy achieves 3.5x higher throughput and 25% lower latency vs. heuristics.
* `kernel` `edge` `hardware` [Optimizing ML Workload Partitioning between CPUs and CIM Accelerators for Heterogeneous Computing](http://arxiv.org/abs/2607.05240v1)
  > **TL;DR**: Proposes an ILP-based workload partitioning framework for ML inference on heterogeneous CPU-Computing-in-Memory systems. The method minimizes latency by accounting for RRAM constraints, parallelism, and architectural effects. Achieves up to 30.9x speedup over CPU-only execution on an edge CPU.
* `MoE` `serving` `networking` [Communication-Aware Placement and Pruning for Efficient Mixture-of-Experts Inference](http://arxiv.org/abs/2607.05116v1)
  > **TL;DR**: Presents CAP, a framework for efficient distributed Mixture-of-Experts inference via communication-aware expert placement and pruning. It groups co-activated experts and prunes routes to optimize communication-computation trade-offs. Achieves 1.23x-1.86x throughput improvement over baseline placements.
* `serving` `edge` `offloading` [When Words Predict Workload](http://arxiv.org/abs/2607.04951v1)
  > **TL;DR**: Addresses the problem of unpredictable KV-cache and memory allocation spikes when serving LLMs on resource-constrained edge devices. Proposes a CPU-side Linguistic Resource Forecasting gateway that predicts problematic requests using text features and XGBoost to route them to more powerful remote servers. This reduced the operational misroute fraction to 0.087-0.095, an order of magnitude better than the baseline of 0.849.
* `training` `offloading` [Direct Model State Migration for Elastic Training of Large Language Models](http://arxiv.org/abs/2607.04749v1)
  > **TL;DR**: Addresses high latency of checkpoint-based state migration in elastic LLM training. Proposes ETC, a framework using direct peer-to-peer communication and locality exploitation to migrate model states. Reduces migration overhead by 2.33x to 6.37x compared to checkpointing.
* `serving` `kernel` `edge` [Elastic Gang: Per-Token Membership Change for a Hard-Barriered LLM Inference Gang Co-Scheduled with OS Processes](http://arxiv.org/abs/2607.04668v1)
  > **TL;DR**: Presents Elastic Gang, a scheduling mechanism for on-device LLM inference that allows core membership to change between tokens without deadlocks. Uses an ACK-latched epoch protocol to manage CPU cores dynamically. Increases general OS throughput by up to 1.75x at 25% inference duty cycle while maintaining inference performance.

### 2026-07-05
* `RAG` `storage` `offloading` [GORIO: GPU-Centered Remote I/O for Graph ANNS over NVMe-oF](http://arxiv.org/abs/2607.04415v1)
  > **TL;DR**: Proposes GORIO, a GPU-centric remote I/O system for graph-based ANNS in disaggregated storage. It enables GPU-driven page-miss generation and overlaps traversal with I/O via split-phase remote operations. Achieves 1.31x speedup over state-of-the-art remote-I/O for SIFT1M DiskANN.
* `serving` `diffusion` [Sangam: Efficiently Serving Diffusion LLMs with the AR Stack](http://arxiv.org/abs/2607.04206v1)
  > **TL;DR**: Investigates how to efficiently serve Diffusion LLMs (dLLMs) given their unique iterative denoising structure. Proposes Sangam, a hybrid serving system with a deficit token-budget scheduler for amortized stall-free execution. Reduces mean latency by 8-20% on prefill-heavy workloads compared to colocated execution.
* `serving` `offloading` [CoCoScale: Leveraging Layer-wise Scaling to Unlock the Potential of Online LLM Serving](http://arxiv.org/abs/2607.04181v1)
  > **TL;DR**: Investigates how to handle skewed workloads in online LLM serving. Proposes CoCoScale, a layer-wise scaling mechanism that elastically applies data parallelism to hot layers using idle resources. Reduces cold start latency by up to 99.3% and average latency by 28.1%.
* `MoE` `serving` `RL` [BrownoutMoE: Structure-Aware Expert Grouping for Efficient and Accurate LLM Web-based Services](http://arxiv.org/abs/2607.04164v1)
  > **TL;DR**: Proposes BrownoutMoE, a framework that uses reinforcement learning to reorganize experts into groups, balancing GPU utilization and accuracy for MoE LLM serving. Achieves up to 2.24x higher throughput with 71.4% less accuracy degradation compared to baselines.

### 2026-07-03
* `serving` `agent` `offline` [SPORK: Self-Speculative Forking to Accelerate Agentic LLM Inference](http://arxiv.org/abs/2607.03333v1)
  > **TL;DR**: Addresses idle GPU time during LLM agent tool calls. Proposes SPORK, a self-speculative forking controller that executes a forked probe to predict and dispatch tool calls early, overlapping with reasoning. Cuts P95 latency by 18% (131.9 to 108.1s) on GAIA benchmark with no accuracy loss.
* `training` `multi-modal` `kernel` [HyperParallel-Mpipe: A Composable Algebra System for Optimizing MLLM Training over Supernode Clusters](http://arxiv.org/abs/2607.03229v1)
  > **TL;DR**: Proposes a composable algebra system for optimizing training efficiency of multimodal large language models (MLLMs). The Mpipe scheduler uses a multimodal-aware heterogeneous parallel plan to remap modality-encoder computation. Achieves up to 2.70x speedup in small-scale training.
* `storage` `kernel` [Cross-IP Request Coalescing: Relocating the Fan-out Point in Virtualized I/O](http://arxiv.org/abs/2607.02969v1)
  > **TL;DR**: Addresses I/O overhead from multiple device interactions in virtualized AI workloads. Proposes cross-IP request coalescing, which submits multi-device I/O as a single compound request at the backend. Achieves up to 1.78x lower latency than the per-device baseline.
* `agent` `serving` `offline` [A Workflow-Aware Serving Layer for Agentic Applications](http://arxiv.org/abs/2607.02942v1)
  > **TL;DR**: Presents a system for serving agentic AI workflows (DAGs of LLM/tool calls). Dyserve formulates model/verifier selection as a priced ILP using offline profiles and dynamically adjusts workflow execution strategies under load. Achieves cost reductions while meeting latency SLOs.

### 2026-07-02
* `serving` `offline` `hardware` [WattGPU: Predicting Inference Power and Latency on Unseen GPUs and LLMs](http://arxiv.org/abs/2607.02391v1)
  > **TL;DR**: Proposes WattGPU, a model for predicting inference power and latency for LLMs on GPUs without profiling. Uses only public LLM metadata and GPU specs, enabling generalization. Achieves ≤13.5% median absolute error for power and ≤8.5% for latency on unseen GPU-LLM combinations.
* `serving` `offloading` [Towards Load-Aware Prefill Deflection for Disaggregated LLM Serving](http://arxiv.org/abs/2607.02043v1)
  > **TL;DR**: Presents a scheduler for disaggregated LLM serving that deflects prefill-phase requests to underutilized decode nodes by breaking them into chunks interleaved with decode steps. This eliminates inter-node KV-cache transfers and improves utilization. Achieves up to 81% reduction in P95 TTFT.
* `training` `MoE` [Mixture-of-Parallelisms: Towards Memory-Efficient Training Stack for Mixture-of-Experts Models](http://arxiv.org/abs/2607.01844v1)
  > **TL;DR**: Proposes Mixture-of-Parallelisms (MoP), a memory-efficient training stack for large MoE models. It combines specialized parallelism techniques and a novel optimizer strategy to optimize resource usage. Achieves 4.7x-8.2x higher throughput than FSDP2 and supports 1M token context length training.
* `serving` `offloading` `quantization` [Lynx: Progressive Speculative Quantization for accelerating KV Transfer in Long-Context Inference](http://arxiv.org/abs/2607.01831v1)
  > **TL;DR**: Proposes Lynx, a system for long-context LLM serving that reduces KV cache transfer time. It speculatively decodes using progressively transmitted, prioritized bitstreams (Anchor then Residual) of the KV cache. Achieves 1.43x faster Time-to-First-Token versus 8-bit quantization while maintaining BF16 accuracy.
* `training` `video` `kernel` [HCMS: Head-Chunked Multi-Stream Pipeline for Communication-Computation Overlap in Long-Sequence Parallel Attention](http://arxiv.org/abs/2607.01817v1)
  > **TL;DR**: Proposes HCMS to mitigate communication bottlenecks in all-to-all sequence parallelism for long sequences. Partitions attention heads into chunks and uses dual CUDA streams to overlap communication and computation. Achieves 10-17.5% speedup over Ulysses baseline for 31K-56K token sequences on video generation workloads.
* `training` `video` [Arachne: Orchestrating Cascades for Efficient Text-to-Video Model Training](http://arxiv.org/abs/2607.01701v1)
  > **TL;DR**: Presents Arachne, a training framework for text-to-video models that addresses data heterogeneity. It decomposes training into fine-grained cascades, orchestrating their execution with coordinated spatial/temporal optimization. Achieves up to 65% reduction in iteration time compared to baseline frameworks.
* `training` `sparse` `networking` [SCAPE: Accurate and Efficient LLM Training with Extreme Sparse Communication](http://arxiv.org/abs/2607.01678v1)
  > **TL;DR**: Addresses high communication costs in distributed LLM training. Proposes SCAPE, an optimizer that uses stable first-moment statistics to enable >90% gradient sparsification with overlapping synchronization. Achieves a 43.3% reduction in end-to-end pre-training time for Llama-500M while maintaining model quality.
* `training` [DeadPool: Resilient LLM Training with Hot-Swapping via Zero-Overhead Checkpoint](http://arxiv.org/abs/2607.01646v1)
  > **TL;DR**: Addresses high overhead and recovery latency from node failures in large-scale LLM training. Proposes DeadPool, a system using zero-overhead in-memory checkpointing and a hot-swapping protocol for node replacement. Achieves zero checkpoint overhead during error-free execution and recovery in under 40 seconds.
* `serving` `kernel` [OmniPilot: An Uncertainty-Aware LLM Inference Advisor for Heterogeneous GPU Clusters](http://arxiv.org/abs/2607.01579v1)
  > **TL;DR**: Addresses the challenge of selecting optimal serving configurations (GPU type, parallelism, precision) in heterogeneous clusters. Proposes OmniPilot, an advisor using a calibrated quantile cost model and an out-of-distribution abstention layer. Achieves 6.2% MAPE for throughput prediction and 95% top-1 configuration accuracy.
* `agentic` `edge` `multi-modal` [Embodied.cpp: A Portable Inference Runtime of Embodied AI Models on Heterogeneous Robots](http://arxiv.org/abs/2607.02501v1)
  > **TL;DR**: Investigates how to deploy embodied AI models on heterogeneous robots. Proposes Embodied.cpp, a C++ runtime with modular multi-rate execution and latency-first fused inference for edge devices. Reduces WAM block memory usage from 312.2 MiB to 88.1 MiB.

### 2026-07-01
* `RL` `training` [The Rollout Infrastructure Tax in Coding-Agent Reinforcement Learning](http://arxiv.org/abs/2607.01415v1)
  > **TL;DR**: Investigates the efficiency impact of execution infrastructure in coding-agent reinforcement learning. Compares four execution substrates (containers, sandboxes, Kubernetes, VMs) for running software rollouts. Finds up to 110x variation in cold-start latency and 1.8x spread in projected worker-hours.
* `agentic` `RL` `serving` [Next-Generation Agentic Reinforcement Learning Systems Enable Self-Evolving Agents](http://arxiv.org/abs/2607.01120v2)
  > **TL;DR**: Identifies the lack of systems support for self-evolving, large-scale agentic services. Proposes an agentic RL system architecture with a data protocol, data proxy, and control plane for continuous learning. Instantiates AReaL2.0 to enable policy updates from real workloads.
* `serving` `agentic` `edge` [ROSA: A Robotics Foundation Model Serving System for Robot Factories](http://arxiv.org/abs/2607.01088v1)
  > **TL;DR**: Examines efficient serving of robotics foundation model pipelines for factory fleets. Proposes ROSA, a robotics-aware system with shared GPU pools and factory-productivity-driven scheduling. Achieves up to 12.06x higher factory productivity over dedicated serving.
* `serving` `RAG` `agent` [HYPIC: Accelerating Hybrid-Attention LLM Serving with Position-Independent Caching](http://arxiv.org/abs/2607.01299v1)
  > **TL;DR**: Presents Hypic, a system for serving hybrid-attention LLMs that enables position-independent caching (PIC) for prompt segments. It introduces a segment-cumulative transition operator for linear attention and seam recomputation for full attention. Reduces time-to-first-token by 2.45x on average.
* `diffusion` `serving` [Accelerating Discrete Diffusion Models with Parallel-In-Time Sampling](http://arxiv.org/abs/2607.00773v1)
  > **TL;DR**: Presents a parallel-in-time sampling algorithm to accelerate discrete diffusion models. Leverages the τ-leaping algorithm's continuous-time form and Picard iteration for parallel execution. Achieves up to 7-9x runtime speedup and reduces NFE by 50% with maintained quality.
* `serving` `offloading` `kernel` [MosaicKV: Serving Long-Context LLM with Dynamic Two-D KV Cache Compression](http://arxiv.org/abs/2607.00760v1)
  > **TL;DR**: Addresses the high memory cost of KV cache in long-context LLM serving. Proposes MosaicKV, which dynamically compresses the KV cache across both sequence and channel dimensions using fine-grained sparsity. Reduces memory usage by 3x and achieves up to 7.3x higher throughput with minimal accuracy loss.
* `MoE` `serving` [ELDR: Expert-Locality-Aware Decode Routing for PD-Disaggregated MoE Serving](http://arxiv.org/abs/2607.00466v2)
  > **TL;DR**: Proposes ELDR, an expert-locality-aware router for prefill-decode disaggregated MoE serving that assigns decode requests to balance load and minimize expert loading costs. Uses offline K-means and online locality-band routing to reduce median TPOT by 5.9-13.9% over load-balancing baselines.

### 2026-06-29
* `edge` `inference` `networking` [SubEdge: A Subscriber-Centric Edge Computing Subsystem in 6G Networks for AI](http://arxiv.org/abs/2606.30554v1)
  > **TL;DR**: Proposes SubEdge, a 6G subsystem providing per-subscriber edge compute for AI inference. It introduces a 'computing context' and mobility-driven mechanism to jointly migrate compute instances and traffic routing. Reduces 95th-percentile latency from 22.9 ms to 12.2 ms during mobility.
* `edge` `hardware` `serving` [COSM: A Cooperative Scheduling Framework for Concurrent PIM and CPU Execution on Mobile Devices](http://arxiv.org/abs/2606.30553v1)
  > **TL;DR**: Proposes COSM, a cooperative scheduling framework for concurrent CPU and PIM execution on mobile devices to improve LLM inference. It uses a low-interference control interface and idleness-aware scheduling to hide PIM latency. Achieves up to 2.8x higher PIM throughput with <2% CPU performance loss.
* `training` `kernel` [HSAP: A Hierachical Sequence-aware Parallelism for Hybrid-Context Generative Models](http://arxiv.org/abs/2606.30460v1)
  > **TL;DR**: Proposes HSAP, a hierarchical sequence parallelism framework that correctly computes causal attention on hybrid-context packed sequences. Uses a sequence-aware algorithm with JIT-compiled NCCL optimization and integrates existing paradigms. Achieves higher throughput and outperforms SOTA methods in multiple metrics.
* `serving` `offloading` [Energy-Aware Scheduling for Serverless LLM Serving on Shared GPUs](http://arxiv.org/abs/2606.30391v1)
  > **TL;DR**: Proposes Festina, a profiling-guided control plane for energy-efficient serverless LLM serving on shared GPUs. It coordinates energy-aware request placement, SM partitioning, and GPU frequency scaling. Achieves up to 56% energy reduction while maintaining SLO attainment within 2%.
* `serving` `quantization` `offloading` [HBM Is Not All You Need: Efficient Disaggregated LLM Serving across Memory-heterogeneous Accelerators](http://arxiv.org/abs/2606.29986v1)
  > **TL;DR**: Presents HMA-Serve, a system for disaggregated LLM inference across memory-heterogeneous accelerators. It uses phase-wise quantization, compute-transfer pipelining, and deferred dequantization to optimize cross-vendor serving. Achieves up to 3.2x higher goodput than memory-homogeneous methods.
* `MoE` `serving` `offloading` [Beyond Uniform Experts: Cost-Aware Expert Execution for Efficient Multi-Device MoE Inference](http://arxiv.org/abs/2606.29982v1)
  > **TL;DR**: Proposes Cost-Aware Expert Execution (CAEE), a runtime that optimizes Mixture-of-Experts inference by pruning low-importance, high-cost experts and redistributing their contributions. Reduces end-to-end latency by 8%-18% on a 671B model while maintaining accuracy.
* `training` `scheduling` [SMART-MIG: A Learning Framework for Scalable and Energy-Efficient GPU Scheduling](http://arxiv.org/abs/2606.29775v1)
  > **TL;DR**: Addresses energy-efficient online partitioning and job scheduling for MIG-enabled GPUs. Proposes SMART-MIG, a system combining Mean-Field Multi-Agent RL for partition management with heuristic job scheduling. Achieves 18% higher energy-tardiness efficiency versus a static-partitioning baseline.
* `serving` `offloading` [Demystifying the Design Space and Best Practices for Heterogeneous LLM Inference and Serving](http://arxiv.org/abs/2606.29708v1)
  > **TL;DR**: Demystifies the design space for heterogeneous LLM inference across prefill/decode stages. Proposes a framework based on four axes (accelerator, precision, interconnect, KV residency) and three boundary decisions. Analysis is grounded in industrial deployments and identifies precision policy as a runtime decision.

### 2026-06-28
* `serving` `multi-modal` `hardware` [Energy-Efficient Multimodal Inference Serving with Tri-serve](http://arxiv.org/abs/2606.29629v1)
  > **TL;DR**: Addresses power inefficiency from GPU hardware-managed frequency scaling during multimodal inference serving. Proposes Tri-serve, a software DVFS controller that optimizes frequency for inter-stage dependencies, arithmetic intensity, and thermal effects. Achieves 22% energy efficiency improvement with no latency or throughput degradation.
* `edge` `quantization` `serving` [Fog Computing and Large Language Models: A vision for the mutual beneficiaries](http://arxiv.org/abs/2606.29483v1)
  > **TL;DR**: Proposes deploying LLMs on fog computing infrastructure to address latency and bandwidth issues. Identifies a need for optimizations like quantization and pruning for edge servers. Discusses how LLMs can also benefit fog computing through automated application deployment.
* `quantization` `video` [W4A4 Quantization for Inference on Wan2.2-I2V-A14B](http://arxiv.org/abs/2606.29337v1)
  > **TL;DR**: Proposes a 4-bit weight and activation (W4A4) quantization method for the Wan2.2-I2V-A14B video generation model, combining MixQ-style mixed precision and SmoothQuant-style smoothing to handle outliers. The approach maintains quality within 2-3.5% of FP16 on VBench metrics, overcoming a 5% degradation from a naive baseline.
* `serving` `agent` `offloading` [KernelFlume: Elastic Core-Attention Scaling for Agentic Long-Context Decoding](http://arxiv.org/abs/2606.29207v1)
  > **TL;DR**: Addresses inefficient scaling for long-context agentic workloads by disaggregating model components. Proposes KernelFlume, an elastic architecture that offloads KV cache to separate 'attention nodes', enabling query-first dispatch and kernel pipelining. Achieves up to 61% lower cost per million tokens with flat p99 latency.
* `kernel` `quantization` [Improved Scaling for Fast Mode of Ozaki Scheme II](http://arxiv.org/abs/2606.29129v1)
  > **TL;DR**: Addresses inaccuracies in the fast mode of Ozaki scheme II for high-precision matrix multiplication via low-precision integers. Proposes a scale-invariant scaling formula derived from the CRT uniqueness condition. On an NVIDIA GH200, achieves accuracy of the accurate mode with throughput of the fast mode.

### 2026-06-25
* `training` `kernel` [DMuon: Efficient Distributed Muon Training with Near-Adam Overhead](http://arxiv.org/abs/2606.27153v1)
  > **TL;DR**: Addresses the high computational cost of distributed matrix-orthogonalization optimizers like Muon during LLM training. Proposes DMuon, a drop-in module that optimizes the optimizer step with efficient kernel implementations. Reduces per-step latency to near-AdamW levels, achieving a 1.48x-3.01x end-to-end speedup.
* `RL` `training` [RolloutPipe: Overlapping Pipelined Rollout and Training in Disaggregated On-Policy LLM Reinforcement Learning](http://arxiv.org/abs/2606.26997v1)
  > **TL;DR**: Addresses idle time in disaggregated on-policy RL training for LLMs. Proposes RolloutPipe, which pipelines the dispatch of complete rollout groups to the trainer for overlapping generation and training. Shortens rollout-to-train-end time by 30.7%-42.3% and reduces trainer waiting ratio by 37%-76%.
* `training` `MoE` `multi-modal` [Simulating Unified Tensor Resharding in heterogeneous AI systems](http://arxiv.org/abs/2606.26633v1)
  > **TL;DR**: Proposes Xsim, a heterogeneity-aware simulator for distributed LLM training. It models non-uniform workload partitioning and collective communication for diverse hardware, supporting MoE and multi-modal models. Achieves less than 5% error in predicting training time for real-world configurations.
* `serving` `MoE` [Moebius: Serving Mixture-of-Expert Models with Seamless Runtime Parallelism Switch](http://arxiv.org/abs/2606.26607v1)
  > **TL;DR**: Presents Moebius, a system for MoE model serving that dynamically switches between expert and tensor parallelism at runtime without dropping requests. It reshards expert weights and KV cache using fused GPU transfers. On Qwen3-235B, it outperforms static parallelism on RL rollouts by 1.16-1.25x with 215-434ms switch latency.

### 2026-06-23
* `serving` `MoE` `offloading` [CrossPool: Efficient Multi-LLM Serving for Cold MoE Models through KV-Cache and Weight Disaggregation](http://arxiv.org/abs/2606.24506v1)
  > **TL;DR**: Addresses GPU memory inefficiency in serving many cold MoE models. Proposes CrossPool, a system that disaggregates KV-cache and FFN weights into separate GPU memory pools for dynamic sharing. Reduces P99 time-between-tokens by up to 10.4x compared to state-of-the-art.
* `training` `RL` `diffusion` [Accelerating Disaggregated RL for Visual Generative LLMs with Diffusion-Based Parallelism and Trainer-Assisted Generation](http://arxiv.org/abs/2606.24369v1)
  > **TL;DR**: Investigates how to efficiently perform reinforcement learning on large diffusion-based visual generative models. Proposes DigenRL, a disaggregated framework with generation-axis pipelining, time-step parallelism, and trainer-assisted generation to reduce execution bubbles. Achieves 1.56-2.10x throughput improvement over state-of-the-art systems.

### 2026-06-22
* `serving` `multi-modal` `offloading` [Kamera: Unified Position-Invariant Multimodal KV Cache for Training-Free Reuse](http://arxiv.org/abs/2606.23581v1)
  > **TL;DR**: Addresses redundant re-computation in multimodal agents when re-examining cached content. Proposes Kamera, a position-invariant KV cache with a low-rank patch to restore cross-chunk conditioning lost in naive reuse. Achieves full task accuracy with a rank-1 patch, reducing KV footprint.
* `training` [The Energy Consumption of Transformer Fine-Tuning: A Roofline-Inspired Scaling Model](http://arxiv.org/abs/2606.23546v1)
  > **TL;DR**: Presents a framework for predicting the energy consumption of Transformer fine-tuning on multi-GPU systems. Derives a scaling model incorporating compute, memory traffic, and a hardware-efficiency factor based on parallelism strategies. Accurately predicts energy usage across heterogeneous configurations.
* `serving` `storage` [Concordia: JIT-Compiled Persistent-Kernel Checkpointing for Fault-Tolerant LLM Inference](http://arxiv.org/abs/2606.23521v1)
  > **TL;DR**: Addresses how to provide fault tolerance for long-running LLM agents without losing GPU state like KV caches. Proposes Concordia, a runtime that JIT-compiles delta-checkpoint handlers into a persistent GPU kernel to asynchronously log state changes. Achieves recovery with less than 2% overhead on inference throughput.
* `serving` `offloading` `multi-modal` [LiveServe: Interaction-Aware Serving for Real-Time Omni-Modal LLMs](http://arxiv.org/abs/2606.22983v1)
  > **TL;DR**: Presents LiveServe, an interaction-aware scheduler for real-time omni-modal LLMs. It uses playback progress and speech events to limit generation and employs next-use-aware KV cache eviction. Reduces P90 audio time-to-first-packet by 1.55x on average and increases throughput by 1.15x.
* `training` `networking` [Factored Gossip DiLoCo: Reducing Blocking Communication in DiLoCo](http://arxiv.org/abs/2606.22768v1)
  > **TL;DR**: Addresses the blocking, bandwidth-heavy synchronization in distributed low-communication (DiLoCo) training. Proposes Factored Gossip DiLoCo, which replaces exact synchronization with non-blocking gossip and a tunable blocking step. Improves compute utilization substantially while maintaining comparable training progress.
* `agentic` `edge` `GUI` [AOHP: An Open-Source OS-Level Agent Harness for Personalized, Efficient and Secure Interaction](http://arxiv.org/abs/2606.23449v1)
  > **TL;DR**: Proposes an OS-level harness (AOHP) for efficient and secure AI agent interaction on Android. Introduces personalized service composition, efficient interfaces, and secure information flow as first-class OS actors. Demonstrates a 51.55% reduction in token cost for agent execution.
* `edge` `serving` `offloading` [FlexServe: A Fast and Secure LLM Serving System for Mobile Devices with Flexible Resource Isolation](http://arxiv.org/abs/2606.23370v1)
  > **TL;DR**: Presents FlexServe, a system for secure LLM inference on mobile devices using ARM TrustZone. Decouples access and management permissions for secure resources (memory, NPU) to reduce overhead. Achieves an average TTFT speedup of 10.05x over a baseline.

### 2026-06-21
* `serving` `MoE` `networking` [ASAP: A Disaggregated and Asynchronous Inference System for MoE Prefill](http://arxiv.org/abs/2606.22541v1)
  > **TL;DR**: Addresses synchronization stalls and DP imbalance in MoE model prefills due to request variance. Proposes ASAP, a disaggregated, asynchronous inference system with specialized communication primitives and coordinated optimizations to eliminate global barriers. Improves SLO-compliant prefill throughput by 90%.
* `hardware` `kernel` `serving` [Apple Neural Engine: Architecture, Programming, and Performance](http://arxiv.org/abs/2606.22283v1)
  > **TL;DR**: Presents a reverse-engineered analysis of the Apple Neural Engine's architecture and software stack for on-device model execution. Describes the datapath, compiler, and kernel driver, providing roofline models for throughput and energy. Reports measured performance characteristics for M1 and M5 chips.

### 2026-06-20
* `training` `storage` `networking` [FeLoG: Scalable and Efficient Distributed Graph Embedding with Feedback Loop Mechanism](http://arxiv.org/abs/2606.22180v1)
  > **TL;DR**: Addresses scalability bottlenecks in distributed graph embedding systems. Proposes FeLoG with feedback-coupled sampling, activity-aware communication compression, and a round-interleaved pipeline. Achieves a 27.9x average speedup and reduces communication cost by over 53.1%.
* `offline` `serving` `networking` [StickyInvoc: Rethinking Task Models for High-throughput Workflows in the LLM Era](http://arxiv.org/abs/2606.22175v1)
  > **TL;DR**: Addresses the overhead of repeatedly loading LLMs in high-throughput workflows. Proposes StickyInvoc, a task model that separates state creation (sticky task) from computation (invocation task). Achieved a 3.6x speedup for a 150k-inference workflow by amortizing model loading costs.

### 2026-06-18
* `serving` `edge` `kernel` [Execution-State Capsules: Graph-Bound Execution-State Checkpoint and Restore for Low-Latency, Small-Batch, On-Device Physical-AI Serving](http://arxiv.org/abs/2606.20537v1)
  > **TL;DR**: Examines how to enable low-latency state management for on-device AI serving with frequent branching and resetting. Proposes execution-state capsules, a graph-bound checkpoint/restore mechanism for all execution state, including KV cache. Achieves sub-millisecond GPU-resident restore and up to 27x TTFT speedup over cold prefill for 16k tokens.
* `training` `kernel` [ARGUS: Production-Scale Tracing and Performance Diagnosis for over 10,000-GPU Clusters](http://arxiv.org/abs/2606.20374v1)
  > **TL;DR**: Addresses the challenge of fine-grained performance diagnosis in large-scale LLM training clusters. Proposes ARGUS, a low-overhead (2%) tracing system that compresses kernel traces by ~3700x and provides progressive diagnosis of anomalies. Detects performance issues like stragglers and degraded kernels in 10,000+ GPU clusters.
* `kernel` `serving` [The Correctness Illusion in LLM-Generated GPU Kernels](http://arxiv.org/abs/2606.20128v1)
  > **TL;DR**: Exposes the limitations of current correctness oracles for LLM-generated GPU kernels. Proposes an op-schema-aware fuzzing method with high-precision CPU reference. Their oracle identified all 9 seeded bugs missed by standard benchmarks while maintaining 100% accuracy on 15 correct controls.
* `training` `multi-modal` [Online Dynamic Batching with Formal Guarantees for LLM Training](http://arxiv.org/abs/2606.19989v1)
  > **TL;DR**: Proposes Online Dynamic Batching (ODB) for LLM training, which constructs batches after preprocessing when true token lengths are known, solving the Distributed Group Alignment Problem. Achieves 1.58-4.43x higher throughput versus standard batching in multi-modal fine-tuning.
* `serving` `sparse` `offloading` [SAC: Disaggregated KV Cache System for Sparse Attention LLMs with CXL](http://arxiv.org/abs/2606.19746v1)
  > **TL;DR**: Proposes SAC, a disaggregated KV cache system for sparse attention LLMs that uses CXL to fetch only the required top-k KV entries on-demand. This method reduces memory transmission and waste. Achieves 2.1x higher throughput and 9.7x lower TTFT versus RDMA baselines.

### 2026-06-17
* `video` `serving` `offloading` [TurboServe: Serving Streaming Video Generation Efficiently and Economically](http://arxiv.org/abs/2606.19271v1)
  > **TL;DR**: Addresses the challenge of efficiently serving multi-user, long-lived streaming video generation sessions. Proposes TurboServe, an online scheduler with migration-aware placement and autoscaling, using coalesced chunk processing and GPU-CPU offloading. Reduces worst-case per-chunk latency by 37.5% and GPU cost by 37.2%.
* `training` `diffusion` `kernel` [Pulse: Training Acceleration for Large Diffusion Models with Automatic Pipeline Parallelism](http://arxiv.org/abs/2606.19163v1)
  > **TL;DR**: Addresses the communication bottleneck in pipeline-parallel training of UNet-style diffusion models caused by long-range skip connections. Proposes PULSE, an automatic strategy that collocates skip-connected layers and uses a dynamic-programming partitioner. Reduces communication volume by 89% and increases throughput by 2.3x.
* `MoE` `training` `networking` [FoMoE: Breaking the Full-Replica Barrier with a Federation of MoEs](http://arxiv.org/abs/2606.19025v1)
  > **TL;DR**: Proposes FoMoE, a distributed training system for Mixture-of-Experts models that partitions experts across geographically distributed datacenters to avoid full model replication. Its key innovation is a federation of experts with partial replication and a skip-token mechanism, reducing communication costs by up to 45.44x vs. DDP and achieving 1.4x throughput speedup.
* `training` `diffusion` `RL` [Spotlight: Synergizing Seed Exploration and Spot GPUs for DiT RL Post-Training](http://arxiv.org/abs/2606.19004v1)
  > **TL;DR**: Reduces the cost of RL post-training for Diffusion Transformers. Proposes Spotlight, a system exploiting idle spot GPUs for seed exploration and elastic sequence parallelism to handle preemptions. Achieves the same validation score 4x faster, reducing total cost by 1.4-6.4x.
* `serving` `training` [ReMP: Low-Downtime Runtime Model-Parallelism Reconfiguration for LLM Serving](http://arxiv.org/abs/2606.18741v1)
  > **TL;DR**: Presents ReMP, a system for low-downtime runtime reconfiguration of model parallelism (TP/PP) in LLM serving. It decouples topology from runtime state and migrates the KV cache to enable online changes. Achieves reconfiguration in 1-7 seconds vs. minutes for a restart, with speedups of 10-100x.
* `serving` `offloading` [ShuntServe: Cost-Efficient LLM Serving on Heterogeneous Spot GPU Clusters](http://arxiv.org/abs/2606.18600v1)
  > **TL;DR**: Presents ShuntServe, an LLM serving system for cost-efficient inference on heterogeneous spot GPU clusters. It uses a roofline model for performance estimation and dynamic programming for model placement, combined with fault-tolerant request migration. Achieves 1.42x higher throughput and 31.9% cost efficiency over baselines.
* `training` `networking` `multi-modal` [Splaxel: Efficient Distributed Training of 3D Gaussian Splatting for Large-scale Scene Reconstruction via Pixel-level Communication](http://arxiv.org/abs/2606.18588v1)
  > **TL;DR**: Addresses the high communication overhead in distributed training of 3D Gaussian Splatting. Proposes Splaxel, a framework that uses pixel-level communication and visibility prediction instead of Gaussian-level synchronization. Achieves a 7.6× speedup over the state-of-the-art distributed training framework.

### 2026-06-16
* `sparse` `kernel` `edge` [S4oP: Operator-level Pruning of Structured State Space Models for Resource-Constrained Devices](http://arxiv.org/abs/2606.18096v1)
  > **TL;DR**: Proposes an operator-level pruning method for Structured State Space Models to reduce inference cost on resource-constrained devices. The approach interleaves structured masking with fine-tuning, enabling up to 70% of operators to be pruned while preserving performance and reducing latency.
* `serving` `kernel` [Latency Prediction for LLM Inference on NPU Systems](http://arxiv.org/abs/2606.18042v1)
  > **TL;DR**: Addresses the problem of predicting LLM inference latency on NPUs with undisclosed architectures. Proposes LENS, a black-box profiling method that uses two end-to-end measurements per bucket to model non-linear latency. Achieves a mean prediction error of 2.15% across multiple NPUs and models.
* `serving` `RL` [RouteBalance: Fused Model Routing and Load Balancing for Heterogeneous LLM Serving](http://arxiv.org/abs/2606.17949v1)
  > **TL;DR**: Proposes RouteBalance, a serving scheduler that fuses model routing and load balancing into a single online assignment to jointly optimize quality, latency, and cost. A batched predictor enables fast decisions (~32 ms). Achieves 2.6-4.1x higher throughput than baselines at high load.
* `serving` [LUMEN: Coordinated Failure Recovery for Distributed LLM Serving](http://arxiv.org/abs/2606.17787v1)
  > **TL;DR**: Proposes LUMEN, a fault-tolerant LLM serving system that performs coordinated, load-aware recovery from worker failures. It optimizes checkpoint placement, request redistribution, and capacity restoration. In simulations, LUMEN reduces average job completion time by up to 66.9% compared to state-of-the-art methods.
* `diffusion` `serving` `networking` [AoiZora: Topology-Aware Auto-Parallel Optimization for Inference of Diffusion Transformers](http://arxiv.org/abs/2606.17566v1)
  > **TL;DR**: Proposes AoiZora, a compiler-mediated topology planner for low-latency video diffusion inference on TPU sub-slices. It optimizes auto-parallel sharding by integrating physical topology into placement decisions using a two-stage compilation flow. Achieves up to 1.42x latency reduction for one-step denoising.
* `kernel` `serving` `agent` [SpecGen: Accelerating Agentic Kernel Optimization with Speculative Generation](http://arxiv.org/abs/2606.17518v1)
  > **TL;DR**: Accelerates LLM-driven GPU kernel optimization by forking speculative, non-reasoning generations during agent reasoning. Parallel validation/profiling of speculative kernels increases candidate throughput and enables early termination. Reduces end-to-end optimization time while increasing kernel speedups under fixed resource constraints.
* `diffusion` `edge` `serving` [RISE: Relay Inference and Online Scheduling for Efficient Edge-Device Collaborative Diffusion Model Services](http://arxiv.org/abs/2606.17378v1)
  > **TL;DR**: Proposes RISE, an edge-device collaborative system for diffusion model serving using training-free relay inference and a contextual bandit scheduler. Splits denoising steps between edge and device models to reduce latency. Achieves 2.1x speedup while preserving output quality.
* `agent` `RL` [Cordon: Semantic Transactions for Tool-Using LLM Agents](http://arxiv.org/abs/2606.17573v1)
  > **TL;DR**: Proposes a transactional runtime, Cordon, for tool-using LLM agents to provide task-level isolation, rollback, and validation of irreversible effects. It uses shadow state and an effect outbox to stage actions. Evaluation shows it reduces irreversible-effect failures by 6.4x with modest latency overhead.

### 2026-06-15
* `training` `kernel` [Tangram: Hiding GPU Heterogeneity for Efficient LLM Parallelization](http://arxiv.org/abs/2606.16907v1)
  > **TL;DR**: Addresses how to generate efficient parallelization plans for LLM training on heterogeneous GPU clusters. Proposes Tangram, which decouples planning by exposing homogeneous GPU islands to existing parallelizers and composing model slices into pipelines. Achieves up to 2.3x higher training throughput.
* `serving` `agent` `offloading` [CacheWise: Understanding Workloads and Optimizing KVCache Management for Efficiently Serving LLM Coding Agents](http://arxiv.org/abs/2606.16824v1)
  > **TL;DR**: Explores how to optimize KV cache management for long-running LLM coding agent sessions. Proposes CacheWise, a management layer using prefix-aware scheduling and reuse-aware eviction based on tool call metadata. Reduces KV cache evictions by up to 2.6x and improves session completion time by 3.5x.
* `serving` `kernel` `hardware` [SMEPilot: Characterizing and Optimizing LLM Inference with Scalable Matrix Extensions](http://arxiv.org/abs/2606.16332v1)
  > **TL;DR**: Characterizes LLM inference for CPUs with matrix extensions (SME) via a roofline model. Proposes SMEPilot, an engine that dynamically selects CPU/SME/cooperative execution per operator, optimizes work partitioning, and reuses layouts. Achieves up to 3.94× end-to-end inference speedup.
* `serving` [Tropical: Enhancing SLO Attainment in Disaggregated LLM Serving via SLO-Aware Multiplexing](http://arxiv.org/abs/2606.16264v1)
  > **TL;DR**: Addresses the trade-off between latency SLOs for prefill (TTFT) and decode (TPOT) phases in LLM serving architectures. Proposes Tropical, an SLO-aware multiplexing strategy that balances queuing time and interference. Achieves up to 2.09x more requests within 90% SLO attainment.
* `serving` `offloading` [SwiftCache: Efficient LLM Serving for Multi-turn Conversations with Heterogeneous KV Cache Sharing](http://arxiv.org/abs/2606.16135v1)
  > **TL;DR**: Addresses the latency and memory pressure of KV cache offloading in multi-turn LLM conversations. Proposes SwiftCache, a system for cross-model KV cache sharing via donated GPU memory and NVLink. Reduces P99 TTFT by up to 69% and extends context length by 3.98x.
* `edge` `kernel` `serving` [Beyond CPU-GPU Frequency: Memory-Clock and Tail Effects in Edge Inference Latency Estimation](http://arxiv.org/abs/2606.16106v1)
  > **TL;DR**: Examines accuracy of frequency-based latency estimators for ML inference on edge devices. Identifies significant impacts of memory clock, tail latency bursts, and frequency actuation delays on real-time predictions. Achieves prediction errors within ~2x of target miss rate versus 13x-29x for Gaussian models.
* `serving` `agent` `offloading` [CacheWise: Understanding Workloads and Optimizing KVCache Management for Efficiently Serving LLM Coding Agents](http://arxiv.org/abs/2606.16824v1)
  > **TL;DR**: Addresses inefficient KVCache management for long-running LLM coding agents. Proposes CacheWise, a scheduler combining prefix-aware scheduling and reuse-aware eviction using tool call metadata predictions. Reduces KVCache evictions by 2.6x and improves session completion time by 3.5x.

### 2026-06-14
* `agentic` `serving` [Green SARC: Predictive Cost and Carbon Governance for Agentic AI Systems](http://arxiv.org/abs/2606.15954v1)
  > **TL;DR**: Proposes an architectural framework, Green SARC, to predictively govern the financial and environmental cost of agentic AI systems. It introduces enforcement gates in the agent loop to bound costs during execution. Achieves 47-55% token/USD/carbon savings by preventing unbounded State Snowball effects.

### 2026-06-13
* `agent` `serving` `RL` [CoAgent: Concurrency Control for Multi-Agent Systems](http://arxiv.org/abs/2606.15376v1)
  > **TL;DR**: Presents CoAgent, a concurrency control protocol for parallel LLM agents that mutate shared state. Uses MTPO to fix a serialization order and enable agents to repair conflicting writes via advisory notifications. Achieves 1.4x speedup while staying within 5% of serial correctness, outperforming 2PL and OCC.
* `serving` `video` [Adaptive Resource Management and Quality Control for Streaming Video Generation](http://arxiv.org/abs/2606.15319v1)
  > **TL;DR**: Addresses how to ensure playout continuity for real-time streaming video generation. Proposes SlackServe, a system that dynamically reallocates resources via priority queues and elastic parallelism using playout slack, and adapts chunk fidelity. On 16 GPUs, improves Continuous Play Ratio by up to 3.29x.
* `offloading` `edge` `multi-modal` [Generation Quality-Latency Tradeoff-Aware Inference Offloading for Multimodal LLMs in Cloud-Edge Continuum](http://arxiv.org/abs/2606.15210v1)
  > **TL;DR**: Investigates how to balance generation quality and latency for multimodal LLM inference in a cloud-edge continuum. Proposes a Quality-Latency Tradeoff-Aware Inference Offloading (QLMIO) framework for collaborative task scheduling. Achieves up to 58.14% latency reduction compared to baselines while maintaining task completion rate.
* `serving` `MoE` `offloading` [Coordinated Scheduling for MoE LLM Serving](http://arxiv.org/abs/2606.15177v1)
  > **TL;DR**: Proposes Gimbal, a coordinated scheduler for MoE LLM serving that uses backend pressure signals to dispatch requests and a heuristic for expert placement. Reduces average TTFT by 42.9% and TPOT by 33.3% compared to vLLM.
* `RAG` `offloading` `edge` [A RAG-Enhanced Bi-Level Cognitive Orchestration Framework for LEO Satellite Networks](http://arxiv.org/abs/2606.15076v1)
  > **TL;DR**: Proposes a bi-level framework using an LLM with RAG over an expert knowledge base to schedule tasks in LEO satellite networks. The LLM infers preference weights for a lower-level genetic scheduler. Achieves 30.7% lower packet loss and 8.5% lower latency.
* `serving` `networking` [Solyx AI Grid: Hardware-Telemetry-Aware Routing Across Geographically Distributed GPU Clusters](http://arxiv.org/abs/2606.15050v1)
  > **TL;DR**: Presents Solyx AI Grid, a control plane for cross-site LLM inference routing using GPU telemetry, vLLM metrics, and WAN signals for per-request placement. Achieves 1.56-1.75x higher throughput at tier-2 SLO compared to round-robin routing.
* `training` `quantization` `hardware` [NEURON-Fabric: CXL-Side Low-Bit Gradient Aggregation for Distributed Training](http://arxiv.org/abs/2606.15045v1)
  > **TL;DR**: Proposes NEURON-Fabric, a CXL memory controller that aggregates low-bit (binary/ternary) gradients during distributed training to reduce communication. Uses a layer-aware control interface to switch between low-bit and FP32 paths. Reduces gradient traffic to 3.6-5.4% of the FP32 baseline with minimal accuracy loss on tested models.

### 2026-06-12
* `multi-modal` `edge` `serving` [PLAIground: SLO-Driven Runtime Model Selection for Compound AI Systems in the Edge-Cloud-Space Continuum](http://arxiv.org/abs/2606.14356v1)
  > **TL;DR**: Proposes PLAIground, a framework for SLO-driven runtime model selection in compound AI systems. Introduces CAIM abstraction for decoupling tasks and Pixie algorithm for dynamic model switching. Achieves up to 91.3% accuracy while maintaining SLO compliance, outperforming fixed-model strategies.
* `serving` `RAG` `agentic` [Design Methodology and Performance Trade-offs Management for Distributed and Compound AI Systems](http://arxiv.org/abs/2606.14350v1)
  > **TL;DR**: Proposes a system design methodology using compound AI systems with distributed components and control logic, moving from monolithic models. Case studies show 60% latency reduction and 71% cost reduction while maintaining near state-of-the-art accuracy.

### 2026-06-11
* `diffusion` `serving` [GF-DiT: Scheduling Parallelism for Diffusion Transformer Serving](http://arxiv.org/abs/2606.13501v1)
  > **TL;DR**: Addresses inefficient static parallelism in Diffusion Transformer (DiT) serving. Proposes GF-DiT, an elastic runtime that dynamically adapts request parallelism via decomposable trajectory tasks and group-free collectives. Achieves up to 6.01× higher throughput and reduces SLO violations by up to 90%.
* `training` `networking` [ScaleAcross: Designing Multi-Data-Center Infrastructure for Geo-Distributed AI Training](http://arxiv.org/abs/2606.12963v1)
  > **TL;DR**: This paper addresses the system challenges of geo-distributed AI training across data centers. It designs an infrastructure framework using EVPN-VXLAN overlays with ECMP routing and a queue-pair-aware traffic distribution mechanism for synchronization-intensive workloads. The emulation framework demonstrates improved communication behavior for AllReduce and Parameter Server patterns under realistic WAN conditions.
* `serving` `agent` `multi-modal` [Maestro: Workload-Aware Cross-Cluster Scheduling for LLM-Based Multi-Agent Systems](http://arxiv.org/abs/2606.12950v1)
  > **TL;DR**: Presents Maestro, a scheduler for LLM-based multi-agent systems serving. It uses workload-aware prediction and hierarchical scheduling (node, cluster, global) to manage multi-model, iterative workflows. Reduces KV-reservation HBM by 67.2% and improves SLO attainment by 23.6 percentage points over EDF.
* `hardware` `kernel` [Rigel: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU](http://arxiv.org/abs/2606.12765v1)
  > **TL;DR**: Characterizes the undocumented hardware behavior of the Metal 4.1 tensor compute path on the Apple M4 Max GPU via microbenchmarking. Reveals the fp8 matmul is emulated and identifies the execution location and accumulator width. A hand-fused kernel based on these insights achieves a 6.5-12.9% performance gain.

### 2026-06-10
* `serving` `edge` `networking` [Real-Time Language Model Jamming: A Case Study for Live Music Accompaniment Generation](http://arxiv.org/abs/2606.11886v1)
  > **TL;DR**: Proposes StreamMUSE, an inference system for frame-synchronous streaming where a client sends high-frequency requests to a server to align LM output with an external signal clock. It models latency-parameter relationships and achieves real-time synchronization for live music accompaniment.

### 2026-06-09
* `training` `kernel` [Piper: A Programmable Distributed Training System](http://arxiv.org/abs/2606.11169v1)
  > **TL;DR**: Addresses the inflexibility of manually implementing distributed training strategies. Presents Piper, a system that uses model annotations and directives to compile a unified DAG into per-device execution plans. Achieves performance parity with ZeRO while enabling new strategies like DualPipe.
* `MoE` `serving` `offloading` [Achieving Cloud-Grade SLOs for Local Mixture-of-Experts Inference through CPU-GPU Hybrid Design](http://arxiv.org/abs/2606.10493v1)
  > **TL;DR**: Presents a CPU-GPU hybrid system to achieve cloud-grade SLOs for local MoE inference. Key techniques include stream-loading prefill, expert parallelism, and intra-node disaggregation with overlapping execution. Achieves prefill throughput of 1,800 tokens/s and sustains concurrency with 50% throughput gains on consumer hardware.
* `training` `serving` `hardware` [ASTRA-sim 3.0: Next-Level Distributed Machine Learning Simulations via High-Fidelity GPU and Infrastructure Modeling](http://arxiv.org/abs/2606.10440v1)
  > **TL;DR**: Proposes ASTRA-sim 3.0, a high-fidelity simulator for distributed ML workloads. It adds cache-line granularity, a detailed GPU execution model (InfraGraph) for infrastructure representation. Enables design space exploration for optimized collective algorithms and GPU architectures, improving simulation fidelity.
* `training` `offloading` `kernel` [RATrain: A Resource-Aware Training Runtime for Large Language Models on Bandwidth-Constrained Heterogeneous Supercomputing Platforms](http://arxiv.org/abs/2606.10415v1)
  > **TL;DR**: Presents RATrain, a training runtime for LLMs on bandwidth-constrained supercomputers with limited memory. It formulates training as a lifecycle scheduling problem and uses a resource-aware planner. Achieves up to 1.35x speedup and scales LLaMA-2-7B to 1024 clusters with 97% efficiency.

### 2026-06-08
* `kernel` `serving` `quantization` [AutoMegaKernel: A Statically-Checked Agent Harness for Self-Retargeting Megakernel Synthesis](http://arxiv.org/abs/2606.09682v1)
  > **TL;DR**: Proposes AutoMegaKernel, a system that compiles transformer models into a single, statically-verified CUDA megakernel for inference. It uses an agent-driven search to auto-generate and validate schedules, achieving up to 1.33x speedup over cuBLAS for batch-1 decode on various GPUs with W8A16 quantization.
* `serving` `multi-modal` [FMplex: Model Virtualization for Serving Extensible Foundation Models](http://arxiv.org/abs/2606.09643v1)
  > **TL;DR**: Addresses inefficiency in serving multiple customized foundation model (FM) tasks by replicating backbones. Proposes FMplex, a system that virtualizes FM backbones for shared deployment with a batch-aware fair-queueing scheduler. Reduces latency by up to 80% compared to spatial partitioning while hosting 6x more tasks.
* `training` `kernel` `networking` [Resource-aware Computation-Communication Overlap for multi-GPU ML Workloads](http://arxiv.org/abs/2606.09200v1)
  > **TL;DR**: Addresses the communication bottleneck in multi-GPU training by enabling computation-communication overlap. Proposes a runtime method using shared-memory-driven occupancy shaping for computation kernels and elevated priority for communication kernels. Achieves up to 25.5% reduction in total execution time.
* `edge` `offloading` `networking` [CANS: Accelerating Multiuser Collaborative Edge Inference via Cooperative Autodidactic NeuroSurgeon](http://arxiv.org/abs/2606.09175v1)
  > **TL;DR**: Addresses the challenge of finding optimal DNN partition points for multi-user collaborative edge inference under dynamic conditions. Proposes CANS, a framework using a FedLinUCB-DW algorithm for cooperative online learning and device grouping. Reduces average inference latency by up to 50% compared to a non-cooperative baseline.
* `serving` `kernel` [Fairness-Aware and Latency-Controllable Scheduling for Chunked-Prefill LLM Serving](http://arxiv.org/abs/2606.09061v1)
  > **TL;DR**: Addresses fairness and latency jitter in chunked-prefill LLM serving. Proposes an aging-based scheduler and latency-prediction-based mechanisms with active prefill concurrency control. Reduces mean latency by over 10% compared to FCFS and significantly lowers P99 tail latency.
* `storage` `RAG` [When More Cores Hurts: The Vector Database Scaling Paradox in HPC](http://arxiv.org/abs/2606.08950v1)
  > **TL;DR**: Investigates the poor scaling of cloud-optimized vector databases for RAG-like workloads on HPC systems. Evaluates Qdrant, Milvus, and Weaviate on 64 nodes, finding that increasing cores can reduce query throughput by up to 30.67% and scaling to 256 workers yields only a 5.46x improvement.
* `serving` `multi-modal` [FMplex: Model Virtualization for Serving Extensible Foundation Models](http://arxiv.org/abs/2606.09643v1)
  > **TL;DR**: Addresses inefficient resource usage from deploying independent FM instances. Proposes FMplex, a virtualization system that shares physical FM backbones across tasks via virtual FMs and a batch-aware fair-queueing scheduler. Hosts up to 6× more tasks while reducing latency by up to 80%.

### 2026-06-07
* `serving` `edge` `offloading` [A Low-Latency Semantic State Estimator using Latent Predictive Learning for Dynamic Network Monitoring and Orchestration](http://arxiv.org/abs/2606.08869v1)
  > **TL;DR**: Addresses high latency of LLMs for semantic network monitoring. Proposes a latent predictive state estimator using slot-routed representations and a fixed semantic codebook instead of autoregressive generation. Achieves 41x lower mean inference latency than a 4B LLM endpoint while maintaining 82.42% accuracy.
* `kernel` `quantization` `serving` [APEX4: Efficient Pure W4A4 LLM Inference via Intra-SM Compute Rebalancing](http://arxiv.org/abs/2606.08761v1)
  > **TL;DR**: Investigates how the performance of pure W4A4 quantized LLM inference is constrained by the intra-SM compute balance between Tensor Cores and CUDA Cores. Proposes APEX4, a system of co-designed INT4 GEMM kernels with ρ-aware granularity adaptation to mitigate the dequantization bottleneck. Achieves up to 2.09x end-to-end speedup in vLLM serving.
* `serving` `quantization` `offloading` [SpectrumKV: Per-Token Mixed-Precision KV Cache Transfer for Prefill-Decode Disaggregated LLM Serving](http://arxiv.org/abs/2606.08635v1)
  > **TL;DR**: Proposes SpectrumKV, a method for per-token mixed-precision KV cache transfer in disaggregated LLM serving. It assigns FP16/INT8/INT4 precisions based on token importance and uses a deployment-time probe for model-specific policy selection. Reduces TTFT by 50-62% at a 50% KV transfer budget while minimizing perplexity increase.
* `training` `kernel` [FlashCP: Load-Balanced Communication-Efficient Context Parallelism for LLM Training](http://arxiv.org/abs/2606.08476v1)
  > **TL;DR**: Addresses workload imbalance and communication overhead in context parallelism (CP) for LLM training. Proposes FlashCP with a sharding-aware communication mechanism and a heuristic for near-optimal sharding plans. Achieves up to 1.63x training speedup over state-of-the-art CP frameworks.

### 2026-06-04
* `kernel` `training` [LLM-Based Porting of Optimized C++ to CUDA Through Deoptimization and Reoptimization](http://arxiv.org/abs/2606.06063v1)
  > **TL;DR**: Investigates how CPU-oriented optimizations in C++ code affect LLM-based translation to CUDA for HPC kernels. Proposes a Deopt-Reopt workflow that de-optimizes input code before re-optimizing for GPU. Achieves significant speedups, e.g., for conv2d, depending on the LLM and kernel.
* `serving` [Beyond Greedy Chunking: SLO-Aware Sliding-Window Scheduling for LLM Inference](http://arxiv.org/abs/2606.05933v1)
  > **TL;DR**: Proposes SlidingServe, a scheduling system for online LLM inference that uses a sliding-window and SLO-aware batching. It dynamically chunks requests with a latency predictor and a multi-level priority sorter. Improves service capacity by 30% and reduces SLO violation rate by up to 53%.

### 2026-06-03
* `agentic` `RL` `serving` [Latent Reasoning Guidance for Parallel Code Translation](http://arxiv.org/abs/2606.05518v1)
  > **TL;DR**: Proposes a latent reasoning guidance method to improve autonomous code translation agents. Uses a Process Reward Model (PRM) to score hidden-state trajectories before final code decoding, selecting more promising paths. Increases mean validation rate from 32.89% to 42.1% on a 76-task benchmark.
* `kernel` [SET: Stream-Event-Triggered Scheduling for Efficient CUDA Graph Pipelines](http://arxiv.org/abs/2606.05495v1)
  > **TL;DR**: Aims to minimize GPU kernel scheduling and host-device synchronization overheads. Proposes a CUDA runtime framework with a multi-stream task-parallel pipeline model using event-chaining and work-stealing. Evaluations show 1.15–1.44x speedup over state-of-the-art CUDA graph baselines.
* `serving` [Ekka: Automated Diagnosis of Silent Errors in LLM Inference](http://arxiv.org/abs/2606.04594v1)
  > **TL;DR**: Presents Ekka, an automated system to diagnose silent errors in LLM inference by differentially debugging against a reference implementation. It systematically compares intermediate execution states. Achieves 80% pass@1 and 88% pass@5 diagnosis accuracy on a benchmark of real-world errors.
* `serving` `edge` `networking` [Multi-SPIN: Multi-Access Speculative Inference for Cooperative Token Generation at the Edge](http://arxiv.org/abs/2606.04581v1)
  > **TL;DR**: Proposes Multi-SPIN, a distributed speculative inference system for multi-user edge environments. It jointly optimizes draft lengths and bandwidth allocation to balance computation and communication loads, maximizing token goodput. Achieves up to 88% higher goodput compared to baseline methods.
* `serving` `kernel` [D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models](http://arxiv.org/abs/2606.04446v1)
  > **TL;DR**: Addresses the low acceptance rate of single-sequence drafts in speculative decoding. Proposes D^2SD, which uses dual diffusion drafters to generate a confidence-guided tree of candidate continuations verified via cascade attention. Achieves higher speedup over autoregressive baselines.
* `serving` `kernel` `hardware` [FlexNPU: Transparent NPU Virtualization for Dynamic LLM Prefill-Decode Co-location](http://arxiv.org/abs/2606.04415v1)
  > **TL;DR**: Addresses phase interference in LLM serving by introducing FlexNPU, a transparent virtualization layer for NPUs that enables dynamic scheduling between compute-intensive prefill and memory-bound decode phases. Achieves up to 26.33% higher throughput and reduces TTFT by over 92% compared to static approaches.

### 2026-06-02
* `serving` `networking` [NetKV: Network-Aware Decode Instance Selection for Disaggregated LLM Inference](http://arxiv.org/abs/2606.03910v1)
  > **TL;DR**: Addresses network latency in disaggregated LLM inference by proposing NetKV, a scheduler with a network cost oracle for decode instance selection. It considers topological distance and congestion to reduce Time to First Token. Achieves up to 21.2% lower mean TTFT over round-robin scheduling.
* `serving` `edge` [E2LLM: Towards Efficient LLM Serving in Heterogeneous Edge/Fog Environments](http://arxiv.org/abs/2606.03770v1)
  > **TL;DR**: Presents E2LLM, a framework for LLM serving in constrained edge/fog environments. It uses specialized PREFILL/DECODER model replicas and a Genetic Algorithm to cluster devices, with Dynamic Programming for optimal model partitioning. Reduces average waiting time by >50% versus Splitwise.
* `training` [Demystifying Pipeline Parallelism: First Theory for PipeDream](http://arxiv.org/abs/2606.03498v1)
  > **TL;DR**: Provides a theoretical analysis of pipeline parallelism for distributed training of large models. Introduces Randomized PipeDream (RPD) with a nonconvex convergence guarantee and analyzes the impact of pipeline stages (S) on staleness. Reports that PipeDream outperforms LocalSGD on a language-modeling task.
* `RL` `agentic` `training` [Libra: Efficient Resource Management for Agentic RL Post-Training](http://arxiv.org/abs/2606.03077v1)
  > **TL;DR**: Addresses the challenge of efficient resource management for agentic RL post-training. Proposes Libra, a system with a global GPU planner and a causality-driven scheduler for rollout workloads. Achieves up to 3.0× higher throughput and 2.5× faster convergence.
* `training` `storage` [FOLD: Fuzzy Online Deduplication for Very Large Evolving Datasets via Approximate Nearest Neighbor Search](http://arxiv.org/abs/2606.03001v1)
  > **TL;DR**: Presents FOLD, an online fuzzy deduplication system for dynamic LLM training corpora. Uses an incrementally updated HNSW index with a bitmap representation to avoid costly rescans. Achieves 93-97% recall and up to 2.09x higher throughput at large scales compared to alternatives.
* `serving` `quantization` [DriftSched: Adaptive QoS-Aware Scheduling under Runtime Token Drift for Multi-Tenant GPU Inference](http://arxiv.org/abs/2606.02982v1)
  > **TL;DR**: Addresses runtime token drift degrading QoS in multi-tenant LLM inference. Proposes DriftSched, an adaptive scheduler with workload classification and feedback-driven drift compensation. Reduces median latency by ~42% and P99 latency by ~16% vs. FIFO under GPU contention.
* `agent` `serving` [Agent libOS: A Library-OS-Inspired Runtime for Long-Running, Capability-Controlled LLM Agents](http://arxiv.org/abs/2606.03895v1)
  > **TL;DR**: Presents Agent libOS, a runtime substrate for managing long-running LLM agents as schedulable processes with explicit capabilities and state. The system centralizes authorization at runtime primitives instead of tool boundaries. The prototype implements async scheduling, object memory, and achieves auditable agent execution with 123 regression tests.

### 2026-06-01
* `serving` `offloading` [Not All Errors Are Equal: A Systematic Study of Error Propagation in Large Language Model Inference](http://arxiv.org/abs/2606.02430v1)
  > **TL;DR**: Studies how soft errors propagate in LLM inference. Proposes LLMFI, a fault-injection framework to systematically inject errors into three models across 13 tasks. Identifies critical vulnerability patterns and yields 17 insights for improving reliability.
* `serving` `kernel` [Scaling LLM Inference Beyond Amdahl`s Limits via Eliminating Non-Scalable Overheads](http://arxiv.org/abs/2606.01927v1)
  > **TL;DR**: Investigates how to scale LLM serving beyond Amdahl's Law limits. Presents Albireo, an inference system that increases the optimal tensor parallelism degree by overlapping scheduling, I/O, and compute with sequence-parallel sampling. Achieves up to 1.9x higher throughput than vLLM.
* `serving` `agent` [Observation, Not Prediction: Conversation-Level Disaggregated Scheduling for Agentic Serving](http://arxiv.org/abs/2606.01839v1)
  > **TL;DR**: Addresses schedulings challenges for multi-turn LLM agents. Proposes ConServe, a conversation-level disaggregated scheduler that separates initial prefill from decoding based on observable metrics, eliminating decode-length prediction. Reduces p95 time-to-first-effective-token by 51.08% and improves energy efficiency by 7.51%.
* `training` `networking` [Don't Let a Few Network Failures Slow the Entire AllReduce](http://arxiv.org/abs/2606.01680v1)
  > **TL;DR**: Addresses slowdown in AllReduce collective communication during LLM training caused by network failures. Proposes OptCC, a four-stage pipelined algorithm that approaches a new lower bound on completion time under asymmetric bandwidth. Achieves AllReduce within 2-6% of fault-free performance, versus up to 57% overhead for the state-of-the-art.
* `quantization` `kernel` [TwinQuant: Learnable Subspace Decomposition for 4-Bit LLM Quantization](http://arxiv.org/abs/2606.01556v1)
  > **TL;DR**: Investigates how to maintain high accuracy with aggressive 4-bit weight quantization. Proposes TwinQuant, a method that learns quantization-friendly subspace decompositions for weights and designs a fused kernel for efficient execution. Achieves near-FP16 accuracy and up to 1.8x end-to-end speedup.
* `RAG` `serving` [Self-Conditioned Positional HNSW for Overlap-Aware Retrieval in Chunked-Document RAG Systems: Method and Industrial Evidence-Quality Audit](http://arxiv.org/abs/2606.01542v1)
  > **TL;DR**: Proposes SCP-HNSW, an overlap-aware retrieval method for RAG that appends positional codes to chunk embeddings and uses a query-specific prior to reduce near-duplicate results. Reduces repetition of near-adjacent chunks in top-k retrieval to improve prompt efficiency.
* `multi-modal` `serving` `RAG` [Compliance-Scored Best-of-N Guardrail Orchestration for Multimodal Document Generation in Payments Dispute Defense](http://arxiv.org/abs/2606.01513v1)
  > **TL;DR**: Addresses inefficiency in compliant, multi-modal document generation. Proposes an orchestration layer that generates multiple candidates in parallel, scores them against guardrails, and uses the score for early exit. Achieves 91% compliance, generating 5 attempts within 20 seconds.

### 2026-05-30
* `serving` `MoE` `networking` [ViBE: Co-Optimizing Workload Skew and Hardware Variability for MoE Serving](http://arxiv.org/abs/2606.00735v1)
  > **TL;DR**: Addresses execution-time imbalance in MoE serving from workload skew and hardware variability. Proposes ViBE, which co-optimizes expert placement by profiling expert load and GPU performance to minimize stragglers. Achieves 45% lower P90 time-to-first-token and 14% higher SLO attainment.
* `training` `kernel` [ScanWeaver: Compiler-Driven Parallelization of Affine Recurrences via Associative Scan Lowering](http://arxiv.org/abs/2606.00601v1)
  > **TL;DR**: Investigates how to parallelize input-dependent affine recurrences (e.g., in Mamba models) on GPUs. Proposes ScanWeaver, a compiler framework that transforms recurrences to associative scans and lowers them via MLIR to Blelloch-style GPU kernels. Achieves performance gains over sequential PyTorch and CUDA baselines.
* `agent` `serving` `offloading` [Idleness is Relative: Exploiting Tool-Call Idle Windows for Offloading in Agentic Systems with MORI](http://arxiv.org/abs/2606.00866v1)
  > **TL;DR**: Addresses inefficient KV cache offloading for LLM-based agents with varying tool-call durations. Proposes MORI, a serving system that ranks agent requests by relative idleness to dynamically partition KV cache between GPU HBM and CPU DRAM. Achieves 20-71% higher throughput and 18-43% lower TTFT.

### 2026-05-29
* `training` `MoE` `agent` [PithTrain: A Compact and Agent-Native MoE Training System](http://arxiv.org/abs/2605.31463v1)
  > **TL;DR**: Proposes PithTrain, a Mixture-of-Experts training system designed for high agent-task efficiency. The framework is built on agent-native principles for automation and extensibility. It matches production throughput while reducing Agent Turns by 62% on framework development tasks.
* `training` `RL` `agentic` [Federated Variational Preference Alignment with Gumbel-Softmax Prior for Personalized User Preferences](http://arxiv.org/abs/2605.30873v1)
  > **TL;DR**: Addresses how to perform personalized preference alignment for LLMs in federated learning without collapsing user-specific intents. Proposes FedVPA-GP with a federated mixture prior and orthogonal loss to stabilize variational inference. Improves personalization over monolithic baselines, enabling dynamic preference switching.
* `training` `serving` `storage` [Reducing the GPU Memory Bottleneck with Lossless Compression for ML -- Extended](http://arxiv.org/abs/2605.30728v1)
  > **TL;DR**: Reduces GPU memory bottlenecks in ML workloads via lossless compression to minimize PCIe transfers. Introduces Invariant Bit Packing to eliminate redundant bits and uses warp-parallel decompression. Achieves 24% faster LLM inference and 74% faster GNN training.

### 2026-05-28
* `serving` `offloading` `quantization` [RTP-LLM: High-Performance Alibaba LLM Inference Engine](http://arxiv.org/abs/2605.29639v1)
  > **TL;DR**: Presents RTP-LLM, a high-performance inference engine for industrial LLM deployment. Key designs include Prefill-Decode Disaggregation, hierarchical KV cache management, and modular speculative decoding. Achieves 35-37% reduction in P95 time-to-first-token latency and 1.12x-2.48x throughput improvement in speculative decoding.

### 2026-05-27
* `agent` `serving` `networking` [SwarmHarness: Skill-Based Task Routing via Decentralized Incentive-Aligned AI Agent Networks](http://arxiv.org/abs/2605.28764v1)
  > **TL;DR**: Presents a decentralized protocol to share idle compute for AI tasks. Combines a DHT for discovery, a skill-based router, and a Shapley-value-based credit system to create a self-regulating network. Reduces reliance on centralized infrastructure by enabling direct peer-to-peer compute provisioning.
* `serving` `MoE` `networking` [How Far Can Disaggregation Go? A Design-Space Exploration of Attention-FFN Disaggregation for Efficient MoE LLM Serving](http://arxiv.org/abs/2605.28302v1)
  > **TL;DR**: Explores when Attention-FFN Disaggregation (AFD) benefits MoE LLM serving. Proposes a framework combining kernel profiling and network simulation to optimize throughput under TTFT/TPOT SLOs. AFD achieves 4k tokens/s for DeepSeek-V3.2 where non-AFD deployments fail.
* `offline` `serving` `kernel` [SiDP: Memory-Efficient Data Parallelism for Offline LLM Inference](http://arxiv.org/abs/2605.28095v1)
  > **TL;DR**: Addresses memory limitations for large-batch offline LLM inference in data-parallel setups. Proposes SiDP, which distributes model weights across GPUs and uses NVLink for on-demand access via Weight-as-a-Service and Compute-as-a-Service modes. Achieves up to 1.5x higher throughput over vLLM by increasing usable KV cache capacity.
* `training` `networking` [Throughput-Optimized Networks at Scale](http://arxiv.org/abs/2605.27963v1)
  > **TL;DR**: Addresses how to design optimal network topologies for large-scale AI training clusters. Proposes TONS, an automated synthesis framework using linear optimization to maximize throughput. Achieves geometric mean speedups of 2.1x over best TPU torus variants on all-to-all traffic.
* `training` `multi-modal` `kernel` [Addressing Variable Heterogeneity in Distributed Multimodal Training with Entrain](http://arxiv.org/abs/2605.27918v1)
  > **TL;DR**: Proposes Entrain, a distributed MLLM training framework that handles data heterogeneity by using macroscopic batch profiling to determine a static model-parallel configuration and a hierarchical microbatch assignment algorithm. Reduces workload variability by 10.6× and improves training throughput by 1.40×.

### 2026-05-26
* `training` `multi-modal` `kernel` [Heterogeneous Parallelism for Multimodal Large Language Model Training](http://arxiv.org/abs/2605.27678v1)
  > **TL;DR**: Addresses throughput limitations in multimodal LLM training from mismatched sharding needs. Proposes heterogeneous parallelism, allowing independent module layouts with boundary communicators for layout transforms. Achieves up to 49.3% higher TFLOPS/GPU with colocated execution.
* `edge` `agent` [The Energy Blind Spot: NVIDIA's Flagship Edge AI Hardware Cannot Support Process-Level Energy Attribution](http://arxiv.org/abs/2605.27599v1)
  > **TL;DR**: Evaluates energy observability for agentic AI on NVIDIA's GB10 edge hardware. Identifies a lack of CPU power monitoring and proposes an external metering calibration method. Reports that CPU-side processing accounts for up to 44% of total dynamic energy in agentic workloads.
* `MoE` `offloading` `serving` [ReMoE: Boosting Expert Reuse through Router Fine-Tuning in Memory-Constrained MoE LLM Inference](http://arxiv.org/abs/2605.27081v1)
  > **TL;DR**: Addresses high I/O overhead in memory-constrained MoE model inference caused by expert evictions. Proposes ReMoE, a router fine-tuning framework that increases expert reuse to align with cache locality. Improves throughput by 8.4% under vLLM and reduces Time Per Output Token by up to 49.8% on edge devices.
* `training` `networking` [Revisiting Bruck: Phase-Efficient All-to-All Communication in Reconfigurable Networks](http://arxiv.org/abs/2605.26930v1)
  > **TL;DR**: Reduces All-to-All communication bottleneck in distributed ML training on reconfigurable networks. Proposes ReTri, a bidirectional schedule using ternary block propagation to amortize topology reconfiguration delays. Achieves up to 10x lower completion time vs. static networks.
* `serving` `kernel` [Characterization-Guided GPU Fault Resilience in NVIDIA MPS](http://arxiv.org/abs/2605.26461v1)
  > **TL;DR**: Addresses the problem of weak fault resilience in NVIDIA MPS, which causes process-wide failures. Proposes two software mechanisms for fault isolation in the GPU driver and fast recovery using virtual memory. Reduces the GPU idle time after a fault by 97% with under 5% performance overhead.

### 2026-05-25
* `RAG` `serving` `networking` [An Efficient and Privacy-Preserving Architecture for Cross-Institutional Collaborative RAG](http://arxiv.org/abs/2605.25716v1)
  > **TL;DR**: Addresses the challenge of preserving privacy in cross-institutional RAG systems. Proposes FedRAG, a framework using a Scrambled Distributed Attention protocol with feature scrambling and token permutation for distributed inference. Achieves 62x latency reduction over secure baselines with <0.1% utility degradation.
* `offline` `agent` `RAG` [Neural Router: Semantic Content Matching for Agentic AI](http://arxiv.org/abs/2605.25701v1)
  > **TL;DR**: Investigates how to use LLMs as a semantic matching engine for agentic pub/sub systems on edge-cloud continuum. Proposes a CoverAndMerge compression pipeline and algorithms for offline multi-label retrieval. Achieves a context-window crossover point that reduces LLM invocations while maintaining accuracy.
* `edge` `serving` `networking` [Profiling-Driven Adaptive Distributed Transformer Inference on Embedded Edge Deployment](http://arxiv.org/abs/2605.25682v1)
  > **TL;DR**: Investigates how to achieve efficient distributed Transformer inference on resource-constrained edge devices. Proposes Prism, which uses lightweight profiling and compression to adaptively choose between local and distributed execution. Reduces latency by 65-77% and energy consumption by 34-52% compared to a static distributed setup.
* `serving` `kernel` `hardware` [Bandwidth-Aware LLM Inference on Heterogeneous Many-Core Supercomputers](http://arxiv.org/abs/2605.25655v1)
  > **TL;DR**: Presents THInfer, a hardware-aware LLM inference framework optimized for bandwidth-constrained many-core processors. It uses hand-optimized kernels, computation graph fusion, and a Prefill-Buffer-Decode pipeline with hybrid parallelism. Achieves 62-84% higher throughput on Llama models compared to GPU baselines.
* `training` `serving` `hardware` [Fine-Tuning and Serving Gemma 4 31B on Google Cloud TPU: A Technical Comparison with GPU Baselines](http://arxiv.org/abs/2605.25645v1)
  > **TL;DR**: Presents an end-to-end system for fine-tuning and serving Gemma 4 31B on Google Cloud TPUs. Compares TPU v5p-8 (training) and v6e-8 (inference) against an H100 GPU baseline using adapted pipelines. Achieves 1.61x faster training at 2.12x lower cost and 2x lower time-to-first-token on TPUs.
* `diffusion` `serving` `networking` [DisagFusion: Asynchronous Pipeline Parallelism and Elastic Scheduling for Disaggregated Diffusion Serving](http://arxiv.org/abs/2605.25550v1)
  > **TL;DR**: Addresses performance bottlenecks in disaggregated diffusion model serving. Proposes DisagFusion, which uses asynchronous pipeline parallelism to overlap computation/communication and elastic hybrid scheduling. Achieves 3.4x-20.5x higher throughput and 18.5x lower latency versus a monolithic baseline.
* `training` `networking` [Bandwidth-Aware and Cost-Efficient Pipeline Parallel Scheduling in Geo-Distributed LLM Training](http://arxiv.org/abs/2605.25375v1)
  > **TL;DR**: Proposes BACE-Pipe, a scheduling framework for geo-distributed LLM training. It combines dynamic job prioritization, bandwidth-aware pipeline pathfinding, and cost-minimizing resource allocation to optimize job execution order and GPU placement. Achieves 27.9%-64.7% lower JCT and 12.6%-30.6% lower electricity cost.

### 2026-05-24
* `serving` `quantization` [Kavier: Exploring Performance, Sustainability, and Efficiency of LLM Ecosystems under Inference through Cache-Aware Discrete-Event Simulation](http://arxiv.org/abs/2605.25247v1)
  > **TL;DR**: Proposes Kavier, a cache-aware discrete-event simulator for predicting LLM ecosystem performance, sustainability, and efficiency during inference. The method is based on a new reference architecture and models KV-caching/prompt prefix caching. Experiments show accurate and time-efficient prediction for large-scale scenarios.
* `serving` `diffusion` `kernel` [Optimus: Elastic Decoding for Efficient Diffusion LLM Serving](http://arxiv.org/abs/2605.24832v1)
  > **TL;DR**: Addresses inefficient GPU utilization in LLM serving caused by fixed-granularity diffusion decoding. Proposes Optimus, a system with elastic decoding that dynamically adjusts chunk sizes and uses saturation-aware scheduling. Achieves up to 6.1x higher throughput than autoregressive decoding.

### 2026-05-22
* `training` `MoE` `kernel` [HyperParallel-MoE: Multi-Core Interleaved Scheduling for Fast MoE Training on Ascend NPUs](http://arxiv.org/abs/2605.23764v1)
  > **TL;DR**: Proposes HyperParallel-MoE, a compilation and scheduling framework for MoE training on Ascend NPUs. It statically schedules tile-level tasks across AIC and AIV units for fine-grained overlap of computation and communication. Reduces Dispatch-to-Combine MoE-FFN latency by up to 1.58x.
* `serving` `kernel` [AlignedServe: Orchestrating Prefix-aware Batching to Build a High-throughput and Computing-efficient LLM Serving System](http://arxiv.org/abs/2605.23389v1)
  > **TL;DR**: Addresses iteration-level inefficiencies in LLM serving caused by KV caches of varying lengths. Proposes AlignedServe, which groups requests by KV-cache length and uses a GPU-to-GPU prefetch architecture. Improves decoding throughput by up to 1.98x.
* `serving` `edge` `offloading` [XWind: A Cross-site Router for Large Language Model Inference Serving at Renewable Energy Farms](http://arxiv.org/abs/2605.23348v1)
  > **TL;DR**: Proposes AI Greenferencing, deploying LLM inference at wind farms to use renewable energy. Builds XWind, a reactive router using latency and KV-cache to dynamically distribute requests across sites. Reduces P99 end-to-end latency by up to 52% and 98% over baselines.
* `agentic` `training` `RL` [Inductive Deductive Synthesis: Enabling AI to Generate Formally Verified Systems](http://arxiv.org/abs/2605.23109v1)
  > **TL;DR**: Presents an agentic LLM system for synthesizing formally verified distributed systems. Combines inductive and deductive synthesis to jointly generate implementations and proofs, learning from failed attempts. Achieves a 200x speedup in synthesis time over expert effort for verified key-value stores.

### 2026-05-21
* `training` `storage` [Orbax: Distributed Checkpointing with JAX](http://arxiv.org/abs/2605.23066v1)
  > **TL;DR**: Proposes Orbax, a standardized checkpointing library for JAX to manage distributed ML model checkpoints. It provides a modular abstraction for saving/loading from accelerator systems. Achieves up to 3.5x faster saving and 2x faster loading than PyTorch counterparts.
* `training` `networking` `kernel` [Exploiting Multicast for Accelerating Collective Communication](http://arxiv.org/abs/2605.22428v1)
  > **TL;DR**: Investigates how to reduce collective communication latency (AllGather, AlltoAll) for large model training. Proposes MultiWrite, a novel multicast-based semantic that eliminates redundant data transmission. Achieves up to 33% latency reduction on commercially deployed NPUs.
* `serving` `offloading` `kernel` [Asymmetric Virtual Memory Paging for Hybrid Mamba-Transformer Inference](http://arxiv.org/abs/2605.22416v1)
  > **TL;DR**: Proposes Asymmetric Virtual Memory Paging (AVMP) for hybrid Mamba-Transformer inference, separating KV cache and SSM state pools behind a virtual address space with dynamic capacity migration. Reduces OOM events by 7.6% and increases throughput up to 13.3x.
* `training` `edge` `kernel` [LiveR: Fine-Grained Elasticity via Live Reconfiguration for Model Training](http://arxiv.org/abs/2605.22014v1)
  > **TL;DR**: Presents LiveR, a live reconfiguration runtime for elastic LLM training that avoids stop-and-restart. It asynchronously prepares a new parallel topology and streams state directly between workers, reducing reconfiguration downtime from minutes to seconds (14x-23x speedup) and sustaining 99% training goodput.
* `RAG` `hardware` [NasZip: Software and Hardware Co-Design to Accelerate Approximate Nearest Neighbor Search with DIMM-Based Near-Data Processing](http://arxiv.org/abs/2605.21952v1)
  > **TL;DR**: Proposes a hardware-software co-design (NASZIP) to accelerate memory-bound nearest neighbor search for RAG systems. Combines near-data processing with a novel PCA-guided early exiting and a bit-level dynamic-float scheme. Achieves a 1.69x speedup over the state-of-the-art NDP accelerator ANSMET.
* `agentic` [DeltaBox: Scaling Stateful AI Agents with Millisecond-Level Sandbox Checkpoint/Rollback](http://arxiv.org/abs/2605.22781v1)
  > **TL;DR**: Proposes DeltaBox, an OS-level sandbox for stateful AI agents, using DeltaState abstraction and copy-on-write mechanisms for filesystem (DeltaFS) and process state (DeltaCR) to enable fast checkpoint/rollback. Achieves millisecond-level latencies (14ms checkpoint, 5ms rollback), enabling significantly more state exploration.

### 2026-05-20
* `serving` `MoE` `quantization` [PALS: Power-Aware LLM Serving for Mixture-of-Experts Models](http://arxiv.org/abs/2605.21427v1)
  > **TL;DR**: Proposes PALS, a power-aware LLM serving runtime that optimizes GPU power caps with software parameters like batch size. It uses offline modeling and a feedback controller to maximize energy efficiency. Achieves 26.3% higher energy efficiency and 4-7x fewer QoS violations under power constraints.
* `serving` `kernel` [Frontier: Towards Comprehensive and Accurate LLM Inference Simulation](http://arxiv.org/abs/2605.21312v1)
  > **TL;DR**: Presents Frontier, a high-fidelity discrete-event simulator for modern disaggregated LLM serving. It models disaggregated execution, runtime optimizations, and stateful workloads to accurately predict performance. Achieves an average throughput error below 4% and reduces end-to-end latency error to 6.4% vs. 44.9% for prior simulators.
* `MoE` `training` `networking` [Diagnosing Overhead in Dispatch Operations: Cross-architecture Observatory](http://arxiv.org/abs/2605.20982v1)
  > **TL;DR**: Investigates assumptions about AlltoAll communication bottlenecks in Mixture-of-Experts (MoE) training. Uses DODOCO to analyze real MoE model checkpoints and finds routing imbalance is model-intrinsic, not system-correctable. Shows real-text workloads yield up to 2.35x lower routing imbalance than mock tokens.
* `training` `sparse` `networking` [LOSCAR-SGD: Local SGD with Communication-Computation Overlap and Delay-Corrected Sparse Model Averaging](http://arxiv.org/abs/2605.20866v1)
  > **TL;DR**: Proposes LOSCAR-SGD, a distributed training method combining local steps, sparse communication, and overlap to reduce communication bottlenecks. Uses a delay-corrected merge rule for model averaging. Achieves reduced training time while maintaining convergence for smooth non-convex problems.
* `RL` `serving` `training` [PlexRL: Cluster-Level Orchestration of Serviceized LLM Execution for RLVR](http://arxiv.org/abs/2605.20863v1)
  > **TL;DR**: Addresses the inefficiency of RLVR training, which suffers from anti-correlated idle times. Proposes PlexRL, a cluster-level runtime that time-slices shared LLM services across jobs to fill idle periods. Reduces user GPU hour cost by up to 37.58%.
* `edge` `kernel` `quantization` [Llamas on the Web: Memory-Efficient, Performance-Portable, and Multi-Precision LLM Inference with WebGPU](http://arxiv.org/abs/2605.20706v1)
  > **TL;DR**: Presents LlamaWeb, a WebGPU backend for browser-based LLM inference. Uses static memory planning and a tunable, templated kernel library for multiple quantization formats. Reduces memory usage by 29-33% and increases decode throughput by 45-69% versus existing browser frameworks.

### 2026-05-19
* `serving` `MoE` `kernel` [GEM: GPU-Variability-Aware Expert to GPU Mapping for MoE Systems](http://arxiv.org/abs/2605.19945v1)
  > **TL;DR**: Addresses straggler GPUs in MoE inference caused by suboptimal expert placement. Proposes GEM, a variability-aware mapping that assigns token loads to match GPU speeds and separates simultaneously used experts. Reduces end-to-end latency by up to 16.5%.
* `serving` `thinking` `MoE` [Understanding Inference Scaling for LLMs: Bottlenecks, Trade-offs, and Performance Principles](http://arxiv.org/abs/2605.19775v1)
  > **TL;DR**: Characterizes the system bottlenecks for scaling reasoning-based LLM inference. Analyzes performance of models from 8B to 671B parameters under different parallelism strategies (Data, Tensor, Pipeline). Identifies a crossover point (~32B) where tensor parallelism becomes favorable for overcoming KV-cache fragmentation and memory bottlenecks.

### 2026-05-18
* `training` `video` `quantization` [LongLive-2.0: An NVFP4 Parallel Infrastructure for Long Video Generation](http://arxiv.org/abs/2605.18739v2)
  > **TL;DR**: Presents LongLive-2.0, an NVFP4-based parallel infrastructure for long video generation. Introduces sequence-parallel AR training and W4A4 NVFP4 inference with quantized KV cache to address memory and speed bottlenecks. Achieves up to 2.15x training speedup and 1.84x inference speedup.

### 2026-05-13
* `edge` `serving` `offloading` [PipeSD: An Efficient Cloud-Edge Collaborative Pipeline Inference Framework with Speculative Decoding](http://arxiv.org/abs/2605.13319v2)
  > **TL;DR**: Aims to improve cloud-edge collaborative LLM inference using speculative decoding. Proposes PipeSD with token-batch pipeline scheduling and dual-threshold verification triggering. Achieves 1.16x-2.16x speedup and reduces energy consumption by 14.3%-25.3%.

### 2026-05-12
* `serving` `agentic` [Kairos: A Scalable Serving System for Physical AI](http://arxiv.org/abs/2605.11381v1)
  > **TL;DR**: Addresses the mismatch between digital AI serving systems and physical AI workloads requiring multiple inference-action rounds. Introduces Kairos, a multi-robot serving system that treats generate-execute loops as first-class citizens with execution phase involvement. Reduces average end-to-end task latency by 31.8–66.5% over state-of-the-art systems.

### 2026-05-11
* `training` `multi-modal` `kernel` [Accelerating Compound LLM Training Workloads with Maestro](http://arxiv.org/abs/2605.10501v1)
  > **TL;DR**: Addresses inefficiencies in compound LLM training workloads with heterogeneous components and dynamic activation. Proposes Maestro, a section-centric framework with component-aware parallelism and wavefront scheduling. Reduces GPU consumption by ~40% on knowledge distillation and MLLM training workloads.

### 2026-05-08
* `serving` `RAG` `multi-modal` [FATE: Future-State-Aware Scheduling for Heterogeneous LLM Workflows](http://arxiv.org/abs/2605.07238v1)
  > **TL;DR**: Proposes FATE, a scheduler for multi-stage LLM workflows that considers how current scheduling decisions affect future execution state (model residency, locality, prefix reuse) in downstream stages. Uses frontier planning and state-aware scoring to reduce makespan by 32.5% and P95 latency by 32.3% over RoundRobin.

### 2026-05-07
* `MoE` `serving` `kernel` [Relay Buffer Independent Communication over Pooled HBM for Efficient MoE Inference on Ascend](http://arxiv.org/abs/2605.06055v1)
  > **TL;DR**: Presents a relay-buffer-free communication design for MoE inference to reduce dispatch and combine bottlenecks. Uses direct placement into globally pooled HBM with lightweight control state instead of intermediate buffers. On Ascend systems, improves TTFT while maintaining competitive TPOT under latency constraints.

### 2026-05-04
* `serving` `scheduling` [Taming Request Imbalance: SLO-Aware Scheduling for Disaggregated LLM Inference](http://arxiv.org/abs/2605.02329v1)
  > **TL;DR**: Addresses SLO violations caused by imbalanced request lengths in disaggregated LLM inference. Proposes Kairos, an SLO-aware scheduler with urgency-based priority for prefill and slack-guided adaptive batching for decode. Improves end-to-end SLO attainment by up to 33.8% compared to baselines.

### 2026-04-29
* `RL` `training` `MoE` [DORA: A Scalable Asynchronous Reinforcement Learning System for Language Model Training](http://arxiv.org/abs/2604.26256v1)
  > **TL;DR**: Addresses long-tailed trajectory bottlenecks in asynchronous RL training for LLMs. Proposes DORA with multi-version streaming rollout to maintain policy consistency while eliminating pipeline bubbles. Achieves 2-3× higher throughput than state-of-the-art systems without compromising convergence.

### 2026-04-24
* `edge` `serving` `quantization` [Network Edge Inference for Large Language Models: Principles, Techniques, and Opportunities](http://arxiv.org/abs/2604.22906v1)
  > **TL;DR**: Explores how to enable LLM inference on resource-constrained edge devices. Surveys system architectures, model optimization (quantization, pruning), and resource scheduling techniques. Identifies challenges and state-of-the-art methods for reducing memory/compute demands in edge deployments.

### 2026-04-20
* `kernel` `serving` `training` [GPUOS: A GPU Operating System Primitive for Transparent Operation Fusion](http://arxiv.org/abs/2604.17861v1)
  > **TL;DR**: Addresses kernel launch overhead bottleneck in DL workloads with small tensor operations. Proposes GPUOS, a persistent GPU kernel runtime with JIT operator injection via NVRTC. Achieves up to 15.3x speedup over PyTorch on micro-batched inference and attention workloads.

### 2026-04-13
* `training` `networking` [ResBM: Residual Bottleneck Models for Low-Bandwidth Pipeline Parallelism](http://arxiv.org/abs/2604.11947v1)
  > **TL;DR**: Proposes Residual Bottleneck Model (ResBM) for low-bandwidth pipeline parallelism training. Introduces an architecture with residual encoder-decoder bottlenecks across pipeline boundaries to compress activations. Achieves 128x activation compression without significant convergence degradation.

### 2026-04-10
* `edge` `quantization` `serving` [EdgeFlow: Fast Cold Starts for LLMs on Mobile Devices](http://arxiv.org/abs/2604.09083v1)
  > **TL;DR**: Addresses high cold-start latency for LLM inference on mobile devices. Proposes EdgeFlow, a framework with adaptive quantization, efficient data packing, and a granular CPU-NPU pipeline. Reduces cold-start latency by up to 4.07x compared to state-of-the-art mobile frameworks.

### 2026-04-09
* `serving` `kernel` [SMART: When is it Actually Worth Expanding a Speculative Tree?](http://arxiv.org/abs/2604.09731v1)
  > **TL;DR**: Addresses the inefficiency of tree-based speculative decoding by proposing SMART, a hardware-aware framework that uses marginal benefit-cost analysis to optimize tree expansion. Achieves 15.4-20.0% additional speedup over state-of-the-art methods across LLMs and MLLMs.

### 2026-04-08
* `serving` `offloading` [Scheduling the Unschedulable: Taming Black-Box LLM Inference at Scale](http://arxiv.org/abs/2604.06970v1)
  > **TL;DR**: Proposes a client-side scheduler for black-box LLM APIs that uses token count predictions to optimize request scheduling via allocation, ordering, and overload control layers. Achieves 100% deadline satisfaction and keeps short-request P95 latency within tens of milliseconds of isolated performance under high congestion.

### 2026-04-07
* `serving` `offloading` `kernel` [ForkKV: Scaling Multi-LoRA Agent Serving via Copy-on-Write Disaggregated KV Cache](http://arxiv.org/abs/2604.06370v1)
  > **TL;DR**: Presents ForkKV, a serving system for multi-LoRA agents that addresses the KV cache divergence problem. It uses a fork with copy-on-write memory paradigm and a DualRadixTree architecture to decouple the cache, with a ResidualAttention kernel for reconstruction. Achieves up to 3.0x higher throughput.

### 2026-04-06
* `serving` `offloading` `networking` [Communication-Efficient Collaborative LLM Inference over LEO Satellite Networks](http://arxiv.org/abs/2604.04654v1)
  > **TL;DR**: Addresses high latency and memory constraints for LLM inference on LEO satellites. Proposes splitting models across satellites with pipeline parallelism and adaptive activation compression, optimizing strategies via graph search. Reduces inference delay by 42% and communication overhead by 71% with <1% accuracy loss.

### 2026-04-03
* `serving` `kernel` `multi-modal` [TokenDance: Scaling Multi-Agent LLM Serving via Collective KV Cache Sharing](http://arxiv.org/abs/2604.03143v1)
  > **TL;DR**: Addresses KV cache redundancy in multi-agent LLM serving with synchronized rounds. Proposes TokenDance with collective KV cache sharing and diff-aware storage for sibling caches. Achieves 11-17x KV cache compression and supports 2.7x more concurrent agents than vLLM.

### 2026-04-01
* `training` `MoE` `kernel` [Scalable Pretraining of Large Mixture of Experts Language Models on Aurora Super Computer](http://arxiv.org/abs/2604.00785v1)
  > **TL;DR**: Presents Optimus, a training library for scalable pretraining of large MoE LLMs on the Aurora supercomputer. It uses custom GPU kernels for expert computation and an EP-aware sharded optimizer. Achieves 90% scaling efficiency at 12,288 GPU tiles and up to 1.71x training speedup.

### 2026-03-30
* `kernel` `quantization` `serving` [ITQ3_S: High-Fidelity 3-bit LLM Inference via Interleaved Ternary Quantization with Rotation-Domain Smoothing](http://arxiv.org/abs/2603.27914v1)
  > **TL;DR**: Presents ITQ3_S, a 3-bit weight quantization method for LLMs using rotation-domain smoothing via FWHT to handle outliers. Integrates a mathematically exact dequantization kernel fused in CUDA shared memory. Achieves perplexity competitive with FP16 while providing 1.5× higher throughput than 4-bit methods.

### 2026-03-19
* `agent` `serving` `offloading` [Act While Thinking: Accelerating LLM Agents via Pattern-Aware Speculative Tool Execution](http://arxiv.org/abs/2603.18897v1)
  > **TL;DR**: Addresses tool latency bottlenecks in LLM agents by proposing PASTE, a method that speculatively executes tools based on predictable control flows and data dependencies. This reduces average task completion time by 48.5% and improves throughput by 1.8x.

### 2026-03-18
* `serving` `networking` [Multi-stage Flow Scheduling for LLM Serving](http://arxiv.org/abs/2603.17456v1)
  > **TL;DR**: Addresses LLM serving TTFT SLO violations caused by network contention in multi-stage workflows. Proposes MFS, a flow scheduler using a Reverse Multi-Level Queue to approximate Least-Laxity-First scheduling. Improves TTFT SLO attainment by 1.2x to 2.4x over baselines.
* `serving` `networking` [The 1/W Law: An Analytical Study of Context-Length Routing Topology and GPU Generation Gains for LLM Inference Energy Efficiency](http://arxiv.org/abs/2603.17280v1)
  > **TL;DR**: Analytically studies energy efficiency (tokens per watt) of LLM inference, showing it halves as context window doubles (1/W law). Proposes context-length routing topology (FleetOpt) to optimize GPU utilization. FleetOpt achieves 2.5x better tok/W over a homogeneous H100 fleet.

### 2026-03-17
* `serving` `offloading` [FleetOpt: Analytical Fleet Provisioning for LLM Inference with Compress-and-Route as Implementation Mechanism](http://arxiv.org/abs/2603.16514v1)
  > **TL;DR**: Presents FleetOpt, an analytical framework for cost-optimal GPU fleet provisioning for LLM inference, using a two-pool architecture and a Compress-and-Route mechanism to mitigate cost cliffs. Achieves 6-82% GPU cost reduction versus a homogeneous fleet on production traces.
* `training` `offloading` [An Efficient Heterogeneous Co-Design for Fine-Tuning on a Single GPU](http://arxiv.org/abs/2603.16428v1)
  > **TL;DR**: Addresses the memory bottleneck of fine-tuning LLMs on a single GPU. Proposes SlideFormer, a system with a sliding window engine that overlaps GPU compute with CPU updates and heterogeneous memory management. Enables fine-tuning of 123B models on a single RTX 4090 with 1.4-6.27x higher throughput.
* `serving` [inference-fleet-sim: A Queueing-Theory-Grounded Fleet Capacity Planner for LLM Inference](http://arxiv.org/abs/2603.16054v1)
  > **TL;DR**: Addresses how to determine the minimum-cost GPU fleet configuration for LLM inference. Proposes inference-fleet-sim, a tool combining M/G/c queueing theory and discrete-event simulation with a physics-informed GPU model. Empirically finds configurations meeting P99 TTFT SLOs that simple analysis gets wrong.

### 2026-03-16
* `hardware` `serving` `kernel` [DUET: Disaggregated Hybrid Mamba-Transformer LLMs with Prefill and Decode-Specific Packages](http://arxiv.org/abs/2603.15530v1)
  > **TL;DR**: Proposes DUET, a disaggregated accelerator with specialized packages for prefill and decode phases of hybrid Mamba-Transformer LLMs. Achieves 4x faster time to first token and 1.5x lower time between tokens vs. NVIDIA B200 GPU.
* `serving` `kernel` [LMetric: Simple is Better - Multiplication May Be All You Need for LLM Request Scheduling](http://arxiv.org/abs/2603.15202v1)
  > **TL;DR**: Proposes LMetric, a simple multiplicative score combining KV cache affinity and load balancing indicators for LLM request scheduling. Eliminates hyperparameter tuning while reducing TTFT by up to 92% and TPOT by 21% compared to vLLM-v1.
* `agent` `networking` [Token Coherence: Adapting MESI Cache Protocols to Minimize Synchronization Overhead in Multi-Agent LLM Systems](http://arxiv.org/abs/2603.15183v1)
  > **TL;DR**: Addresses synchronization overhead scaling O(n×S×|D|) in multi-agent LLM systems. Proposes Token Coherence, adapting MESI cache protocols for artifact synchronization with lazy invalidation. Achieves 95% token savings at V=0.05, reducing cost to O((n+W)×|D|).
* `training` `serving` [Guaranteeing Semantic and Performance Determinism in Flexible GPU Sharing](http://arxiv.org/abs/2603.15042v2)
  > **TL;DR**: Proposes DetShare, a GPU sharing system using GPU coroutines for deterministic, transparent resource allocation. It decouples logical contexts from physical resources for fine-grained sharing. Reduces P99 tail latency by 15.1% and TPOT SLO violations by 21.2%.
* `training` `inference` `kernel` [Fold-CP: A Context Parallelism Framework for Biomolecular Modeling](http://arxiv.org/abs/2603.14806v1)
  > **TL;DR**: Presents Fold-CP, a context parallelism framework for biomolecular models like AlphaFold3 to overcome GPU memory limits. Uses multidimensional primitives to parallelize dense triangular updates and local attention. Enables prediction of assemblies exceeding 30,000 residues with O(N²/P) memory scaling on 64 GPUs.
* `serving` [LMetric: Simple is Better - Multiplication May Be All You Need for LLM Request Scheduling](http://arxiv.org/abs/2603.15202v1)
  > **TL;DR**: Investigates efficient LLM inference scheduling by proposing LMetric, which uses multiplication of KV cache reuse and load balancing indicators as a scheduling score. Requires no hyperparameter tuning. Reduces TTFT by up to 92% and TPOT by 21% compared to vLLM-v1.
* `training` `serving` [Guaranteeing Semantic and Performance Determinism in Flexible GPU Sharing](http://arxiv.org/abs/2603.15042v2)
  > **TL;DR**: Addresses GPU sharing trade-offs between coarse- and fine-grained multiplexing for ML workloads. Introduces DetShare, using GPU coroutines for transparent, deterministic context migration and scheduling. Reduces P99 tail latency by 15.1% and improves training throughput by 79.2%.

### 2026-03-15
* `agent` `serving` [AeroGen: Agentic Drone Autonomy through Single-Shot Structured Prompting & Drone SDK](http://arxiv.org/abs/2603.14236v1)
  > **TL;DR**: Presents AeroGen, a framework for generating correct drone autonomy programs using LLMs. Combines structured guardrail prompting with a dedicated SDK to enforce constraints via system context. Successfully generates ~40 lines of deployable code in ~20s per mission with improved robustness.

### 2026-03-14
* `hardware` `networking` [The Forward-In-Time-Only Assumption in SmartNIC Resource Management: A Critique of Wave and the Case for Bilateral Interaction](http://arxiv.org/abs/2603.13750v1)
  > **TL;DR**: Critiques the Forward-In-Time-Only communication model in SmartNIC resource management (exemplified by Wave) for causing decision staleness and high latency penalties. Proposes bilateral swap primitives on the same IPU hardware to dissolve latency/atomicity issues, eliminating the 350% degradation seen in Wave.
* `edge` `serving` `multi-modal` [Audo-Sight: AI-driven Ambient Perception Across Edge-Cloud for Blind and Low Vision Users](http://arxiv.org/abs/2603.13668v1)
  > **TL;DR**: Proposes Audo-Sight, an edge-cloud system for low-latency AI-powered ambient perception. Uses intent-based dynamic routing and a fusion engine to combine fast edge and accurate cloud responses. Achieves 80% faster output for urgent tasks versus cloud-only.

### 2026-03-13
* `agent` `RL` `training` [ARL-Tangram: Unleash the Resource Efficiency in Agentic Reinforcement Learning](http://arxiv.org/abs/2603.13019v1)
  > **TL;DR**: Addresses resource inefficiency in Agentic RL workloads requiring external compute. Proposes ARL-Tangram, a system with action-level orchestration and elastic scheduling for fine-grained resource sharing. Improves average action completion time by 4.3x and reduces external resource usage by 71.2%.
* `serving` `offloading` [Serving Hybrid LLM Loads with SLO Guarantees Using CPU-GPU Attention Piggybacking](http://arxiv.org/abs/2603.12831v1)
  > **TL;DR**: Proposes OmniServe, a system using CPU-GPU Attention Piggybacking to dynamically offload Best-Effort requests' attention to CPUs, mitigating interference with Latency-Sensitive services. Achieves 1.48x higher SLO attainment and 9.85x higher BE throughput.
* `multi-modal` `serving` [Cost-Efficient Multimodal LLM Inference via Cross-Tier GPU Heterogeneity](http://arxiv.org/abs/2603.12707v1)
  > **TL;DR**: Proposes HeteroServe, a system for cost-efficient multimodal LLM inference by exploiting the modality boundary for partitioning. Enables deployment on heterogeneous GPU tiers (PCIe) instead of high-bandwidth links. Achieves 37% higher Tokens/$ and 54% higher throughput versus vLLM.
* `serving` `agent` [AgentRM: An OS-Inspired Resource Manager for LLM Agent Systems](http://arxiv.org/abs/2603.13110v1)
  > **TL;DR**: Proposes AgentRM, an OS-inspired resource manager for LLM agents to address scheduling failures and context degradation. Uses a Multi-Level Feedback Queue scheduler and a three-tier Context Lifecycle Manager. Achieves an 86% reduction in P95 latency and eliminates zombie agents.

### 2026-03-12
* `serving` `multi-modal` [Cornserve: A Distributed Serving System for Any-to-Any Multimodal Models](http://arxiv.org/abs/2603.12118v1)
  > **TL;DR**: Presents Cornserve, a distributed serving system for Any-to-Any multimodal models. It uses a flexible task abstraction for computation graphs and a record-and-replay execution model for efficient data dependency tracking. Achieves up to 3.81x higher throughput and 5.79x lower tail latency.
* `training` `networking` `kernel` [NCCLbpf: Verified, Composable Policy Execution for GPU Collective Communication](http://arxiv.org/abs/2603.11438v1)
  > **TL;DR**: Addresses the safety risks of unverified NCCL plugins in distributed training. Proposes NCCLbpf, an eBPF-based extension framework enabling verifiable, composable policies. Adds only 80-130 ns overhead per decision and improves AllReduce throughput by up to 27%.
* `training` `networking` [NCCLbpf: Verified, Composable Policy Execution for GPU Collective Communication](http://arxiv.org/abs/2603.11438v1)
  > **TL;DR**: Presents NCCLbpf, a verified eBPF framework for safe and composable GPU collective communication plugins in distributed training. Provides load-time verification and hot-reloads to prevent crashes and state corruption. Adds only 80-130 ns overhead per decision and improves AllReduce throughput by up to 27%.

### 2026-03-11
* `serving` [CacheSolidarity: Preventing Prefix Caching Side Channels in Multi-tenant LLM Serving Systems](http://arxiv.org/abs/2603.10726v1)
  > **TL;DR**: Addresses timing side-channel attacks enabled by prefix caching in multi-tenant LLM serving. Proposes CacheSolidarity, which monitors cache reuse and selectively isolates prefixes only when suspicious sharing is detected. Achieves up to 70% higher cache reuse compared to user-isolation defenses.
* `edge` `multi-modal` `RL` [COHORT: Hybrid RL for Collaborative Large DNN Inference on Multi-Robot Systems Under Real-Time Constraints](http://arxiv.org/abs/2603.10436v1)
  > **TL;DR**: Presents COHORT, a framework using hybrid offline/online RL to schedule DNN module execution across robots for collaborative inference under constraints. Reduces battery consumption by 15.4% while meeting deadlines 2.55x more often.
* `serving` `kernel` `sparse` [S-HPLB: Efficient LLM Attention Serving via Sparsity-Aware Head Parallelism Load Balance](http://arxiv.org/abs/2603.10353v1)
  > **TL;DR**: Addresses performance bottleneck of attention computation in LLM serving with heterogeneous head sparsity. Proposes S-HPLB, a sparsity-aware head-parallel load balancing deployment strategy. Achieves 2.88x improvement in average attention computation latency.
* `serving` `agent` [AgentServe: Algorithm-System Co-Design for Efficient Agentic AI Serving on a Consumer-Grade GPU](http://arxiv.org/abs/2603.10342v1)
  > **TL;DR**: Proposes AgentServe, a system for efficient serving of multiple AI agents on a consumer-grade GPU. It isolates prefill from decode phases and uses dynamic budgeting with CUDA Green Context slots for resource allocation. Achieves up to 2.8x TTFT and 2.7x TPOT improvement over baselines.

### 2026-03-10
* `edge` `serving` `sparse` [Multi-DNN Inference of Sparse Models on Edge SoCs](http://arxiv.org/abs/2603.09642v1)
  > **TL;DR**: Investigates how to improve multi-DNN inference efficiency on heterogeneous edge SoCs. Proposes SparseLoom, a system using 'model stitching' to create sparse model variants by recombining subgraphs without retraining. Reduces Service Level Objective violation rates by up to 74%.
* `kernel` `inference` `offline` [Compiler-First State Space Duality and Portable $O(1)$ Autoregressive Caching for Inference](http://arxiv.org/abs/2603.09555v1)
  > **TL;DR**: Investigates how to run Mamba-2 state-space models efficiently without hardware-specific custom kernels. Proposes an XLA-based compiler approach that uses standard primitives for autoregressive inference. Achieves up to 64% bandwidth utilization on TPU v6e decode.
* `edge` `serving` `kernel` [PIM-SHERPA: Software Method for On-device LLM Inference by Resolving PIM Memory Attribute and Layout Inconsistencies](http://arxiv.org/abs/2603.09216v1)
  > **TL;DR**: Addresses memory attribute and layout inconsistencies between prefill and decode phases for LLM inference on PIM-enabled edge devices. Proposes PIM-SHERPA, a software method using DRAM double buffering and online weight rearrangement. Achieves 47.8-49.7% memory capacity savings while maintaining performance.
* `edge` `serving` `hardware` [FlexServe: A Fast and Secure LLM Serving System for Mobile Devices with Flexible Resource Isolation](http://arxiv.org/abs/2603.09046v1)
  > **TL;DR**: Investigates how to reduce security overheads for LLM inference on mobile devices. Proposes FlexServe, which uses flexible resource isolation (memory/NPU) within ARM TrustZone for efficient secure inference. Achieves a 10.05x speedup in Time to First Token versus baseline.

### 2026-03-09
* `training` `networking` [Covenant-72B: Pre-Training a 72B LLM with Trustless Peers Over-the-Internet](http://arxiv.org/abs/2603.08163v1)
  > **TL;DR**: Explores large-scale LLM pre-training with open, trustless participation over the internet. Uses the SparseLoCo optimizer to support dynamic peer joins/leaves and a blockchain protocol for coordination. Pre-trains a competitive 72B parameter model on 1.1T tokens.
* `edge` `multi-modal` `serving` [RAPID: Redundancy-Aware and Compatibility-Optimal Edge-Cloud Partitioned Inference for Diverse VLA models](http://arxiv.org/abs/2603.07949v1)
  > **TL;DR**: Addresses high inference costs for Vision-Language-Action models in embodied intelligence. Proposes RAPID, a redundancy-aware edge-cloud partitioned inference framework considering visual noise and motion continuity. Achieves up to 1.73x speedup with 5%-7% overhead.
* `serving` [SageSched: Efficient LLM Scheduling Confronting Demand Uncertainty and Hybridity](http://arxiv.org/abs/2603.07917v1)
  > **TL;DR**: Addresses LLM inference scheduling under demand uncertainty and compute-memory hybridity. Proposes SageSched, which predicts output-length distribution and models service cost to make uncertainty-aware decisions. Achieves over 28.7% efficiency improvement in testbed experiments.

### 2026-03-08
* `serving` `kernel` [ArcLight: A Lightweight LLM Inference Architecture for Many-Core CPUs](http://arxiv.org/abs/2603.07770v1)
  > **TL;DR**: Proposes ArcLight, a lightweight LLM inference architecture for many-core CPUs. It optimizes memory management and thread scheduling with fine-grained tensor parallelism to mitigate cross-NUMA access overhead. Achieves up to 46% higher throughput than mainstream frameworks.
* `MoE` `training` `kernel` [Scalable Training of Mixture-of-Experts Models with Megatron Core](http://arxiv.org/abs/2603.07685v1)
  > **TL;DR**: Addresses systems challenges in scaling MoE model training. Proposes Megatron Core with optimizations for memory (recomputation), communication (dispatchers), and computation (Grouped GEMM). Achieves 1,233 TFLOPS/GPU training DeepSeek-V3-685B on NVIDIA GB300.

### 2026-03-06
* `serving` `MoE` `offloading` [MoEless: Efficient MoE LLM Serving via Serverless Computing](http://arxiv.org/abs/2603.06350v1)
  > **TL;DR**: Investigates MoE LLM serving inefficiency due to expert load imbalance. Proposes MoEless, a serverless framework that predicts expert load and dynamically scales/places serverless functions for better GPU locality. Reduces inference latency by 43% and cost by 84% over SOTA.
* `training` `multi-modal` [Domain-Adaptive Model Merging across Disconnected Modes](http://arxiv.org/abs/2603.05957v1)
  > **TL;DR**: Addresses data-free merging of highly divergent domain-specific models. Proposes DMM, a framework that first merges similar models and then refines the result via distillation using pseudo-data synthesized from normalization statistics. Improves performance by 3-5% over baselines on multimodal benchmarks.
* `agent` `edge` `RL` [Knowledge-driven Reasoning for Mobile Agentic AI: Concepts, Approaches, and Directions](http://arxiv.org/abs/2603.05831v1)
  > **TL;DR**: Proposes a knowledge-driven reasoning framework for mobile agents under SWAP-C constraints to reduce latency and energy. It extracts reusable structures from past executions for on-device reasoning, enabling a 3B model to achieve perfect mission reliability with lower cost.
* `multi-modal` `serving` [StreamWise: Serving Multi-Modal Generation in Real-Time at Scale](http://arxiv.org/abs/2603.05800v1)
  > **TL;DR**: Presents StreamWise, a system for real-time multi-modal generation serving. It dynamically manages quality, parallelism, and scheduling across heterogeneous models/hardware under strict latency SLOs. Achieves a 10-minute podcast video generation with sub-second startup delay under $45 cost.

### 2026-03-05
* `edge` `video` `multi-modal` [Scaling Real-Time Traffic Analytics on Edge-Cloud Fabrics for City-Scale Camera Networks](http://arxiv.org/abs/2603.05217v1)
  > **TL;DR**: Investigates how to scale real-time traffic analytics across edge-cloud fabrics for city-scale camera networks. Proposes AIITS with a DNN pipeline and ST-GNN forecasting, using capacity-aware scheduling and edge accelerators. Achieves stable ingestion up to 2000 FPS on Jetson Orins for 1000+ streams.
* `serving` `RL` [PromptTuner: SLO-Aware Elastic System for LLM Prompt Tuning](http://arxiv.org/abs/2603.05087v1)
  > **TL;DR**: Addresses how to meet SLOs and reduce costs for Prompt-Tuning-as-a-Service workloads. Proposes PromptTuner, an elastic system with a Prompt Bank for faster convergence and a Workload Scheduler for dynamic resource allocation. Achieves 4.0x-7.9x lower SLO violations and 1.6x-4.5x cost reduction compared to baselines.
* `serving` [SLO-Aware Compute Resource Allocation for Prefill-Decode Disaggregated LLM Inference](http://arxiv.org/abs/2603.04716v1)
  > **TL;DR**: Proposes a method for optimal prefill-decode resource allocation in LLM inference. Combines M/M/1 queuing theory for prefill modeling with empirical benchmarking for decoding to meet SLOs. Achieves accurate prediction of optimal resource counts given throughput and request characteristics.

### 2026-03-04
* `networking` `training` [The Ghost in the Datacenter: Link Flapping, Topology Knowledge Failures, and the FITO Category Mistake](http://arxiv.org/abs/2603.03736v1)
  > **TL;DR**: Analyzes 'ghost' network failures that corrupt topology knowledge during large-scale AI training. Proposes Open Atomic Ethernet with transactionally consistent failure detection and recovery mechanisms. Addresses issues causing training interruptions, such as 419 in 54 days for LLaMA 3.
* `training` `hardware` `kernel` [HyperParallel: A Supernode-Affinity AI Framework](http://arxiv.org/abs/2603.03731v1)
  > **TL;DR**: Proposes HyperParallel, a framework exploiting supernode architectures with unified memory. Integrates hierarchical memory management (HyperOffload) and MPMD parallelism (HyperMPMD) for hardware-aware orchestration. Achieves significant improvements in training and inference efficiency.

### 2026-03-03
* `training` `networking` [SENTINEL: Stagewise Integrity Verification for Pipeline Parallel Decentralized Training](http://arxiv.org/abs/2603.03592v1)
  > **TL;DR**: Addresses security risks in pipeline-parallel decentralized LLM training across untrusted nodes. Proposes SENTINEL, a lightweight momentum-based monitoring mechanism to detect corrupted inter-stage communication without computation duplication. Successfully trains 4B-parameter LLMs across 176 workers while maintaining convergence.
* `training` `multi-tenant` [MuxTune: Efficient Multi-Task LLM Fine-Tuning in Multi-Tenant Datacenters via Spatial-Temporal Backbone Multiplexing](http://arxiv.org/abs/2603.02885v1)
  > **TL;DR**: Addresses resource inefficiency from deploying separate PEFT tasks. Proposes MuxTune, a system that multiplexes an LLM backbone spatially and temporally across tasks with hierarchical co-scheduling. Achieves up to 2.33x higher throughput compared to baselines.
* `serving` `kernel` [Accelerating OpenPangu Inference on NPU via Speculative Decoding](http://arxiv.org/abs/2603.03383v1)
  > **TL;DR**: Accelerates LLM inference on NPUs by adapting speculative decoding for OpenPangu-7B. Proposes an end-to-end optimization scheme targeting hardware-native implementation to overcome memory bottlenecks.
* `training` [Why Atomicity Matters to AI/ML Infrastructure: Snapshots, Firmware Updates, and the Cost of the Forward-In-Time-Only Category Mistake](http://arxiv.org/abs/2603.02603v1)
  > **TL;DR**: Examines the flawed assumption of atomic checkpoints in large-scale AI training systems. Proves atomic snapshots are unattainable under asynchronous failures and models checkpoint inconsistency on an epoch lattice. Shows probability of atomicity decays exponentially with persistence domains.
* `serving` `kernel` [GPUTOK: GPU Accelerated Byte Level BPE Tokenization](http://arxiv.org/abs/2603.02597v1)
  > **TL;DR**: Addresses CPU-bound BPE tokenization becoming a bottleneck in LLM inference pipelines. Proposes GPUTOK, a GPU-accelerated tokenizer using optimized CUDA kernels with cuCollections and CUB reductions. Achieves up to 7.6x speedup over CPU tokenizers for long sequences.

### 2026-03-02
* `training` `kernel` `networking` [CUCo: An Agentic Framework for Compute and Communication Co-design](http://arxiv.org/abs/2603.02376v1)
  > **TL;DR**: Investigates how to automate co-designed compute/communication CUDA kernels for LLM training/inference. Proposes CUCo, an agent-driven workflow for generating kernels that jointly orchestrate compute and communication. Achieves up to 1.57x lower end-to-end latency.
* `multi-modal` `kernel` `storage` [Trident: Adaptive Scheduling for Heterogeneous Multimodal Data Pipelines](http://arxiv.org/abs/2603.02075v1)
  > **TL;DR**: Addresses inefficiency in multimodal data pipelines due to non-stationary workloads. Proposes Trident, a scheduler with layered throughput estimation, OOM-safe configuration search, and MILP-based operator placement. Achieves up to 2.01x higher throughput over static baselines.
* `serving` [Beyond Microservices: Testing Web-Scale RCA Methods on GPU-Driven LLM Workloads](http://arxiv.org/abs/2603.02057v1)
  > **TL;DR**: Evaluates root cause analysis methods for LLM inference serving deployments under failure injections. Compares 24 metric, trace, and multi-source approaches on a best-practice deployment benchmark. Finds multi-source methods achieve highest accuracy while trace-based methods largely fail.
* `agentic` `RAG` `edge` [HeRo: Adaptive Orchestration of Agentic RAG on Heterogeneous Mobile SoC](http://arxiv.org/abs/2603.01661v1)
  > **TL;DR**: Addresses high latency of multi-stage agentic RAG on resource-constrained mobile SoCs. Designs HeRo, a scheduler using performance models for shape-aware partitioning, criticality-based mapping, and bandwidth control. Achieves up to 10.94x lower end-to-end latency versus baseline strategies.
* `serving` `quantization` [Quasar: Quantized Self-Speculative Acceleration for Rapid Inference via Memory-Efficient Verification](http://arxiv.org/abs/2603.01399v1)
  > **TL;DR**: Addresses the memory bottleneck in speculative decoding verification. Proposes Quasar, a training-free framework that uses low-bit quantization for the verification forward pass to reduce memory bandwidth. Achieves a 1.28x end-to-end throughput improvement.

### 2026-03-01
* `MoE` `serving` `offloading` [TriMoE: Augmenting GPU with AMX-Enabled CPU and DIMM-NDP for High-Throughput MoE Inference via Offloading](http://arxiv.org/abs/2603.01058v1)
  > **TL;DR**: Proposes TriMoE, a heterogeneous GPU-CPU-NDP architecture for efficient MoE inference by optimally offloading experts based on their compute/memory characteristics. Uses bottleneck-aware scheduling and dynamic rebalancing. Achieves up to 2.83x speedup over state-of-the-art solutions.

### 2026-02-27
* `serving` `training` `quantization` [Data Driven Optimization of GPU efficiency for Distributed LLM Adapter Serving](http://arxiv.org/abs/2602.24044v1)
  > **TL;DR**: Optimizes GPU efficiency for distributed LLM adapter serving by maximizing throughput. Proposes a data-driven pipeline with a Digital Twin and ML model for performance prediction, and a greedy placement algorithm. Reduces the number of required GPUs by up to 40% for target workloads.

### 2026-02-26
* `serving` `hardware` `offloading` [LLMServingSim 2.0: A Unified Simulator for Heterogeneous and Disaggregated LLM Serving Infrastructure](http://arxiv.org/abs/2602.23036v1)
  > **TL;DR**: Designs a unified simulator, LLMServingSim 2.0, for analyzing runtime interactions in heterogeneous and disaggregated LLM serving infrastructures. Embeds serving decisions and hardware behavior into a single runtime loop for co-design evaluation. Achieves an average modeling error of 0.97% against real deployments.
* `serving` `edge` `offloading` [Accelerating Local LLMs on Resource-Constrained Edge Devices via Distributed Prompt Caching](http://arxiv.org/abs/2602.22812v1)
  > **TL;DR**: Proposes distributed prompt caching to accelerate local LLM inference on edge devices by cooperatively sharing intermediate states. Uses Bloom-filter-based catalogs to suppress communication overhead for partial prompt matching. Reduces TTFT by 93.12% and TTLT by 50.07% on Raspberry Pi.
* `training` `networking` [Distributed LLM Pretraining During Renewable Curtailment Windows: A Feasibility Study](http://arxiv.org/abs/2602.22760v1)
  > **TL;DR**: Studies the feasibility of distributed LLM pretraining during renewable energy curtailment windows to reduce emissions. Designs a system that elastically switches between local training and federated synchronization across geo-distributed clusters. Preliminary training reduces operational emissions to 5-12% of single-site baselines.
* `training` `networking` [Dynamic Hierarchical Birkhoff-von Neumann Decomposition for All-to-All GPU Communication](http://arxiv.org/abs/2602.22756v1)
  > **TL;DR**: Addresses the bottleneck of all-to-all GPU communication in training clusters. Proposes a dynamic hierarchical Birkhoff-von Neumann decomposition for two-tier GPU fabrics to mitigate traffic skew. Simulations show substantial reductions in mean frame length under hotspot traffic.
* `RL` `training` [RLHFless: Serverless Computing for Efficient RLHF](http://arxiv.org/abs/2602.22718v1)
  > **TL;DR**: Solves inefficiency from dynamic resource demands and idle time in synchronous RLHF training. Designs RLHFless, a serverless framework with prefix caching, cost-aware actor scaling, and optimized workload assignment. Achieves up to 1.35x speedup and 44.8% cost reduction.
* `serving` `networking` [FLYING SERVING: On-the-Fly Parallelism Switching for Large Language Model Serving](http://arxiv.org/abs/2602.22593v1)
  > **TL;DR**: Presents Flying Serving, a system enabling online switching between data and tensor parallelism for LLM inference. It introduces a zero-copy model weights manager, KV cache adaptor, and deadlock-free scheduler for seamless transitions. Achieves up to 4.79x performance improvement under high load.

### 2026-02-25
* `kernel` `hardware` [A task-based data-flow methodology for programming heterogeneous systems with multiple accelerator APIs](http://arxiv.org/abs/2602.21897v1)
  > **TL;DR**: Proposes a task-based data-flow methodology for programming heterogeneous systems with multiple accelerator APIs. Introduces Task-Aware APIs and unifies thread management with nOS-V to transparently integrate kernels from CUDA, SYCL, etc. Achieves efficient execution without oversubscription on multi-accelerator nodes.
* `training` `multi-modal` [DHP: Efficient Scaling of MLLM Training with Dynamic Hybrid Parallelism](http://arxiv.org/abs/2602.21788v1)
  > **TL;DR**: Addresses load imbalance in MLLM training on heterogeneous data caused by static parallelism. Proposes Dynamic Hybrid Parallelism (DHP), which adaptively reconfigures communication groups per batch with a polynomial-time algorithm. Achieves up to 1.36× training throughput speedup over Megatron-LM/DeepSpeed.
* `serving` `MoE` `kernel` [Multi-Layer Scheduling for MoE-Based LLM Reasoning](http://arxiv.org/abs/2602.21626v1)
  > **TL;DR**: Proposes a multi-layer scheduler for MoE LLM serving targeting request, engine, and expert levels to improve resource utilization and routing efficiency. Designs load-aware dispatching and expert placement strategies. Achieves up to 17.8% and 13.3% reductions in TTFT and TPOT latency vs. vLLM.
* `serving` `storage` `agent` [DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference](http://arxiv.org/abs/2602.21548v1)
  > **TL;DR**: Addresses the KV-Cache storage I/O bottleneck in multi-turn agentic LLM inference disaggregated architectures. Introduces DualPath, a dual-path KV-Cache loading system using RDMA transfer from storage-to-decode engines. Improves online serving throughput by an average of 1.96x without SLO violations.

### 2026-02-24
* `training` `networking` [Lagom: Unleashing the Power of Communication and Computation Overlapping for Distributed LLM Training](http://arxiv.org/abs/2602.20656v1)
  > **TL;DR**: How to optimize communication-computation overlap when computation becomes the bottleneck in distributed LLM training? Lagom co-tunes communication parameters using a unified cost model and priority-based search, reducing optimization complexity from exponential to linear. Achieves up to 1.33x speedup over NCCL.

### 2026-02-21
* `serving` `offloading` [WANSpec: Leveraging Global Compute Capacity for LLM Inference](http://arxiv.org/abs/2602.18931v1)
  > **TL;DR**: Addresses unbalanced LLM inference load across global data centers. Proposes WANSpec, a system that offloads draft model execution for speculative decoding to under-utilized sites via wide-area networks. Reduces draft model forward passes in high-demand data centers by over 50% without increasing latency.
* `serving` `agentic` [BiScale: Energy-Efficient Disaggregated LLM Serving via Phase-Aware Placement and DVFS](http://arxiv.org/abs/2602.18755v1)
  > **TL;DR**: Investigates energy-efficient LLM serving under strict SLOs. Proposes BiScale, a two-tier framework that jointly optimizes placement and DVFS using predictive models and stage-specific control. Reduces energy by up to 39% (prefill) and 48% (decode) compared to DistServe.

### 2026-02-20
* `training` `networking` [Joint Training on AMD and NVIDIA GPUs](http://arxiv.org/abs/2602.18007v1)
  > **TL;DR**: Addresses the problem of training LLMs efficiently on heterogeneous AMD-NVIDIA GPU clusters. Proposes a Device-Direct Communication approach using a CPU-offloading P2P mechanism for direct cross-vendor GPU transfers. Achieves up to 98% of the throughput of a homogeneous NVIDIA system.
* `RL` `serving` [TempoNet: Slack-Quantized Transformer-Guided Reinforcement Scheduler for Adaptive Deadline-Centric Real-Time Dispatchs](http://arxiv.org/abs/2602.18109v1)
  > **TL;DR**: Proposes TempoNet, a reinforcement learning scheduler using a Transformer for real-time task dispatch with deadline constraints. Key design includes slack quantization and sparse attention for efficient global reasoning. Outperforms baselines in deadline fulfillment on industrial traces.

### 2026-02-19
* `training` `networking` [Trivance: Latency-Optimal AllReduce by Shortcutting Multiport Networks](http://arxiv.org/abs/2602.17254v1)
  > **TL;DR**: Presents Trivance, a latency-optimal AllReduce algorithm that completes in log3(n) steps while reducing congestion by exploiting bidirectional ring ports. It improves performance by 5-30% for message sizes up to 128MiB compared to state-of-the-art approaches.

### 2026-02-18
* `serving` `kernel` [FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking in LLM Serving](http://arxiv.org/abs/2602.16603v1)
  > **TL;DR**: Addresses head-of-line blocking in LLM serving prefills. Proposes FlowPrefill, which decouples preemption granularity from scheduling via operator-level preemption and event-driven scheduling. Improves maximum goodput by up to 5.6x while meeting SLOs.
* `serving` `edge` [LLM-Driven Intent-Based Privacy-Aware Orchestration Across the Cloud-Edge Continuum](http://arxiv.org/abs/2602.16100v1)
  > **TL;DR**: Addresses dynamic LLM serving adaptation in heterogeneous cloud-edge environments. Proposes an online pipeline reconfiguration method enabling deployment adjustments with minimal downtime. Achieves <50 ms service downtime and <10% overhead on TTFT/TPOT.

### 2026-02-17
* `edge` `kernel` `offloading` [FlashMem: Supporting Modern DNN Workloads on Mobile with GPU Memory Hierarchy Optimizations](http://arxiv.org/abs/2602.15379v1)
  > **TL;DR**: Proposes FlashMem, a memory streaming framework for mobile GPUs that minimizes memory use during DNN inference by statically scheduling and dynamically streaming weights via 2.5D texture memory. Achieves up to 8.4x memory reduction and 75x speedup.

### 2026-02-16
* `agent` `serving` [Atomix: Timely, Transactional Tool Use for Reliable Agentic Workflows](http://arxiv.org/abs/2602.14849v1)
  > **TL;DR**: Addresses how to provide transactional semantics for LLM agent tool calls to prevent side effects from failed or speculative branches. Proposes Atomix, a runtime that uses epochs and progress predicates to gate commits and provide compensation. Achieves improved task success and isolation under fault injection.
* `serving` `networking` [Efficient Multi-round LLM Inference over Disaggregated Serving](http://arxiv.org/abs/2602.14516v1)
  > **TL;DR**: Addresses inefficiency in serving multi-round LLM workflows within disaggregated prefill-decode systems. Proposes AMPD, a framework that adaptively schedules incremental prefill workloads across resources using a custom planning algorithm. Achieves substantially higher SLO attainment compared to baselines.

### 2026-02-15
* `multi-modal` `edge` `training` [ML-ECS: A Collaborative Multimodal Learning Framework for Edge-Cloud Synergies](http://arxiv.org/abs/2602.14107v1)
  > **TL;DR**: Investigates collaborative multimodal training for edge-cloud systems challenged by modality/model heterogeneity. Proposes ML-ECS, a framework with cross-modal alignment, adaptive tuning, and robust aggregation. Achieves communication efficiency with only 0.65% of total parameter volume transmitted.

### 2026-02-14
* `training` [TEG: Exascale Cluster Governance via Non-Equilibrium Thermodynamics and Langevin Dynamics](http://arxiv.org/abs/2602.13789v1)
  > **TL;DR**: Proposes TEG, a decentralized cluster governance system modeling resource contention via thermodynamics and Langevin dynamics. Replaces global schedulers with Brownian agents on a potential field to avoid O(N) scaling. Achieves O(1) decision complexity for exascale AI workloads.
* `agent` `serving` [ThunderAgent: A Simple, Fast and Program-Aware Agentic Inference System](http://arxiv.org/abs/2602.13692v1)
  > **TL;DR**: Proposes ThunderAgent, a program-aware system for scheduling multi-turn agentic workflows end-to-end. Introduces LLM Programs abstraction and a unified scheduler for KV cache management and asynchronous tool preparation. Achieves 1.5-3.6x throughput improvement over state-of-the-art systems.

### 2026-02-13
* `training` `RL` [Preventing Rank Collapse in Federated Low-Rank Adaptation with Client Heterogeneity](http://arxiv.org/abs/2602.13486v1)
  > **TL;DR**: Addresses performance degradation (rank collapse) in heterogeneous federated LoRA fine-tuning. Proposes raFLoRA, a method that partitions and aggregates client updates by rank, weighted by their contributions. Improves average accuracy by up to 12% versus standard FedLoRA baselines.

### 2026-02-12
* `serving` `offloading` `kernel` [PrefillShare: A Shared Prefill Module for KV Reuse in Multi-LLM Disaggregated Serving](http://arxiv.org/abs/2602.12029v1)
  > **TL;DR**: Addresses redundancy in KV cache computation for multi-LLM agent workloads sharing prompt prefixes. Proposes PrefillShare, a method that factorizes and freezes a shared prefill module, amortizing its cost across models. Achieves 4.5x lower p95 latency.
* `serving` `networking` `offloading` [GORGO: Maximizing KV-Cache Reuse While Minimizing Network Latency in Cross-Region LLM Load Balancing](http://arxiv.org/abs/2602.11688v1)
  > **TL;DR**: Addresses how to minimize Time-to-First-Token in cross-region LLM serving by balancing KV-cache reuse and network latency. Proposes GORGO, a centralized routing policy that optimizes total serving cost. Achieves 2.5x faster median TTFT.
* `training` `MoE` [LAER-MoE: Load-Adaptive Expert Re-layout for Efficient Mixture-of-Experts Training](http://arxiv.org/abs/2602.11686v1)
  > **TL;DR**: Proposes LAER-MoE, a training framework using Fully Sharded Expert Parallel (FSEP) to dynamically re-layout experts for load balancing in MoE models. Achieves up to 1.69x acceleration compared to state-of-the-art systems.
* `serving` `offloading` `kernel` [PAM: Processing Across Memory Hierarchy for Efficient KV-centric LLM Serving System](http://arxiv.org/abs/2602.11521v1)
  > **TL;DR**: Addresses KV cache memory bottlenecks in LLM serving. Designs PAM, a hierarchical PIM-based system distributing KV tokens and using a novel attention algorithm for parallel computation across memory devices. Achieves higher serving efficiency by balancing bandwidth and capacity demands.
* `RL` `networking` `training` [RL over Commodity Networks: Overcoming the Bandwidth Barrier with Lossless Sparse Deltas](http://arxiv.org/abs/2602.11456v1)
  > **TL;DR**: Addresses the bandwidth barrier for RL post-training of LLMs over commodity networks. Designs SparrowRL, a system exploiting sparse parameter updates with lossless delta compression and pipelined transmission. Reduces transfer payload by 79x and improves throughput by 2.4-9.5x compared to full-weight broadcasts.

### 2026-02-11
* `RL` `kernel` `agent` [Fine-Tuning GPT-5 for GPU Kernel Generation](http://arxiv.org/abs/2602.11000v1)
  > **TL;DR**: Presents a reinforcement learning framework (Makora) for fine-tuning frontier LLMs to generate optimized GPU kernels (e.g., Triton). The fine-tuned GPT-5 model achieves a 33.3 percentage point increase in single-attempt kernel correctness (43.7% to 77.0%) and a 2.12x geometric mean speedup.
* `serving` `quantization` [BOute: Cost-Efficient LLM Serving with Heterogeneous LLMs and GPUs via Multi-Objective Bayesian Optimization](http://arxiv.org/abs/2602.10729v1)
  > **TL;DR**: Presents BOute, a scheduling system co-optimizing query routing and model deployment across heterogeneous models/GPUs using multi-objective Bayesian optimization. Maximizes cost-efficiency while guaranteeing response quality, reducing serving costs by 15%-61% (38% avg) while maintaining performance targets.
* `agent` `RL` [Authenticated Workflows: A Systems Approach to Protecting Agentic AI](http://arxiv.org/abs/2602.10465v1)
  > **TL;DR**: Proposes authenticated workflows and MAPL policy language for deterministic security in agentic AI systems. Combines cryptographic proofs and runtime policy enforcement at prompt, tool, data, and context boundaries. Achieves 100% recall with zero false positives across 174 test cases.

### 2026-02-10
* `serving` `offloading` `kernel` [Efficient Remote Prefix Fetching with GPU-native Media ASICs](http://arxiv.org/abs/2602.09725v1)
  > **TL;DR**: Addresses the performance degradation of remote KV cache reuse in bandwidth-limited networks. Proposes KVFetcher, a system using GPU-native video codecs for compressed KV cache transmission and a pipelined fetcher. Reduces time-to-first-token (TTFT) by up to 3.51x while maintaining lossless accuracy.
* `MoE` `training` [Revealing the Challenges of Attention-FFN Disaggregation for Modern MoE Models and Hardware Systems](http://arxiv.org/abs/2602.09721v1)
  > **TL;DR**: Systematically analyzes the performance boundaries of Attention-FFN Disaggregation (AFD) for MoE models versus Expert Parallelism (EP). Extends the roofline model to the communication level, revealing AFD's 'dead zone' where FFN scaling is bandwidth-capped. Shows AFD underperforms EP on standard clusters but becomes promising with high-bandwidth Superpod-class hardware.
* `serving` `quantization` `kernel` [LLM-CoOpt: A Co-Design and Optimization Framework for Efficient LLM Inference on Heterogeneous Platforms](http://arxiv.org/abs/2602.09323v1)
  > **TL;DR**: Proposes LLM-CoOpt, an algorithm-hardware co-design framework for efficient LLM inference. It integrates KV cache optimization with FP8 quantization, grouped-query attention, and paged attention. Achieves up to 13.43% higher throughput and 16.79% lower latency on LLaMA-13B.
* `agentic` `kernel` [AgentCgroup: Understanding and Controlling OS Resources of AI Agents](http://arxiv.org/abs/2602.09345v1)
  > **TL;DR**: Addresses unpredictable OS resource demands in AI agents executing tools. Designs AgentCgroup, an eBPF-based kernel controller with hierarchical cgroups and adaptive policies for fine-grained tool-call resource management. Preliminary results show improved multi-tenant isolation.

### 2026-02-09
* `training` `serving` [Distributed Hybrid Parallelism for Large Language Models: Comparative Study and System Design Guide](http://arxiv.org/abs/2602.09109v1)
  > **TL;DR**: Examines how to design optimal distributed computing systems for LLM training and inference. Analyzes hybrid parallelization strategies, communication-computation overlap, and automated strategy search using cost models. Provides case studies to guide efficient parallelism selection and system design.
* `training` `networking` `quantization` [DynamiQ: Accelerating Gradient Synchronization using Compressed Multi-hop All-reduce](http://arxiv.org/abs/2602.08923v1)
  > **TL;DR**: Presents DynamiQ, a quantization framework for accelerating gradient synchronization in multi-hop all-reduce. Co-designs techniques for partial sums with a fused kernel for fast aggregation. Achieves up to 34.2% faster training over SOTA methods while maintaining 99.9% baseline accuracy.
* `serving` `offline` [PARD: Enhancing Goodput for Inference Pipeline via Proactive Request Dropping](http://arxiv.org/abs/2602.08747v1)
  > **TL;DR**: Proposes proactive request dropping to improve goodput in DNN inference pipelines. Designs PARD, which uses runtime pipeline information for timely dropping and an adaptive priority mechanism to select requests. Achieves 16%-176% higher goodput versus state-of-the-art systems.
* `training` [Modalities, a PyTorch-native Framework For Large-scale LLM Training and Research](http://arxiv.org/abs/2602.08387v1)
  > **TL;DR**: Presents Modalities, a PyTorch-native framework for efficient and reproducible large-scale LLM training and research. It integrates SOTA parallelization for efficient pretraining and uses modular, declarative configuration for systematic ablation studies at billion-parameter scale.
* `agent` [Fork, Explore, Commit: OS Primitives for Agentic Exploration](http://arxiv.org/abs/2602.08199v1)
  > **TL;DR**: Proposes OS primitives to support agentic exploration, where AI agents try multiple solution paths in parallel. Introduces branch contexts, providing isolated copy-on-write workspaces and processes for atomic commit/rollback. BranchFS shows sub-350 μs branch creation time, independent of base filesystem size.
* `serving` `hardware` [Equilibria: Fair Multi-Tenant CXL Memory Tiering At Scale](http://arxiv.org/abs/2602.08800v1)
  > **TL;DR**: Presents Equilibria, an OS framework for fair multi-tenant memory tiering with CXL. It provides per-container controls to enforce fairness policies and suppress thrashing. Improves performance by up to 52% for production workloads over the Linux TPP solution.

### 2026-02-08
* `edge` `offloading` [Accuracy-Delay Trade-Off in LLM Offloading via Token-Level Uncertainty](http://arxiv.org/abs/2602.07958v1)
  > **TL;DR**: Proposes an uncertainty-aware framework for LLM inference offloading in mobile edge computing. It dynamically decides to process tokens locally or on an edge server using a greedy algorithm based on token-level uncertainty. Achieves up to 30% lower latency than baselines while maintaining accuracy.

### 2026-02-07
* `serving` `kernel` `networking` [Parallel Track Transformers: Enabling Fast GPU Inference with Reduced Synchronization](http://arxiv.org/abs/2602.07306v1)
  > **TL;DR**: Addresses the communication bottleneck in multi-GPU LLM inference from tensor parallelism. Proposes the Parallel Track Transformer, a novel architecture that restructures computation to minimize inter-GPU synchronization. Achieves up to a 16x reduction in sync operations and 31.90% increased throughput.

### 2026-02-06
* `serving` `RL` `offloading` [Reinforcement Learning-Based Dynamic Management of Structured Parallel Farm Skeletons on Serverless Platforms](http://arxiv.org/abs/2602.06555v1)
  > **TL;DR**: Presents an RL-based autoscaling framework for serverless 'Farm' pattern processing. It uses Gymnasium monitoring to control worker pool parallelism based on QoS metrics. Achieves improved QoS and stable scaling compared to reactive baselines.
* `serving` `offloading` [DualMap: Enabling Both Cache Affinity and Load Balancing for Distributed LLM Serving](http://arxiv.org/abs/2602.06502v1)
  > **TL;DR**: Addresses the conflict between cache-affinity scheduling and load balancing in distributed LLM serving. Proposes DualMap, a dual-mapping scheduler with candidate selection and hotspot mitigation. Improves effective request capacity by up to 2.25x under TTFT SLO constraints.
* `training` `storage` `offloading` [FCDP: Fully Cached Data Parallel for Communication-Avoiding Large-Scale Training](http://arxiv.org/abs/2602.06499v1)
  > **TL;DR**: Proposes FCDP, a training system that caches forward-pass parameters in host memory to avoid redundant inter-node communication during backward pass. On bandwidth-limited clusters, it reduces inter-node all-gather by 50% and achieves up to 100x higher throughput than ZeRO-3.

### 2026-02-05
* `training` `sparse` [TimelyFreeze: Adaptive Parameter Freezing Mechanism for Pipeline Parallelism](http://arxiv.org/abs/2602.05754v1)
  > **TL;DR**: Mitigates pipeline bubble overhead in model training by adaptively skipping backward computation. Proposes TimelyFreeze, which models the pipeline as a DAG and uses linear programming to find optimal parameter freeze ratios. Achieves up to 40% higher throughput on LLaMA-8B with comparable accuracy.

### 2026-02-04
* `training` `offloading` [Horizon-LM: A RAM-Centric Architecture for LLM Training](http://arxiv.org/abs/2602.04816v2)
  > **TL;DR**: Presents Horizon-LM, a CPU-master/GPU-worker system that treats host RAM as the primary parameter store to decouple model scale from GPU memory. It eliminates persistent GPU state and uses explicit recomputation. Achieves 12.2x higher throughput vs. DeepSpeed ZeRO-3 on a single A100.
* `training` `offloading` [Horizon-LM: A RAM-Centric Architecture for LLM Training](http://arxiv.org/abs/2602.04816v2)
  > **TL;DR**: Proposes Horizon-LM, a CPU-master, GPU-worker training system that treats host RAM as the primary parameter store to decouple model scale from GPU count. Achieves 12.2x higher training throughput than DeepSpeed ZeRO-3 on a single A100 machine.

### 2026-02-03
* `serving` `MoE` `offloading` [DALI: A Workload-Aware Offloading Framework for Efficient MoE Inference on Local PCs](http://arxiv.org/abs/2602.03495v1)
  > **TL;DR**: Addresses inefficiencies in offloading MoE LLMs to local PCs due to dynamic expert workloads. Proposes DALI, a framework with dynamic CPU/GPU assignment, residual-based prefetching, and workload-aware caching. Achieves significant speedups in prefill and decoding phases over SOTA offloading frameworks.
* `serving` [Large-Scale LLM Inference with Heterogeneous Workloads: Prefill-Decode Contention and Asymptotically Optimal Control](http://arxiv.org/abs/2602.02987v1)
  > **TL;DR**: Addresses the challenge of GPU resource contention between prefill and decode phases when serving heterogeneous LLM workloads. Proposes an asymptotically optimal stochastic control framework for admission and routing across large clusters. Reduces average job completion time by up to 1.5× compared to standard scheduling heuristics.

### 2026-02-02
* `serving` `multi-modal` [vLLM-Omni: Fully Disaggregated Serving for Any-to-Any Multimodal Models](http://arxiv.org/abs/2602.02204v1)
  > **TL;DR**: Addresses inefficient serving pipelines for any-to-any multimodal models containing interconnected components. Proposes vLLM-Omni, a disaggregated system using a stage-graph abstraction and independent engines for LLMs/diffusion models. Achieves up to 91.4% reduction in job completion time.
* `RL` `serving` `networking` [ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning](http://arxiv.org/abs/2602.02192v2)
  > **TL;DR**: Presents ECHO-2, a distributed RL framework for LLM post-training that overlaps policy dissemination with rollout generation. Uses peer-assisted pipelined broadcast to mitigate wide-area bottlenecks. Under realistic bandwidth, achieves comparable reward with significantly improved cost efficiency vs. baselines.
* `edge` `hardware` `networking` [TriCloudEdge: A multi-layer Cloud Continuum](http://arxiv.org/abs/2602.02121v1)
  > **TL;DR**: Proposes TriCloudEdge, a scalable three-tier cloud continuum integrating far-edge, edge, and cloud tiers to distribute computational load and address latency. Evaluates protocols like Zenoh versus WebSocket/MQTT/HTTP for data transfer efficiency and resource utilization across tiers.

### 2026-02-01
* `training` [BOA Constrictor: Squeezing Performance out of GPUs in the Cloud via Budget-Optimal Allocation](http://arxiv.org/abs/2602.01404v1)
  > **TL;DR**: Develops BOA Constrictor, a budget-optimal scheduler for ML training jobs in the cloud that minimizes average job completion time under a fixed budget constraint by allocating GPUs efficiently. Reduces average JCT by up to 2x compared to heuristic schedulers.

### 2026-01-30
* `serving` `offline` [SQUAD: Scalable Quorum Adaptive Decisions via ensemble of early exit neural networks](http://arxiv.org/abs/2601.22711v1)
  > **TL;DR**: Proposes SQUAD, a distributed inference scheme combining early-exit networks with ensemble learning. Uses a quorum-based stopping criterion and QUEST architecture search for hierarchical diversity. Reduces inference latency by up to 70.6% compared to static ensembles while maintaining accuracy.
* `agent` `serving` `offloading` [CONCUR: High-Throughput Agentic Batch Inference of LLM via Congestion-Based Concurrency Control](http://arxiv.org/abs/2601.22705v1)
  > **TL;DR**: Addresses throughput degradation in agentic LLM batch inference caused by KV cache thrashing. Proposes CONCUR, a congestion-control-inspired admission controller regulating agent concurrency based on runtime cache pressure. Achieves up to 4.09x higher throughput on Qwen3-32B.
* `training` `networking` [HetCCL: Accelerating LLM Training with Heterogeneous GPUs](http://arxiv.org/abs/2601.22585v1)
  > **TL;DR**: Proposes HetCCL, a collective communication library for LLM training on clusters with mixed NVIDIA/AMD GPUs. It unifies vendor backends with RDMA-based communication and requires no driver changes. Matches homogeneous performance while enabling efficient scaling in heterogeneous setups.
* `training` `networking` [AsyncMesh: Fully Asynchronous Optimization for Data and Pipeline Parallelism](http://arxiv.org/abs/2601.22442v1)
  > **TL;DR**: Investigates how to reduce communication bottlenecks in distributed LLM training. Proposes AsyncMesh, combining asynchronous pipeline and data parallelism with look-ahead weights and sparse averaging. Reduces communication overhead while matching synchronous baseline performance on models up to 1B parameters.
* `serving` `networking` [Towards Resiliency in Large Language Model Serving with KevlarFlow](http://arxiv.org/abs/2601.22438v1)
  > **TL;DR**: Addresses fragility of LLM serving during hardware faults. Presents KevlarFlow, using decoupled initialization, traffic rerouting, and KV cache replication for fast recovery. Reduces mean-time-to-recovery by 20x and p99 TTFT by 574.6x compared to state-of-the-art.

### 2026-01-29
* `serving` [EWSJF: An Adaptive Scheduler with Hybrid Partitioning for Mixed-Workload LLM Inference](http://arxiv.org/abs/2601.21758v1)
  > **TL;DR**: Proposes EWSJF, an adaptive request-level scheduler for mixed LLM workloads. It learns workload structure online via unsupervised partitioning and density-weighted scoring. Achieves over 30% higher throughput and up to 4x lower Time-To-First-Token for short requests versus FCFS.
* `serving` `agent` `offloading` [ScaleSim: Serving Large-Scale Multi-Agent Simulation with Invocation Distance-Based Memory Management](http://arxiv.org/abs/2601.21473v1)
  > **TL;DR**: Addresses GPU memory exhaustion in large-scale LLM-based multi-agent simulations. Proposes ScaleSim, a serving system that uses invocation distance estimation for proactive prefetching and priority-based eviction of agent states. Achieves up to 1.74x speedup over SGLang.
* `MoE` `edge` `serving` [ZipMoE: Efficient On-Device MoE Serving via Lossless Compression and Cache-Affinity Scheduling](http://arxiv.org/abs/2601.21198v1)
  > **TL;DR**: Investigates how to deploy Mixture-of-Experts models efficiently on edge devices. Proposes ZipMoE, a system combining lossless model compression with a cache-aware scheduling co-design to shift inference from I/O-bound to compute-centric. Achieves up to 72.77% latency reduction.

### 2026-01-28
* `serving` `hardware` `diffusion` [Beyond GEMM-Centric NPUs: Enabling Efficient Diffusion LLM Sampling](http://arxiv.org/abs/2601.20706v1)
  > **TL;DR**: Addresses the inefficiency of NPUs for sampling in diffusion LLMs. Proposes NPU optimizations with non-GEMM vector primitives, in-place memory reuse, and a decoupled memory hierarchy. Achieves a 2.53x speedup over an NVIDIA RTX A6000 GPU.
* `serving` `networking` `video` [OnePiece: A Large-Scale Distributed Inference System with RDMA for Complex AI-Generated Content (AIGC) Workflows](http://arxiv.org/abs/2601.20655v1)
  > **TL;DR**: Addresses high latency and low throughput in multi-stage AIGC inference workflows. Proposes OnePiece, a distributed system with RDMA-based communication and a double-ring buffer for deadlock-free data transfer. Achieves a 16x reduction in GPU resource consumption for image-to-video generation.
* `training` `kernel` [AutoOverlap: Enabling Fine-Grained Overlap of Computation and Communication with Chunk-Based Scheduling](http://arxiv.org/abs/2601.20595v1)
  > **TL;DR**: Addresses communication bottlenecks in distributed GPU training by enabling fine-grained overlap within a single kernel. Proposes AutoOverlap, a source-to-source Triton compiler that schedules computation aligned with communication chunks. Achieves average end-to-end speedup of 1.3x.
* `serving` `kernel` [Rethinking Thread Scheduling under Oversubscription: A User-Space Framework for Coordinating Multi-runtime and Multi-process Workloads](http://arxiv.org/abs/2601.20435v1)
  > **TL;DR**: Addresses performance degradation from OS scheduler interference in oversubscribed, multi-runtime AI/HPC workloads. Proposes USF, a user-space cooperative scheduler that switches threads only upon blocking. Achieves up to 2.4x speedup in multi-process PyTorch inference scenarios.
* `serving` `quantization` [Meeting SLOs, Slashing Hours: Automated Enterprise LLM Optimization with OptiKIT](http://arxiv.org/abs/2601.20408v1)
  > **TL;DR**: Addresses the challenge of automated model optimization for enterprise LLM deployment. Presents OptiKIT, a framework automating compression and tuning workflows with dynamic resource allocation. Achieves more than 2x GPU throughput improvement in production.
* `serving` `offloading` [SuperInfer: SLO-Aware Rotary Scheduling and Memory Management for LLM Inference on Superchips](http://arxiv.org/abs/2601.20309v1)
  > **TL;DR**: Proposes SuperInfer, an LLM inference system for superchips that addresses KV cache-induced blocking. Introduces RotaSched, an SLO-aware rotary scheduler, and DuplexKV for full-duplex transfer over NVLink-C2C. Improves TTFT SLO attainment by up to 74.7% compared to state-of-the-art systems.
* `diffusion` `serving` [StreamFusion: Scalable Sequence Parallelism for Distributed Inference of Diffusion Transformers on GPUs](http://arxiv.org/abs/2601.20273v1)
  > **TL;DR**: Presents StreamFusion, a system optimizing distributed inference for Diffusion Transformers via topology-aware sequence parallelism and overlapping communication with computation. Improves throughput by 1.35x on average versus state-of-the-art methods.
* `serving` `kernel` [Rethinking Thread Scheduling under Oversubscription: A User-Space Framework for Coordinating Multi-runtime and Multi-process Workloads](http://arxiv.org/abs/2601.20435v1)
  > **TL;DR**: Addresses performance degradation from OS thread scheduling interference during oversubscription. Proposes USF, a user-space cooperative scheduler built into GNU C library, that switches threads only upon blocking. Achieves up to 2.4x speedup for multi-process PyTorch inference workloads.

### 2026-01-27
* `edge` `serving` `networking` [Modular Foundation Model Inference at the Edge: Network-Aware Microservice Optimization](http://arxiv.org/abs/2601.19563v1)
  > **TL;DR**: Investigates how to deploy foundation model inference reliably at the edge under resource constraints. Proposes a two-tier microservice framework with static core service placement and dynamic light service orchestration. Achieves over 84% average on-time task completion under scaling system loads.
* `networking` `training` `hardware` [NET4EXA: Pioneering the Future of Interconnects for Supercomputing and AI](http://arxiv.org/abs/2601.19413v1)
  > **TL;DR**: Proposes NET4EXA, a next-generation high-performance interconnect (BXIv3) for large-scale AI and HPC systems. Uses a hybrid design combining commercial switches with custom FPGA-based NICs. Aims to meet the demanding networking requirements for training large models like LLMs.
* `training` `RL` [Revisiting Parameter Server in LLM Post-Training](http://arxiv.org/abs/2601.19362v1)
  > **TL;DR**: Proposes On-Demand Communication (ODC), adapting parameter servers into FSDP training with point-to-point communication to handle workload imbalance in LLM post-training. Reduces synchronization barriers and improves load balancing. Achieves up to 36% throughput speedup over FSDP.
* `serving` `multi-modal` `kernel` [Native LLM and MLLM Inference at Scale on Apple Silicon](http://arxiv.org/abs/2601.19139v1)
  > **TL;DR**: Presents vllm-mlx, a framework for native LLM and MLLM inference on Apple Silicon. Introduces content-based prefix caching for vision encoders to eliminate redundant processing. Achieves up to 28x speedup on repeated image queries and 525 tokens/second throughput.

### 2026-01-25
* `serving` [A Universal Load Balancing Principle and Its Application to Large Language Model Serving](http://arxiv.org/abs/2601.17855v1)
  > **TL;DR**: Addresses barrier-synchronized load imbalance causing idle time in LLM serving. Proposes a finite-horizon integer-optimization formulation for work allocation that adapts to heterogeneous workloads. Reduces long-run imbalance by a factor growing with batch size and improves throughput.
* `serving` `kernel` [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](http://arxiv.org/abs/2601.17768v1)
  > **TL;DR**: Addresses non-determinism in LLM inference caused by dynamic batching and GPU kernels. Proposes LLM-42, a scheduler using a verify-rollback loop with speculation to enforce determinism. Achieves throughput close to non-deterministic batching while ensuring deterministic outputs.
* `training` `kernel` [Kareus: Joint Reduction of Dynamic and Static Energy in Large Model Training](http://arxiv.org/abs/2601.17654v1)
  > **TL;DR**: Addresses high energy consumption in large model training by optimizing both dynamic and static energy. Kareus decomposes the joint optimization problem and uses multi-pass scheduling with frequency scaling. Reduces energy by up to 28.3% at iso-time or time by 27.5% at iso-energy.

### 2026-01-24
* `storage` `hardware` [Conduit: Programmer-Transparent Near-Data Processing Using Multiple Compute-Capable Resources in Solid State Drives](http://arxiv.org/abs/2601.17633v1)
  > **TL;DR**: Proposes Conduit, a programmer-transparent near-data processing framework for SSDs that leverages multiple internal compute resources. It uses a custom LLVM compiler pass for code vectorization and a runtime cost model for instruction-granularity offloading. Achieves 1.8x speedup and 46% energy reduction over prior policies.
* `networking` `training` [Scaling All-to-all Operations Across Emerging Many-Core Supercomputers](http://arxiv.org/abs/2601.17606v1)
  > **TL;DR**: Proposes new MPI all-to-all algorithms to improve collective communication performance on many-core supercomputers. Achieves up to 3x speedup over system MPI on Sapphire Rapids systems, benefiting distributed machine learning and FFT applications.

### 2026-01-23
* `training` `storage` [DataStates-LLM: Scalable Checkpointing for Transformer Models Using Composable State Providers](http://arxiv.org/abs/2601.16956v1)
  > **TL;DR**: Proposes DataStates-LLM, a scalable checkpointing system for distributed LLM training, using composable state providers for lazy, asynchronous snapshots. It achieves up to 4x higher checkpoint throughput and reduces training time by 2.2x compared to state-of-the-art.
* `kernel` `quantization` [W4A16 Mixed-Precision Matrix Multiplication on Decoupled Architecture: Kernel Design and Memory Bottleneck Analysis for Ascend NPUs](http://arxiv.org/abs/2601.16536v1)
  > **TL;DR**: Presents a W4A16 matrix multiplication kernel for Huawei Ascend NPUs to enable efficient quantized LLM inference. Uses vector cores for dequantization, cube cores for GEMM, and Split-K parallelization, achieving up to 1.74x speedup over data-parallel baselines.

### 2026-01-22
* `kernel` `training` [Sawtooth Wavefront Reordering: Enhanced CuTile FlashAttention on NVIDIA GB10](http://arxiv.org/abs/2601.16032v1)
  > **TL;DR**: Analyzes L2 cache miss patterns in CuTile-based FlashAttention kernels. Proposes Sawtooth Wavefront Reordering, a programming technique that alters the compute order to enhance cache locality. Reduces L2 misses by 50% and increases throughput by up to 60% on NVIDIA GB10.

### 2026-01-21
* `serving` `offline` [RadixMLP -- Intra-batch Deduplication for Causal Transformers](http://arxiv.org/abs/2601.15013v1)
  > **TL;DR**: Proposes RadixMLP to eliminate redundant computations in causal transformer inference caused by shared prefixes in batched sequences. Dynamically maps batches to a prefix trie for compressed computation of shared segments. Achieves 1.44-1.59x speedup on reranking workloads.
* `agent` `serving` [Optimizing FaaS Platforms for MCP-enabled Agentic Workflows](http://arxiv.org/abs/2601.14735v1)
  > **TL;DR**: Presents FAME, a serverless FaaS architecture for orchestrating MCP-enabled LLM agentic workflows. Decomposes workflows into composable functions with automated state persistence and caching. Achieves a 13x latency reduction and 66% cost savings.

### 2026-01-20
* `serving` `offloading` [ContiguousKV: Accelerating LLM Prefill with Granularity-Aligned KV Cache Management](http://arxiv.org/abs/2601.13631v1)
  > **TL;DR**: Addresses I/O bottlenecks when offloading prefix KV cache for LLM serving. Proposes ContiguousKV, a system with granularity-aligned cache management and asynchronous prefetching. Achieves a 3.85x speedup in the Re-Prefill phase over IMPRESS.
* `serving` `offloading` `storage` [ContiguousKV: Accelerating LLM Prefill with Granularity-Aligned KV Cache Management](http://arxiv.org/abs/2601.13631v1)
  > **TL;DR**: Proposes ContiguousKV, a KV cache management system that bridges semantic pruning granularity with I/O blocks to accelerate LLM prefill with offloaded cache. Uses ContiguousChunk granularity and async prefetching to eliminate read amplification and idle bubbles. Achieves 3.85x speedup over IMPRESS.

### 2026-01-19
* `agent` `serving` [Sutradhara: An Intelligent Orchestrator-Engine Co-design for Tool-based Agentic Inference](http://arxiv.org/abs/2601.12967v1)
  > **TL;DR**: Investigates high latency in tool-based LLM agents caused by sequential orchestration. Proposes Sutradhara, a co-designed system integrating orchestration with LLM serving for overlapping tool/LLM execution and semantic caching. Reduces median first token latency by 15% on A100 GPUs.
* `edge` `RL` `training` [CooperLLM: Cloud-Edge-End Cooperative Federated Fine-tuning for LLMs via ZOO-based Gradient Correction](http://arxiv.org/abs/2601.12917v1)
  > **TL;DR**: Proposes CooperLLM, a cloud-edge federated fine-tuning framework using zeroth-order optimization on devices with cloud-based gradient correction. Uses pipeline scheduling and adaptive compression to overlap computation. Reduces on-device memory by 86.4% and accelerates convergence 8.8x.
* `RL` `training` [Unleashing Efficient Asynchronous RL Post-Training via Staleness-Constrained Rollout Coordination](http://arxiv.org/abs/2601.12784v1)
  > **TL;DR**: Addresses data staleness and skewness in asynchronous RL post-training systems. Proposes StaleFlow with a global consistency protocol and flexible rollout coordination via data servers. Achieves 1.42-2.68x higher throughput than state-of-the-art systems while maintaining convergence.

### 2026-01-18
* `serving` `offloading` [Power Aware Dynamic Reallocation For Inference](http://arxiv.org/abs/2601.12241v1)
  > **TL;DR**: Proposes RAPID, a power-aware disaggregated LLM inference framework that jointly manages GPU roles and power budgets under strict power caps. Uses static/dynamic power reallocation and GPU reallocation to optimize performance. Achieves up to 2x improvement in SLO attainment at peak load.

### 2026-01-16
* `serving` `kernel` [RAPID-Serve: Resource-efficient and Accelerated P/D Intra-GPU Disaggregation](http://arxiv.org/abs/2601.11822v1)
  > **TL;DR**: Proposes RAPID-Serve for concurrent prefill and decode execution on GPUs to overcome SLO and utilization limitations of hybrid/disaggregated serving. Uses adaptive resource management and CU masking for fine-grained partitioning. Achieves average 1.7x unconstrained and 4.9x SLO-constrained throughput improvement.
* `RAG` `storage` `kernel` [GPU-Resident Inverted File Index for Streaming Vector Databases](http://arxiv.org/abs/2601.11808v1)
  > **TL;DR**: Addresses the latency of updating GPU-resident vector indices for streaming data ingestion/deletion in RAG systems. Proposes SIVF with slab-based memory allocation, a validity bitmap, and an address translation table for O(1) in-place updates in VRAM. Achieves up to 13,300× lower deletion latency (0.89 ms vs 11.8 s) and 266× speedup in end-to-end scenarios.
* `serving` `offloading` [Nixie: Efficient, Transparent Temporal Multiplexing for Consumer GPUs](http://arxiv.org/abs/2601.11743v1)
  > **TL;DR**: Investigates efficient GPU sharing for interactive ML workloads on consumer hardware. Designs Nixie, a system service coordinating GPU memory and kernels for temporal multiplexing. Improves interactive task latency by 3.8x and reduces CPU pinned memory usage by 66.8%.
* `serving` `edge` `networking` [HALO: Semantic-Aware Distributed LLM Inference in Lossy Edge Network](http://arxiv.org/abs/2601.11676v1)
  > **TL;DR**: Addresses distributed LLM inference bottlenecks in unreliable edge networks. Proposes HALO, a framework using semantic-aware neuron group allocation and relaxed synchronization to tolerate network delays. Achieves a 3.41x end-to-end speedup on a Raspberry Pi cluster.
* `serving` `edge` `offloading` [Nixie: Efficient, Transparent Temporal Multiplexing for Consumer GPUs](http://arxiv.org/abs/2601.11743v1)
  > **TL;DR**: Addresses inefficient GPU sharing for ML workloads on consumer machines where models fill GPU memory. Proposes Nixie, a system service for transparent temporal multiplexing with MLFQ-inspired scheduling. Improves interactive task latency by up to 3.8× and reduces CPU pinned memory usage by 66.8%.

### 2026-01-15
* `edge` [Mitigating GIL Bottlenecks in Edge AI Systems](http://arxiv.org/abs/2601.10582v1)
  > **TL;DR**: Investigates how to mitigate Python's GIL bottleneck in edge AI systems. Proposes an adaptive runtime system using a Blocking Ratio metric to profile I/O wait vs. GIL contention and optimize thread scaling. Achieves 96.5% of optimal performance across edge AI workloads.

### 2026-01-14
* `agentic` `serving` [AI-NativeBench: An Open-Source White-Box Agentic Benchmark Suite for AI-Native Systems](http://arxiv.org/abs/2601.09393v1)
  > **TL;DR**: Proposes AI-NativeBench, a white-box benchmark suite for evaluating AI-native agentic systems using distributed tracing. Analyzes system-level execution dynamics like protocol overhead and failure patterns across 21 system variants.
* `serving` `networking` [Cluster Workload Allocation: Semantic Soft Affinity Using Natural Language Processing](http://arxiv.org/abs/2601.09282v1)
  > **TL;DR**: Investigates using LLMs to simplify cluster workload scheduling configurations. Proposes a semantic scheduler that interprets natural language affinity hints via a Kubernetes extender, integrated with AWS Bedrock. Evaluations show >95% parsing accuracy and superior placement quality compared to standard configurations.
* `serving` `offloading` [LatencyPrism: Online Non-intrusive Latency Sculpting for SLO-Guaranteed LLM Inference](http://arxiv.org/abs/2601.09258v1)
  > **TL;DR**: Addresses the challenge of guaranteeing SLOs in heterogeneous LLM inference environments plagued by intrusive profiling. LatencyPrism provides zero-intrusion, multi-platform latency monitoring and anomaly detection without code changes. Achieves anomaly detection with an F1-score of 0.98.
* `serving` [LatencyPrism: Online Non-intrusive Latency Sculpting for SLO-Guaranteed LLM Inference](http://arxiv.org/abs/2601.09258v1)
  > **TL;DR**: Presents LatencyPrism, a zero-intrusion system for online LLM inference latency monitoring and SLO adherence. It breaks down latency across the pipeline and alerts on anomalies without code changes. Achieves an F1-score of 0.98 for distinguishing workload-driven variations from anomalies.

### 2026-01-13
* `serving` `MoE` `networking` [MixServe: An Automatic Distributed Serving System for MoE Models with Hybrid Parallelism Based on Fused Communication Algorithm](http://arxiv.org/abs/2601.08800v1)
  > **TL;DR**: Presents MixServe, a distributed serving system for MoE LLMs that uses a novel fused communication algorithm to overlap TP and EP. It automatically selects hybrid parallelism strategies, achieving up to 3.8x lower TTFT and 50.3% higher throughput.
* `edge` `serving` `offloading` [Hierarchical Online-Scheduling for Energy-Efficient Split Inference with Progressive Transmission](http://arxiv.org/abs/2601.08135v1)
  > **TL;DR**: Proposes ENACHI, a hierarchical online scheduler for DNN split inference aiming to maximize accuracy under energy and delay constraints. Uses task-level partitioning and packet-level power control with progressive transmission. Achieves a 43.12% accuracy gain with a 62.13% energy reduction.
* `serving` `hardware` [Coordinated Cooling and Compute Management for AI Datacenters](http://arxiv.org/abs/2601.08113v1)
  > **TL;DR**: Proposes a joint optimization of computing and cooling for LLM serving datacenters. Develops a hierarchical controller that adjusts GPU parallelism, frequency (DVFS), and cooling controls based on workload and thermal models. Reduces total datacenter energy consumption while meeting latency SLOs.

### 2026-01-12
* `edge` `serving` [Peformance Isolation for Inference Processes in Edge GPU Systems](http://arxiv.org/abs/2601.07600v1)
  > **TL;DR**: Analyzes GPU isolation mechanisms (MPS, MIG, Green Contexts) for predictable DL inference latency on edge devices. Evaluates temporal isolation on NVIDIA A100 and Jetson Orin. MIG provides high isolation, while Green Contexts enable fine-grained SM allocation with low overhead.
* `agent` `training` [MegaFlow: Large-Scale Distributed Orchestration System for the Agentic Era](http://arxiv.org/abs/2601.07526v1)
  > **TL;DR**: Presents MegaFlow, a distributed orchestration system for large-scale training of AI agents. It abstracts infrastructure into three services (Model, Agent, Environment) for independent scaling. The system orchestrates tens of thousands of concurrent agent tasks with high stability and resource utilization.
* `RL` `training` `agent` [OpenTinker: Separating Concerns in Agentic Reinforcement Learning](http://arxiv.org/abs/2601.07376v1)
  > **TL;DR**: Presents OpenTinker, an infrastructure for RL-based training of LLM agents that decomposes learning systems into composable components. It features a centralized scheduler for managing workloads like LoRA-based RL and SFT on shared resources. Enables efficient scaling for practical agent training.
* `serving` `edge` `kernel` [Peformance Isolation for Inference Processes in Edge GPU Systems](http://arxiv.org/abs/2601.07600v1)
  > **TL;DR**: Analyzes performance isolation mechanisms (MPS, MIG, Green Contexts) for predictable deep learning inference on shared edge GPUs. Evaluates temporal isolation and resource partitioning overhead on A100 and Jetson Orin. Finds MIG provides high isolation while Green Contexts enable fine-grained SM allocation with low overhead.

### 2026-01-10
* `training` `offline` [SkyNomad: On Using Multi-Region Spot Instances to Minimize AI Batch Job Cost](http://arxiv.org/abs/2601.06520v1)
  > **TL;DR**: Minimizes cost for AI batch jobs like training/inference with deadlines. Designs SkyNomad, a multi-region scheduler using lightweight probing and a cost model to exploit spot instance heterogeneity. Achieves cost savings of 1.25-3.96x over baselines while meeting deadlines.

### 2026-01-09
* `networking` `serving` [Rethinking Inter-Process Communication with Memory Operation Offloading](http://arxiv.org/abs/2601.06331v1)
  > **TL;DR**: Systematically reduces IPC overhead for data-intensive AI services exchanging large payloads. Proposes a unified runtime integrating hardware/software memory offloading with asynchronous pipelining and selective cache injection. Achieves up to 72% latency reduction and 2.1x throughput improvement.
* `serving` `MoE` [AIConfigurator: Lightning-Fast Configuration Optimization for Multi-Framework LLM Serving](http://arxiv.org/abs/2601.06288v1)
  > **TL;DR**: Presents AIConfigurator, a unified performance-modeling system for rapid, GPU-profiling-free configuration search in LLM serving. It decomposes inference into modelable primitives and uses a calibrated kernel database. Achieves up to 40-50% performance improvement for dense and MoE models.
* `networking` `kernel` `multi-modal` [Rethinking Inter-Process Communication with Memory Operation Offloading](http://arxiv.org/abs/2601.06331v1)
  > **TL;DR**: Addresses CPU overhead from memory copies in IPC for data-intensive AI services. Proposes a unified runtime that integrates hardware/software memory offloading into shared-memory communication via asynchronous pipelining and cache injection. Achieves up to 72% latency reduction and 2.1x throughput improvement.

### 2026-01-08
* `agentic` `serving` [Nalar: An agent serving framework](http://arxiv.org/abs/2601.05109v1)
  > **TL;DR**: Presents Nalar, a framework for efficient serving of LLM-driven agentic applications. Uses futures for dependencies, a managed state layer, and a two-level control architecture for adaptive scheduling. Achieves 34-74% tail latency reduction and scales to 130K futures.

### 2026-01-07
* `serving` `kernel` [Hummingbird: SLO-Oriented GPU Preemption at Microsecond-scale](http://arxiv.org/abs/2601.04071v1)
  > **TL;DR**: Addresses how to ensure SLO adherence when sharing GPUs for inference tasks. Proposes Hummingbird, a system enabling microsecond-scale preemption on closed-source GPUs to harvest idle GPU cycles. Improves SLO attainment for high-priority tasks by 9.7x compared to spatial sharing.
* `MoE` `edge` `serving` [A Scheduling Framework for Efficient MoE Inference on Edge GPU-NDP Systems](http://arxiv.org/abs/2601.03992v1)
  > **TL;DR**: Proposes a scheduling framework for efficient Mixture-of-Experts inference on edge GPU-NDP systems, addressing load imbalance via tensor parallelism and a load-balancing-aware scheduler. Achieves up to 2.56x lower end-to-end latency compared to SOTA.

### 2026-01-06
* `agentic` `serving` [Software-Defined Agentic Serving](http://arxiv.org/abs/2601.03197v1)
  > **TL;DR**: Proposes a software-defined networking-inspired framework for adaptive serving of complex multi-agent LLM pipelines. Enables dynamic control of agent communication based on runtime state to improve efficiency and responsiveness.
* `training` `kernel` `quantization` [Chronicals: A High-Performance Framework for LLM Fine-Tuning with 3.51x Speedup over Unsloth](http://arxiv.org/abs/2601.02609v1)
  > **TL;DR**: Addresses memory bottlenecks in LLM fine-tuning. Proposes Chronicals, a framework using fused kernels, online softmax (Cut Cross-Entropy), LoRA+, and sequence packing. Achieves 3.51x speedup (41,184 vs. 11,736 tokens/second) over Unsloth on Qwen2.5-0.5B.

### 2026-01-05
* `training` [Placement Semantics for Distributed Deep Learning: A Systematic Framework for Analyzing Parallelism Strategies](http://arxiv.org/abs/2601.02311v1)
  > **TL;DR**: Presents a systematic framework called placement semantics to analyze parallelism strategies for distributed DNN training. Derives memory consumption and communication volume from abstract placement specifications. Predictions exactly match published results, such as ZeRO-3 using 8x less memory than data parallelism.
* `serving` `offloading` [RelayGR: Scaling Long-Sequence Generative Recommendation via Cross-Stage Relay-Race Inference](http://arxiv.org/abs/2601.01712v1)
  > **TL;DR**: Addresses how to scale generative recommendation models with long sequences under tight latency SLOs. Proposes RelayGR, a system for cross-stage relay-race inference that selectively pre-infers and caches user behavior KV states. Under a fixed P99 SLO, it supports 1.5x longer sequences and improves SLO-compliant throughput by 3.6x.

### 2026-01-04
* `training` `diffusion` `kernel` [DiT-HC: Enabling Efficient Training of Visual Generation Model DiT on HPC-oriented CPU Cluster](http://arxiv.org/abs/2601.01500v1)
  > **TL;DR**: Develops DiT-HC, a system for training Diffusion Transformer models on HPC CPU clusters. Combines communication-free tensor parallelism, optimized operator kernels (HCOps), and a custom MPI backend. Achieves up to 87.7x speedup over baseline CPU libraries.
* `serving` `MoE` [Making MoE based LLM inference resilient with Tarragon](http://arxiv.org/abs/2601.01310v1)
  > **TL;DR**: Presents Tarragon, an MoE inference framework resilient to worker failures. It introduces a reconfigurable datapath to reroute requests and self-healing mechanisms for attention/expert workers. Reduces failure-induced stalls by 160-213x compared to MegaScale-Infer.

### 2026-01-03
* `agent` `offloading` `serving` [Warp-Cortex: An Asynchronous, Memory-Efficient Architecture for Million-Agent Cognitive Scaling on Consumer Hardware](http://arxiv.org/abs/2601.01298v1)
  > **TL;DR**: Addresses the linear memory scaling problem of multi-agent LLM systems. Proposes Warp-Cortex, an asynchronous architecture with Singleton Weight Sharing and topological sparsification of KV-cache. Achieves 100 concurrent agents on a single RTX 4090 using only 2.2 GB VRAM.
* `RL` `training` `networking` [OrchestrRL: Dynamic Compute and Network Orchestration for Disaggregated RL](http://arxiv.org/abs/2601.01209v1)
  > **TL;DR**: Addresses bottlenecks in disaggregated RL pipelines due to compute imbalance and dynamic network traffic. Introduces OrchestrRL with an adaptive compute scheduler and RFabric, a reconfigurable optical-electrical network fabric. Achieves up to 1.40x throughput improvement on a 48-GPU testbed.

### 2026-01-02
* `serving` `edge` [FlexSpec: Frozen Drafts Meet Evolving Targets in Edge-Cloud Collaborative LLM Speculative Decoding](http://arxiv.org/abs/2601.00644v1)
  > **TL;DR**: Explores efficient LLM serving in edge-cloud systems with evolving target models. Introduces FlexSpec, using a shared-backbone draft model compatible with multiple cloud-side targets and channel-aware adaptive speculation. Reduces end-to-end latency versus conventional speculative decoding.

### 2026-01-01
* `serving` `kernel` [Revati: Transparent GPU-Free Time-Warp Emulation for LLM Serving](http://arxiv.org/abs/2601.00397v1)
  > **TL;DR**: Presents Revati, a GPU-free time-warp emulator for rapid LLM serving performance evaluation. It virtualizes GPUs by intercepting CUDA calls and replacing kernel execution with predicted time jumps, enabling direct use of real serving code. Achieves <5% prediction error and runs 5-17x faster than real execution.

### 2025-12-30
* `training` `storage` [Understanding LLM Checkpoint/Restore I/O Strategies and Patterns](http://arxiv.org/abs/2512.24511v1)
  > **TL;DR**: Investigates I/O bottlenecks in checkpointing large-scale LLM training workloads. Designs a checkpointing engine using file system-aware aggregation and coalescing strategies with 	exttt{liburing}. Achieves up to 7.6x higher write throughput than TorchSnapshot.
* `serving` `offloading` `kernel` [PackKV: Reducing KV Cache Memory Footprint through LLM-Aware Lossy Compression](http://arxiv.org/abs/2512.24449v1)
  > **TL;DR**: Addresses the large memory footprint of the KV cache during LLM inference. Proposes PackKV, a framework using LLM-aware lossy compression algorithms for the KV cache. Achieves 75.7% higher throughput for K and 171.7% for V compared to cuBLAS kernels.

### 2025-12-29
* `edge` `serving` `kernel` [Splitwise: Collaborative Edge-Cloud Inference for LLMs via Lyapunov-Assisted DRL](http://arxiv.org/abs/2512.23310v1)
  > **TL;DR**: Proposes Splitwise, a DRL framework for adaptive partitioning of transformer layers between edge and cloud to optimize LLM inference. Minimizes latency and energy under fluctuating bandwidth by splitting attention heads and feed-forward blocks. Achieves 1.4x-2.8x lower latency and 41% energy reduction vs. baselines.

### 2025-12-28
* `serving` `MoE` `quantization` [Viability and Performance of a Private LLM Server for SMBs: A Benchmark Analysis of Qwen3-30B on Consumer-Grade Hardware](http://arxiv.org/abs/2512.23029v1)
  > **TL;DR**: Assesses if private LLM serving for SMBs is viable using consumer hardware. Benchmarks a quantized Qwen3-30B MoE model, measuring latency, throughput, and scalability under load. Achieves performance comparable to cloud services with a significant reduction in cost.
* `serving` `edge` `offloading` [Argus: Token Aware Distributed LLM Inference Optimization](http://arxiv.org/abs/2512.22925v1)
  > **TL;DR**: Presents Argus, a token-aware distributed LLM inference framework for edge-cloud systems. It predicts output token lengths for precise cost estimation and uses Lyapunov optimization for dynamic task offloading. In evaluations, it improves inference throughput by up to 2.7x under dynamic workloads.
* `networking` `training` [OptiNIC: A Resilient and Tail-Optimal RDMA NIC for Distributed ML Workloads](http://arxiv.org/abs/2512.22743v1)
  > **TL;DR**: Addresses tail latency in collective communication for distributed ML workloads. Proposes OptiNIC, an RDMA transport that removes retransmissions and in-order delivery, shifting loss recovery to the ML pipeline. Reduces 99th-percentile latency by 3.5x and improves time-to-accuracy by 2x.

### 2025-12-27
* `serving` `multi-modal` `kernel` [Modality Inflation: Energy Characterization and Optimization Opportunities for MLLM Inference](http://arxiv.org/abs/2512.22695v1)
  > **TL;DR**: Characterizes energy inefficiency in multimodal LLM inference, identifying modality inflation bottlenecks via stage-level analysis. Demonstrates that stage-wise DVFS optimization saves energy with modest performance loss, achieving up to 94% energy reduction overhead compared to text-only models.
* `RL` `training` `MoE` [RollArt: Scaling Agentic RL Training via Disaggregated Infrastructure](http://arxiv.org/abs/2512.22560v1)
  > **TL;DR**: Proposes RollArc, a distributed system to improve throughput for multi-task agentic RL training on disaggregated infrastructure via hardware-affinity mapping and fine-grained asynchrony. Achieves 1.35-2.05x end-to-end training time reduction.
* `RL` `training` [Role-Based Fault Tolerance System for LLM RL Post-Training](http://arxiv.org/abs/2512.22492v1)
  > **TL;DR**: Presents RobustRL, a fault tolerance system for RL post-training of LLMs that uses role-based isolation for trainer, rollout, and management components. It enables non-disruptive recovery via role-aware monitoring, warm standbys, and dynamic communication, achieving over 80% Effective Training Time Ratio (vs. 60% baseline) on a 256-GPU cluster.
* `serving` `kernel` [Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving](http://arxiv.org/abs/2512.22420v1)
  > **TL;DR**: Addresses the performance trade-off of static speculative decoding length under varying server load. Introduces Nightjar, a learning-based algorithm that dynamically adapts the speculative length. Achieves up to 14.8% higher throughput and 20.2% lower latency.

### 2025-12-26
* `agent` `RAG` [Agentic Structured Graph Traversal for Root Cause Analysis of Code-related Incidents in Cloud Applications](http://arxiv.org/abs/2512.22113v1)
  > **TL;DR**: Presents PRAXIS, an orchestrator for root cause analysis (RCA) of cloud incidents using an LLM-driven agentic workflow that traverses service and code dependency graphs. The system improves RCA accuracy by up to 3.1× and reduces token consumption by 3.8× compared to ReAct baselines.
* `MoE` `training` `networking` [FUSCO: High-Performance Distributed Data Shuffling via Transformation-Communication Fusion](http://arxiv.org/abs/2512.22036v1)
  > **TL;DR**: Addresses the overhead of distributed data shuffling for Mixture-of-Experts (MoE) model training. Proposes FUSCO, a library that fuses data transformation and communication via fine-grained layout interpretation and pipelining. Achieves up to 3.84x speedup over NCCL in shuffling benchmarks.
* `serving` `networking` [Optimizing Resource Allocation for Geographically-Distributed Inference by Large Language Models](http://arxiv.org/abs/2512.21884v1)
  > **TL;DR**: Studies optimal resource allocation for distributed LLM inference across servers. Formulates block placement and request routing as a MILP problem with an efficient online algorithm. Achieves substantially reduced inference time vs. PETALS in geo-distributed setups.
* `edge` `serving` `offloading` [LIME:Accelerating Collaborative Lossless LLM Inference on Memory-Constrained Edge Devices](http://arxiv.org/abs/2512.21835v1)
  > **TL;DR**: Proposes LIME, a system for lossless LLM inference on memory-constrained edge devices using interleaved pipeline parallelism and model offloading. It features fine-grained scheduling and online memory adaptation. Achieves up to 3.7x speedup over baselines.

### 2025-12-25
* `multi-modal` `offloading` [Hyperion: Low-Latency Ultra-HD Video Analytics via Collaborative Vision Transformer Inference](http://arxiv.org/abs/2512.21730v1)
  > **TL;DR**: Addresses high computational/transmission overhead for Ultra-HD video analytics with vision transformers. Proposes Hyperion, a collaborative cloud-device framework with importance scoring and dynamic scheduling of patches. Increases frame processing rate by up to 1.61x while improving accuracy by 20.2%.
* `kernel` `storage` `quantization` [nncase: An End-to-End Compiler for Efficient LLM Deployment on Heterogeneous Storage Architectures](http://arxiv.org/abs/2512.21571v1)
  > **TL;DR**: Presents nncase, an end-to-end compiler framework for efficient LLM deployment on heterogeneous storage architectures. Uses an e-graph-based term rewriting engine for global optimization and integrates modules for vectorization, distribution, and scheduling. Achieves comparable performance to hand-optimized llama.cpp on CPUs.
* `serving` `MoE` `kernel` [Efficient MoE Inference with Fine-Grained Scheduling of Disaggregated Expert Parallelism](http://arxiv.org/abs/2512.21487v1)
  > **TL;DR**: Addresses low throughput in Mixture-of-Experts inference caused by inefficient scheduling in disaggregated expert parallelism. Proposes FinDEP, a fine-grained task scheduling algorithm that optimizes computation/communication overlap through partitioning and ordering. Achieves up to 1.61x higher throughput over prior methods.

### 2025-12-24
* `training` `kernel` `multi-modal` [Mesh-Attention: A New Communication-Efficient Distributed Attention with Improved Data Locality](http://arxiv.org/abs/2512.20968v1)
  > **TL;DR**: Proposes Mesh-Attention, a distributed attention algorithm using 2D tiling to reduce communication overhead during LLM training. Achieves up to 3.4x speedup and reduces communication volume by 85.4% on 256 GPUs compared to Ring-Attention.
* `training` `offloading` [Deadline-Aware Online Scheduling for LLM Fine-Tuning with Spot Market Predictions](http://arxiv.org/abs/2512.20967v1)
  > **TL;DR**: Addresses cost-efficient scheduling of LLM fine-tuning jobs using volatile spot instances. Proposes an online framework mixing spot/on-demand instances with prediction and policy selection algorithms. Achieves up to 54.8% utility improvement over baselines.
* `training` `networking` [Diving into 3D Parallelism with Heterogeneous Spot Instance GPUs: Design and Implications](http://arxiv.org/abs/2512.20953v1)
  > **TL;DR**: Presents AutoHet, a system for automatic parallelism plan generation to optimize distributed LLM training on heterogeneous GPU spot instances. Solves an optimization problem for device grouping and load balancing, achieving up to a 1.79x training throughput speedup.

### 2025-12-23
* `serving` `kernel` [Fail Fast, Win Big: Rethinking the Drafting Strategy in Speculative Decoding via Diffusion LLMs](http://arxiv.org/abs/2512.20573v1)
  > **TL;DR**: Proposes FailFast, a speculative decoding framework using Diffusion LLMs as drafters. Dynamically adapts speculation length to 'fail fast' in hard regions and 'win big' in easy ones. Achieves up to 4.9x speedup over vanilla decoding.
* `serving` `offloading` [Predictive-LoRA: A Proactive and Fragmentation-Aware Serverless Inference System for LLMs](http://arxiv.org/abs/2512.20210v1)
  > **TL;DR**: Addresses high latency and memory fragmentation in serverless LoRA inference. Proposes Predictive-LoRA with a traffic predictor for proactive adapter prefetching and a page-based memory manager. Reduces cold start latency by 68% and improves throughput by 1.52x compared to S-LoRA.
* `agentic` `serving` [Reaching Agreement Among Reasoning LLM Agents](http://arxiv.org/abs/2512.20184v1)
  > **TL;DR**: Proposes a formal distributed consensus model and protocol (Aegean) for multi-agent reasoning LLM systems to replace static workflows. Aegean-Serve enables incremental quorum detection for early termination, reducing latency by 1.2-20x while maintaining answer quality within 2.5%.

### 2025-12-22
* `training` `serving` `networking` [RAPID-LLM: Resilience-Aware Performance analysis of Infrastructure for Distributed LLM Training and Inference](http://arxiv.org/abs/2512.19606v1)
  > **TL;DR**: Presents RAPID-LLM, a performance modeling framework for LLM training/inference on GPU clusters. It combines a hardware-aware trace generator with an extended network simulator. Predicts latency and training times within 10.4% of real measurements on A100 clusters.
* `serving` `networking` [L4: Low-Latency and Load-Balanced LLM Serving via Length-Aware Scheduling](http://arxiv.org/abs/2512.19179v1)
  > **TL;DR**: Addresses performance degradation in multi-instance LLM serving due to request-length heterogeneity. Proposes L4, a runtime system that partitions instances into length-specialized groups for dynamic load balancing. Reduces end-to-end latency by up to 67% and improves throughput by 2.89x.

### 2025-12-21
* `edge` `serving` [QoS-Aware Load Balancing in the Computing Continuum via Multi-Player Bandits](http://arxiv.org/abs/2512.18915v1)
  > **TL;DR**: Proposes QEdgeProxy, a decentralized load balancer for edge-AI workloads that formulates instance selection as a Multi-Player Bandit problem to maximize per-client QoS. It uses Kernel Density Estimation for QoS probability estimation and adaptive exploration. Achieves significantly higher QoS satisfaction than baseline methods under dynamic conditions.
* `serving` `MoE` `offloading` [Remoe: Towards Efficient and Low-Cost MoE Inference in Serverless Computing](http://arxiv.org/abs/2512.18674v1)
  > **TL;DR**: Proposes Remoe, a serverless MoE inference system that assigns expert modules to CPUs and offloads infrequently used experts to reduce memory overhead. Employs activation prediction and optimization algorithms to reduce inference cost by up to 57% and cold start latency by 47% versus baselines.

### 2025-12-20
* `video` `serving` `kernel` [Asynchronous Pipeline Parallelism for Real-Time Multilingual Lip Synchronization in Video Communication Systems](http://arxiv.org/abs/2512.18318v1)
  > **TL;DR**: Proposes an asynchronous pipeline-parallel Transformer framework for real-time multilingual lip sync in video conferencing. Integrates modules via message queues and optimizes inference with graph compilation, quantization, and kernel fusion. Reduces end-to-end latency by 3.1x versus sequential pipelines.
* `serving` `offloading` `networking` [TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack-Scale](http://arxiv.org/abs/2512.18194v1)
  > **TL;DR**: Presents TraCT, a rack-scale LLM serving system that uses CXL shared memory for KV cache transfer and storage instead of RDMA. This eliminates the NIC hop, addressing the KV transfer bottleneck. Achieves up to 9.8x lower time-to-first-token and 1.6x higher throughput.

### 2025-12-19
* `serving` `multi-modal` [Enabling Disaggregated Multi-Stage MLLM Inference via GPU-Internal Scheduling and Resource Sharing](http://arxiv.org/abs/2512.17574v1)
  > **TL;DR**: Proposes FlashCodec and UnifiedServe to optimize end-to-end Multi-modal LLM serving, addressing bottlenecks in video preprocessing/encoding and LLM inference. Uses multi-GPU decoding and logical/physical resource sharing to eliminate inter-stage blocking. Achieves up to 4.4× higher throughput vs. state-of-the-art.
* `storage` `serving` `RAG` [Scalable Distributed Vector Search via Accuracy Preserving Index Construction](http://arxiv.org/abs/2512.17264v1)
  > **TL;DR**: Investigates how to scale approximate nearest neighbor search for billion-scale vectors in distributed settings. Proposes SPIRE, an index with balanced partition granularity and an accuracy-preserving recursive construction method. Achieves up to 9.64x higher throughput than state-of-the-art systems on 8 billion vectors.

### 2025-12-18
* `MoE` `offloading` `serving` [Efficient CPU-GPU Collaborative Inference for MoE-based LLMs on Memory-Limited Systems](http://arxiv.org/abs/2512.16473v1)
  > **TL;DR**: Proposes a CPU-GPU collaborative inference framework for MoE-based LLMs on memory-limited systems using GPU expert caching and CPU offloading for cache misses. Achieves up to 5.4x higher throughput compared to state-of-the-art offloading methods.
* `kernel` `serving` [Kascade: A Practical Sparse Attention Method for Long-Context LLM Inference](http://arxiv.org/abs/2512.16391v1)
  > **TL;DR**: Addresses attention latency for long-context LLM inference. Proposes Kascade, a training-free sparse attention method that reuses Top-k indices across layers selected via dynamic programming. Achieves up to 4.1x decode attention speedup over FlashAttention-3 while matching dense accuracy.
* `serving` `scheduling` [Staggered Batch Scheduling: Co-optimizing Time-to-First-Token and Throughput for High-Efficiency LLM Inference](http://arxiv.org/abs/2512.16134v1)
  > **TL;DR**: Addresses the scheduling challenge in DP+EP LLM serving architectures where immediate dispatching causes queuing bubbles and degrades TTFT. Proposes Staggered Batch Scheduling (SBS) to buffer requests for optimal batching and a load-aware allocation strategy. Reduces TTFT by 30-40% and improves throughput by 15-20% compared to baselines.
* `serving` `kernel` [An Online Fragmentation-Aware Scheduler for Managing GPU-Sharing Workloads on Multi-Instance GPUs](http://arxiv.org/abs/2512.16099v1)
  > **TL;DR**: Proposes an online scheduler for Multi-Instance GPUs (MIG) to mitigate resource contention and fragmentation. The framework integrates load balancing, dynamic partitioning, and job migration for GPU-sharing workloads. Achieves up to a 35% improvement in makespan.
* `serving` `offloading` `networking` [MultiPath Transfer Engine: Breaking GPU and Host-Memory Bandwidth Bottlenecks in LLM Services](http://arxiv.org/abs/2512.16056v1)
  > **TL;DR**: Addresses PCIe bandwidth bottlenecks for LLM serving tasks like prefetching and model switching. Proposes MMA, a multipath data transfer scheme between GPU and host memory via dynamic library injection. Achieves a peak bandwidth of 245 GB/s, a 4.62x speedup, reducing TTFT by up to 2.38x.
* `serving` `RAG` [Trustworthy and Controllable Professional Knowledge Utilization in Large Language Models with TEE-GPU Execution](http://arxiv.org/abs/2512.16238v1)
  > **TL;DR**: Presents PKUS, a system for trustworthy LLM serving that isolates proprietary knowledge adapters in TEEs while keeping the backbone model on GPU. Combines split-execution scheduling with adapter pruning to preserve utility while achieving 8.1-11.9x lower latency than baseline TEE inference.

### 2025-12-17
* `serving` `kernel` [Dynamic Rebatching for Efficient Early-Exit Inference with DREX](http://arxiv.org/abs/2512.15705v1)
  > **TL;DR**: Addresses inefficiency in batching for Early-Exit LLM inference. Proposes DREX, a system using dynamic rebatching with a copy-free buffer and an SLA-aware scheduler. Achieves 2-12% higher throughput while eliminating involuntary exits to preserve quality.
* `training` `quantization` `offloading` [LLMQ: Efficient Lower-Precision Pretraining for Consumer GPUs](http://arxiv.org/abs/2512.15306v1)
  > **TL;DR**: Presents LLMQ, a system for efficient medium-sized LLM training on consumer GPUs. Uses 8-bit quantization, activation checkpointing, and copy-engine based collectives to overcome memory/cpu bottlenecks. Achieves 50% FLOP utilization training a 7B model on a single 16GB GPU.

### 2025-12-16
* `serving` `multi-modal` [Cornserve: Efficiently Serving Any-to-Any Multimodal Models](http://arxiv.org/abs/2512.14098v1)
  > **TL;DR**: Presents Cornserve, a serving system for any-to-any multimodal models with heterogeneous components. The system uses a planner to generate optimized deployment plans and a distributed runtime to execute them. Achieves up to 3.81x throughput improvement over baselines.

### 2025-12-15
* `kernel` `hardware` `training` [Design in Tiles: Automating GEMM Deployment on Tile-Based Many-PE Accelerators](http://arxiv.org/abs/2512.13638v1)
  > **TL;DR**: Proposes an automated framework for deploying GEMM on tile-based accelerators by connecting a deployment toolchain with a configurable model. Achieves 1.2-2.0x speedup over expert-tuned libraries on a GH200-scale configuration via higher PE utilization.
* `serving` `MoE` `offloading` [Janus: Disaggregating Attention and Experts for Scalable MoE Inference](http://arxiv.org/abs/2512.13525v1)
  > **TL;DR**: Addresses scalable Mixture-of-Experts (MoE) inference by disaggregating attention and expert modules onto separate GPU clusters. Proposes Janus, which uses an adaptive two-phase communication scheme and a lightweight GPU-kernel scheduler for expert balancing. Achieves up to 3.9x higher per-GPU throughput.
* `training` `MoE` `hardware` [SIGMA: An AI-Empowered Training Stack on Early-Life Hardware](http://arxiv.org/abs/2512.13488v1)
  > **TL;DR**: Presents SIGMA, a training stack for improving reliability and efficiency on early-life AI accelerators. Uses the LUCIA platform for cluster management and a framework for distributed MoE model training. Achieved 94.45% accelerator utilization and 21.08% MFU when training a 200B MoE model.
* `kernel` `training` [FlashFuser: Expanding the Scale of Kernel Fusion for Compute-Intensive Operators via Inter-Core Connection](http://arxiv.org/abs/2512.12949v1)
  > **TL;DR**: Presents FlashFuser, a compiler that exploits GPU inter-core connection (DSM) for kernel fusion beyond local scratchpad limits. It uses a DSM communication abstraction, dataflow analyzer, and search engine to optimize execution plans. Achieves 3.3x kernel speedup and reduces memory access by 58%.
* `serving` [PROSERVE: Unified Multi-Priority Request Scheduling for LLM Serving](http://arxiv.org/abs/2512.12928v1)
  > **TL;DR**: Addresses the challenge of LLM serving with diverse client priorities. Proposes PROSERVE, a two-tier scheduler with SlideBatching for adaptive engine-level batching and GoRouting for service-level dispatching. Increases SLO attainment by up to 52% and system gain by 35% over baselines.

### 2025-12-14
* `serving` `kernel` [Fine-Grained Energy Prediction For Parallellized LLM Inference With PIE-P](http://arxiv.org/abs/2512.12801v1)
  > **TL;DR**: Proposes PIE-P, a framework for fine-grained energy prediction of parallelized LLM inference across multiple GPUs. It uses precise sampling and models inter-GPU communication to account for parallelism overheads. Outperforms baselines in prediction accuracy, demonstrating significant improvement in energy estimation.
* `training` `kernel` [gpu_ext: Extensible OS Policies for GPUs via eBPF](http://arxiv.org/abs/2512.12615v1)
  > **TL;DR**: Presents gpu_ext, an eBPF-based runtime for programmable GPU resource management policies. Extends GPU drivers with safe hooks and a device-side eBPF runtime within GPU kernels. Evaluated on inference/training workloads, achieves up to 4.8x throughput improvement.

### 2025-12-13
* `RL` `training` [HetRL: Efficient Reinforcement Learning for LLMs in Heterogeneous Environments](http://arxiv.org/abs/2512.12476v1)
  > **TL;DR**: Presents HetRL, a distributed system for efficient LLM reinforcement learning training in infrastructures with heterogeneous GPUs. It formulates scheduling as a constrained optimization problem solved with a multi-level search algorithm. Achieves up to 9.17x higher throughput versus state-of-the-art systems.
* `training` `sparse` [BOOST: BOttleneck-Optimized Scalable Training Framework for Low-Rank Large Language Models](http://arxiv.org/abs/2512.12131v1)
  > **TL;DR**: Addresses poor scalability of low-rank bottleneck LLMs under standard tensor parallelism. Proposes BOOST, a framework with bottleneck-aware tensor parallelism and kernel/memory optimizations. Achieves 1.46-1.91x training speedup over full-rank baselines.

### 2025-12-12
* `training` `RL` [RollMux: Phase-Level Multiplexing for Disaggregated RL Post-Training](http://arxiv.org/abs/2512.11306v1)
  > **TL;DR**: Addresses the dependency bubble and low hardware utilization in disaggregated RL post-training. Proposes RollMux, a cluster scheduling framework that multiplexes rollout and training phases of different jobs using co-execution groups. Achieves a 1.84x improvement in cost efficiency over standard disaggregation.

### 2025-12-11
* `serving` `offloading` [ESS: An Offload-Centric Latent-Cache Management Architecture for DeepSeek-V3.2-Exp](http://arxiv.org/abs/2512.10576v1)
  > **TL;DR**: Addresses the GPU memory bottleneck from Latent-Cache growth in DeepSeek-V3.2-Exp inference. Proposes ESS, a system that offloads Latent-Cache to CPU memory to decouple batch size from GPU limits. Achieves up to 123% throughput improvement at 128K context length.
* `training` `kernel` `networking` [Design Space Exploration of DMA based Finer-Grain Compute Communication Overlap](http://arxiv.org/abs/2512.10236v1)
  > **TL;DR**: Proposes FiCCO, a method for finer-grain compute-communication overlap in distributed ML training. It explores execution schedules using GPU DMA engines and designs heuristics to minimize operation inefficiencies. Achieves up to 1.6x speedup over coarse-grain approaches.

### 2025-12-10
* `training` `networking` [Straggler Tolerant and Resilient DL Training on Homogeneous GPUs](http://arxiv.org/abs/2512.09685v1)
  > **TL;DR**: Proposes STAR, a straggler-tolerant training system for homogeneous GPUs. Introduces new synchronization modes with heuristic/ML-based selection and proactive resource management to minimize Time-To-Accuracy. Reduces TTA by 48-84% in PS and 51-70% in all-reduce architectures compared to state-of-the-art.
* `serving` `offloading` [WarmServe: Enabling One-for-Many GPU Prewarming for Multi-LLM Serving](http://arxiv.org/abs/2512.09472v1)
  > **TL;DR**: Proposes WarmServe, a multi-LLM serving system that uses workload prediction to prewarm universal GPU workers, employing evict-aware placement and zero-overhead memory switching. Improves time-to-first-token by up to 50.8x compared to autoscaling systems.
* `RAG` `storage` `networking` [Passing the Baton: High Throughput Distributed Disk-Based Vector Search with BatANN](http://arxiv.org/abs/2512.09331v1)
  > **TL;DR**: Addresses the challenge of high-throughput vector search for billion-scale datasets. Proposes BatANN, a distributed disk-based ANN system that passes full query state to remote machines for locality. Achieves 2.5-6.49x higher throughput than baselines while maintaining sub-6ms mean latency.
* `serving` `MoE` `kernel` [Efficient MoE Serving in the Memory-Bound Regime: Balance Activated Experts, Not Tokens](http://arxiv.org/abs/2512.09277v1)
  > **TL;DR**: Identifies that token-balancing token-routing harms MoE serving performance under memory constraints. Proposes METRO, an algorithm that balances activated experts per GPU using a novel allGather scheme. Reduces decode latency by 11-22% and improves throughput up to 4.11x over baselines.

### 2025-12-09
* `serving` `training` [Magneton: Optimizing Energy Efficiency of ML Systems via Differential Energy Debugging](http://arxiv.org/abs/2512.08365v1)
  > **TL;DR**: Presents Magneton, a differential energy debugging tool for ML systems. It profiles operator-level energy consumption across similar systems to pinpoint wasteful code/configurations. Applied to LLM inference systems, it detected 8 new energy inefficiency cases.
* `training` `kernel` `hardware` [Chopper: A Multi-Level GPU Characterization Tool & Derived Insights Into LLM Training Inefficiency](http://arxiv.org/abs/2512.08242v1)
  > **TL;DR**: Presents Chopper, a multi-level GPU profiling tool, to characterize inefficiencies in distributed LLM training. Analyzes hardware counters and kernel traces on AMD MI300X, revealing frequency overhead (DVFS) as the largest performance gap contributor, exceeding MFMA underutilization.

### 2025-12-08
* `video` `serving` `networking` [Communication-Efficient Serving for Video Diffusion Models with Latent Parallelism](http://arxiv.org/abs/2512.07350v1)
  > **TL;DR**: Addresses the communication bottleneck in parallel serving of Video Diffusion Models (VDMs). Proposes Latent Parallelism, which rotates partitioning dimensions in latent space to exploit local dependencies. Reduces communication overhead by up to 97% while maintaining generation quality.
* `edge` `RAG` `multi-modal` [Venus: An Efficient Edge Memory-and-Retrieval System for VLM-based Online Video Understanding](http://arxiv.org/abs/2512.07344v1)
  > **TL;DR**: Addresses high system overhead for VLM-based online video understanding deployments. Proposes Venus, an edge-cloud architecture with on-device keyframe memory construction and a progressive sampling algorithm for retrieval. Achieves a 15x-131x speedup in total response latency.
* `hardware` `kernel` `serving` [DCO: Dynamic Cache Orchestration for LLM Accelerators through Predictive Management](http://arxiv.org/abs/2512.07312v1)
  > **TL;DR**: Proposes DCO, a predictive cache management system for multi-core AI accelerators running LLMs. It uses dataflow-aware replacement policies, dead-block prediction, and thrashing mitigation. Achieves up to 1.80x speedup over conventional cache architectures in cycle-accurate simulation.

### 2025-12-07
* `video` `serving` `offline` [Optimizing video analytics inference pipelines: a case study](http://arxiv.org/abs/2512.07009v1)
  > **TL;DR**: Investigates how to optimize the computational cost of a video analytics pipeline for livestock monitoring. Proposes system-level optimizations including GPU acceleration, multi-level parallelization, and vectorized clustering. Achieves a 2x speedup on real-world farm video footage.
* `MoE` `edge` `training` [Stable-MoE: Lyapunov-based Token Routing for Distributed Mixture-of-Experts Training over Edge Networks](http://arxiv.org/abs/2512.06784v1)
  > **TL;DR**: Presents Stable-MoE, a Lyapunov-based framework for stable token routing and resource allocation in distributed MoE training over heterogeneous edge networks. Achieves up to 40% higher system throughput and 5% better accuracy on SVHN/CIFAR-100.

### 2025-12-06
* `training` `RL` [A-3PO: Accelerating Asynchronous LLM Training with Staleness-aware Proximal Policy Approximation](http://arxiv.org/abs/2512.06547v1)
  > **TL;DR**: Addresses training overhead of decoupled loss algorithms like GRPO for asynchronous RLHF. Proposes A-3PO, which approximates the proximal policy via interpolation instead of an extra forward pass. Reduces training time by 18% while maintaining performance.
* `kernel` `quantization` `edge` [Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices](http://arxiv.org/abs/2512.06443v1)
  > **TL;DR**: Addresses low memory bandwidth utilization in parallel, ultra-low-bit LLM inference on edge devices. Proposes Vec-LUT, a vectorized lookup paradigm with a new tensor layout and cache-aware streaming. Achieves up to 4.2x speedup over state-of-the-art baselines.

### 2025-12-05
* `kernel` `quantization` `offloading` [Compiler-supported reduced precision and AoS-SoA transformations for heterogeneous hardware](http://arxiv.org/abs/2512.05516v1)
  > **TL;DR**: Investigates data layout (AoS-to-SoA) and precision transformations for GPU kernels on heterogeneous hardware. Proposes compiler annotations to orchestrate CPU/GPU data conversions and offloading strategies. Achieves a 2.6x speedup on Nvidia G200 platforms for particle simulation kernels.

### 2025-12-04
* `kernel` `thinking` [Counting Without Running: Evaluating LLMs' Reasoning About Code Complexity](http://arxiv.org/abs/2512.04355v1)
  > **TL;DR**: Introduces gpuFLOPBench, a benchmark to evaluate if LLMs can predict FLOP counts for CUDA kernels without running them. Tests models' ability to reason about code complexity and hidden performance characteristics. Analysis shows newer models achieve perfect accuracy on straightforward kernels but large errors on cases with implicit FLOPs from intrinsics or compiler behavior.

### 2025-12-03
* `MoE` `serving` `edge` [OD-MoE: On-Demand Expert Loading for Cacheless Edge-Distributed MoE Inference](http://arxiv.org/abs/2512.03927v1)
  > **TL;DR**: Presents OD-MoE, a distributed MoE inference framework that eliminates the need for expert caching via on-demand loading and a predictive pre-fetcher. Enables inference on edge nodes with <1GB GPU memory, achieving 75% of the decoding speed of a fully cached deployment while using only 1/3 of the GPU memory.
* `training` `offloading` `storage` [FFTrainer: Fast Failover in Large-Language Model Training with Almost-Free State Management](http://arxiv.org/abs/2512.03644v1)
  > **TL;DR**: Addresses slow recovery from node failures in distributed LLM training. Proposes FFTrainer, which uses surplus network capacity for lightweight, continuous state management. Reduces recovery time by up to 98% and mitigates GPU utilization loss by 68%.
* `serving` `offloading` `networking` [TokenScale: Timely and Accurate Autoscaling for Disaggregated LLM Serving with Token Velocity](http://arxiv.org/abs/2512.03416v1)
  > **TL;DR**: Presents TokenScale, an autoscaling framework for disaggregated LLM serving that uses Token Velocity as a predictive metric and Convertible Decoders for dynamic resource use. This approach improves SLO attainment from 50-88% to 80-96% and reduces costs by 4-14% over state-of-the-art systems.

### 2025-12-02
* `serving` `kernel` [TokenPowerBench: Benchmarking the Power Consumption of LLM Inference](http://arxiv.org/abs/2512.03024v1)
  > **TL;DR**: Addresses the lack of tools for measuring LLM inference power consumption. Presents TokenPowerBench, a benchmark with declarative configuration, power measurement, and phase-aligned metrics attribution. Shows how varying batch size and quantization affects joules per token for models up to 405B parameters.
* `offloading` `storage` `training` [Offloading Artificial Intelligence Workloads across the Computing Continuum by means of Active Storage Systems](http://arxiv.org/abs/2512.02646v1)
  > **TL;DR**: Proposes an architecture using active storage systems to offload AI workloads across heterogeneous devices. Embeds computation in storage to minimize data movement, implemented with dataClay. Achieves significant reductions in memory consumption and training times while maintaining accuracy.

### 2025-12-01
* `serving` `offloading` [Tangram: Accelerating Serverless LLM Loading through GPU Memory Reuse and Affinity](http://arxiv.org/abs/2512.01357v1)
  > **TL;DR**: Addresses the cold-start latency bottleneck in serverless LLM serving due to model loading. Proposes Tangram, a system with a unified GPU memory pool for tensor reuse, on-demand KV cache allocation, and affinity-aware scheduling. Achieves up to 6.2x faster model loading.

### 2025-11-29
* `serving` `edge` `offloading` [IslandRun: Privacy-Aware Multi-Objective Orchestration for Distributed AI Inference](http://arxiv.org/abs/2512.00595v1)
  > **TL;DR**: Addresses the challenge of orchestrating LLM inference across heterogeneous devices (edge, cloud) with conflicting goals of performance, privacy, and cost. Proposes IslandRun, a system using agent-based routing and reversible anonymization to route compute to data. Achieves improved privacy and multi-objective optimization.

### 2025-11-28
* `training` `offloading` `edge` [Communication-Computation Pipeline Parallel Split Learning over Wireless Edge Networks](http://arxiv.org/abs/2511.23167v1)
  > **TL;DR**: Proposes a pipeline-parallel split learning method to overlap communication and computation in distributed training over wireless edge networks. Uses micro-batching and jointly optimizes task split and resource allocation. Reduces total training time by over 38% while maintaining accuracy.
* `serving` `RL` `networking` [Serving Heterogeneous LoRA Adapters in Distributed LLM Inference Systems](http://arxiv.org/abs/2511.22880v1)
  > **TL;DR**: Addresses performance skew from serving heterogeneous LoRA adapters. Proposes LoRAServe, a dynamic adapter placement and routing framework that rebalances adapters across GPUs using RDMA for remote access. Achieves up to 2× higher throughput and 50% fewer GPUs under SLOs compared to SOTA.

### 2025-11-27
* `serving` `edge` `networking` [DisCEdge: Distributed Context Management for Large Language Models at the Edge](http://arxiv.org/abs/2511.22599v1)
  > **TL;DR**: Proposes DisCEdge, a distributed context management system for edge LLM serving. It stores/replicates user context as token sequences instead of raw text to reduce synchronization overhead. Improves median response time by 14.46% and reduces client request size by 90%.
* `serving` `MoE` `sparse` [OmniInfer: System-Wide Acceleration Techniques for Optimizing LLM Serving Throughput and Latency](http://arxiv.org/abs/2511.22481v1)
  > **TL;DR**: Proposes OmniInfer, a unified LLM serving system that optimizes throughput and latency via Mixture-of-Experts scheduling and sparse attention acceleration. Built on vLLM, it reduces TPOT by 36% and TTFT by 38% in cluster evaluations.
* `kernel` `serving` [PAT: Accelerating LLM Decoding via Prefix-Aware Attention with Resource Efficient Multi-Tile Kernel](http://arxiv.org/abs/2511.22333v1)
  > **TL;DR**: Proposes PAT, a prefix-aware attention kernel for LLM decoding that packs queries by shared prefix and uses a multi-tile design to minimize KV cache memory accesses. Achieves 67.4% average attention latency reduction over state-of-the-art kernels.

### 2025-11-26
* `serving` `edge` `offloading` [DSD: A Distributed Speculative Decoding Solution for Edge-Cloud Agile Large Model Serving](http://arxiv.org/abs/2511.21669v1)
  > **TL;DR**: Addresses the challenge of speculative decoding for LLM inference in distributed edge-cloud environments. Introduces DSD, a framework for coordinated draft-target execution across devices, evaluated via a custom simulator and adaptive window control. Achieves up to 1.1x speedup and 9.7% higher throughput.
* `training` `MoE` `offloading` [MemFine: Memory-Aware Fine-Grained Scheduling for MoE Training](http://arxiv.org/abs/2511.21431v1)
  > **TL;DR**: Proposes MemFine, a memory-aware scheduling framework to solve the memory bottleneck in MoE training caused by dynamic token routing. It uses chunk-level decomposition and optimized recomputation guided by a memory model. Reduces activation memory by 48.03% and increases throughput by 4.42% versus full recomputation.
* `serving` `edge` [Automated Dynamic AI Inference Scaling on HPC-Infrastructure: Integrating Kubernetes, Slurm and vLLM](http://arxiv.org/abs/2511.21413v1)
  > **TL;DR**: Proposes a system to dynamically scale LLM inference on HPC infrastructure by integrating vLLM, Slurm, and Kubernetes to handle synchronous user-facing workloads. Achieves efficient scaling for up to 1000 concurrent requests with only ~500 ms end-to-end latency overhead.
* `serving` [A Dynamic PD-Disaggregation Architecture for Maximizing Goodput in LLM Inference Serving](http://arxiv.org/abs/2511.20982v1)
  > **TL;DR**: Proposes DOPD, a dynamic LLM inference system that adjusts prefill-to-decoding instance allocations based on real-time load to resolve workload imbalance. Achieves up to 1.5x higher goodput and reduces P90 TTFT by 67.5% compared to vLLM and DistServe.
* `serving` `agentic` `offline` [Aragog: Just-in-Time Model Routing for Scalable Serving of Agentic Workflows](http://arxiv.org/abs/2511.20975v1)
  > **TL;DR**: Proposes Aragog, a system for cost-aware LLM serving of agentic workflows using just-in-time model routing. It decouples configuration into an offline accuracy-preserving step and an online per-stage scheduler. At peak load, achieves 50-217% higher throughput and 32.5-78.9% lower median latency.

### 2025-11-25
* `serving` `offloading` `hardware` [Beluga: A CXL-Based Memory Architecture for Scalable and Efficient LLM KVCache Management](http://arxiv.org/abs/2511.20172v1)
  > **TL;DR**: Introduces Beluga, a CXL-based memory architecture for efficient KVCache management in LLM serving. It enables GPUs to natively access a shared memory pool via CXL switches, reducing access latency. Achieves 89.6% lower TTFT and 7.35x higher throughput vs. RDMA-based solutions.
* `training` `kernel` [QiMeng-Kernel: Macro-Thinking Micro-Coding Paradigm for LLM-Based High-Performance GPU Kernel Generation](http://arxiv.org/abs/2511.20100v1)
  > **TL;DR**: Proposes Macro Thinking Micro Coding (MTMC), a hierarchical LLM framework for generating high-performance GPU kernels. Decouples optimization strategy (reinforcement learning) from implementation (LLM coding). Achieves up to 7.3x speedup over LLMs and 2.2x over expert-optimized PyTorch kernels.
* `training` `networking` `sparse` [ParaBlock: Communication-Computation Parallel Block Coordinate Federated Learning for Large Language Models](http://arxiv.org/abs/2511.19959v1)
  > **TL;DR**: Addresses high communication latency in federated fine-tuning of large LLM blocks. Proposes ParaBlock, a scheme with parallel communication and computation threads to overlap these phases. Reduces communication costs by up to 42% while maintaining model convergence and performance.
* `diffusion` `edge` [Batch Denoising for AIGC Service Provisioning in Wireless Edge Networks](http://arxiv.org/abs/2511.19847v1)
  > **TL;DR**: Optimizes image generation service quality in wireless edge networks under latency constraints. Proposes STACKING, an algorithm for batch denoising that exploits step importance for parallelism. Achieves lower per-step delay and higher service quality compared to baseline methods.

### 2025-11-24
* `edge` `storage` `RAG` [AME: An Efficient Heterogeneous Agentic Memory Engine for Smartphones](http://arxiv.org/abs/2511.19192v1)
  > **TL;DR**: Proposes AME, a hardware-aware vector database engine for on-device agents on smartphones. It co-designs an efficient matrix pipeline and workload scheduler with mobile SoC constraints. Achieves 1.4x higher query throughput and 7x faster index construction.
* `kernel` [Low-Rank GEMM: Efficient Matrix Multiplication via Low-Rank Approximation with FP8 Acceleration](http://arxiv.org/abs/2511.18674v1)
  > **TL;DR**: Proposes Low-Rank GEMM, a matrix multiplication method using low-rank approximations and FP8 precision to reduce complexity and improve hardware efficiency. Achieves a 7.8x speedup and 75% memory savings over PyTorch FP32 on large matrices.

### 2025-11-22
* `edge` `multi-modal` `offloading` [AVERY: Adaptive VLM Split Computing through Embodied Self-Awareness for Efficient Disaster Response Systems](http://arxiv.org/abs/2511.18151v1)
  > **TL;DR**: Presents AVERY, an adaptive split-computing framework for Vision-Language Models on UAVs. It uses a dual-stream split (context/insight) and a self-aware controller to dynamically offload processing. Outperforms baselines with 93.98% lower energy consumption versus full-edge execution.
* `training` `networking` [Pier: Efficient Large Language Model pretraining with Relaxed Global Communication](http://arxiv.org/abs/2511.17849v1)
  > **TL;DR**: Addresses the high cost of global communication (e.g., all-reduce) in LLM pretraining. Proposes Pier, an optimizer with relaxed communication via momentum warmup/decay. Achieves a 2.7x-3.7x speedup in GPT-2 XL training on 256 A100s without performance loss.

### 2025-11-21
* `training` `MoE` `hardware` [Training Foundation Models on a Full-Stack AMD Platform: Compute, Networking, and System Design](http://arxiv.org/abs/2511.17127v1)
  > **TL;DR**: Presents a full-stack system design for training MoE foundation models on AMD MI300X GPUs with Pollara interconnect. Characterizes cluster networking, memory bandwidth, and introduces hardware-aware transformer sizing rules. Achieves competitive model performance with optimized throughput on pure AMD hardware.
* `kernel` `serving` [Optimizing PyTorch Inference with LLM-Based Multi-Agent Systems](http://arxiv.org/abs/2511.16964v1)
  > **TL;DR**: Investigates multi-agent LLM systems for optimizing PyTorch inference. Proposes a framework to compare different agent strategies, finding exploit-heavy strategies with error-fixing agents work best. Achieves an average 2.88x speedup on an H100 GPU across the KernelBench suite.
* `training` `MoE` [MicroMoE: Fine-Grained Load Balancing for Mixture-of-Experts with Token Scheduling](http://arxiv.org/abs/2511.16947v1)
  > **TL;DR**: Addresses load imbalance in MoE model training. Proposes MicroMoE, a distributed system with MicroEP, a fine-grained parallelization strategy using token scheduling for load balancing. Improves end-to-end training throughput by up to 47.6%.

### 2025-11-20
* `training` `RL` `kernel` [Taming the Long-Tail: Efficient Reasoning RL Training with Adaptive Drafter](http://arxiv.org/abs/2511.16665v1)
  > **TL;DR**: Proposes TLT, a system to accelerate reasoning RL training by using adaptive speculative decoding to overcome the bottleneck of long-tail response generation. Achieves over 1.7x end-to-end training speedup while preserving model accuracy.
* `RL` `serving` [Fast LLM Post-training via Decoupled and Best-of-N Speculation](http://arxiv.org/abs/2511.16193v1)
  > **TL;DR**: Addresses the slow rollout phase in LLM post-training (e.g., RLHF). Introduces SpecActor, which uses dynamic decoupled speculation and Best-of-N drafting to maximize GPU efficiency and draft accuracy. Achieves 1.3–1.7× speedup over common post-training baselines.
* `kernel` `hardware` [Can Asymmetric Tile Buffering Be Beneficial?](http://arxiv.org/abs/2511.16041v1)
  > **TL;DR**: Proposes Asymmetric Tile Buffering (ATB) to decouple input and output operand tile dimensions in GEMM, increasing arithmetic intensity. A performance model balances ATB benefits against kernel switching overhead. On AMD XDNA2 AI Engine, achieves 4.54x speedup (4.8 to 24.6 TFLOPS) for BFP16-BF16 GEMM.
* `hardware` `serving` `offloading` [A Scalable NorthPole System with End-to-End Vertical Integration for Low-Latency and Energy-Efficient LLM Inference](http://arxiv.org/abs/2511.15950v1)
  > **TL;DR**: Presents a vertically integrated system with NorthPole accelerators for scalable, low-latency LLM inference. Combines custom hardware, a runtime stack, and containerized pipeline. Delivers 2.8 ms per-user inter-token latency for an 8B model while consuming only 30 kW.

### 2025-11-19
* `kernel` `hardware` `serving` [A Tensor Compiler for Processing-In-Memory Architectures](http://arxiv.org/abs/2511.15503v1)
  > **TL;DR**: Proposes DCC, a data-centric compiler optimizing data layouts and compute code jointly for ML kernels on PIM architectures. It uses a unified tuning process with performance prediction. Achieves up to 7.71x speedup for LLM inference over GPU-only execution.
* `networking` `MoE` `training` [GPU-Initiated Networking for NCCL](http://arxiv.org/abs/2511.15076v1)
  > **TL;DR**: Investigates how to reduce GPU communication latency for AI workloads like MoE models. Proposes GPU-Initiated Networking (GIN), an NCCL extension enabling direct, CPU-bypass GPU-to-GPU communication via RDMA. Achieves lower latency device-initiated operations within NCCL's collective runtime.

### 2025-11-18
* `RL` `serving` [Seer: Online Context Learning for Fast Synchronous LLM Reinforcement Learning](http://arxiv.org/abs/2511.14617v1)
  > **TL;DR**: Addresses performance bottlenecks in synchronous LLM reinforcement learning. Proposes Seer, a system using online context learning with dynamic load balancing and grouped speculative decoding to exploit prompt similarities. Achieves up to 97% higher rollout throughput and 93% lower long-tail latency.
* `serving` `edge` `networking` [Hyperion: Hierarchical Scheduling for Parallel LLM Acceleration in Multi-tier Networks](http://arxiv.org/abs/2511.14450v1)
  > **TL;DR**: This paper tackles minimizing end-to-end latency for LLM inference in multi-tier networks. Hyperion uses a two-stage framework that jointly optimizes offline model partitioning and online request scheduling. It reduces latency by up to 52.1% compared to GPipe while increasing GPU utilization.
* `training` `offloading` `storage` [10Cache: Heterogeneous Resource-Aware Tensor Caching and Migration for LLM Training](http://arxiv.org/abs/2511.14124v1)
  > **TL;DR**: Addresses memory bottlenecks and tensor migration latency in LLM training. Proposes 10Cache, a system for intelligent tensor caching/migration across GPU, CPU, and NVMe tiers using prefetching and buffer reuse. Achieves up to 2x training speedup and an 86.6x higher GPU cache hit rate.
* `serving` `networking` [FailSafe: High-performance Resilient Serving](http://arxiv.org/abs/2511.14116v1)
  > **TL;DR**: Addresses how to sustain LLM serving performance under GPU failures in tensor-parallel settings. Proposes FailSafe with cyclic KVCache placement, hybrid attention, and dynamic routing, plus proactive backup and recovery. Achieves 2x higher throughput and 100x lower recovery latency vs. standard fault handling.
* `MoE` `offloading` `serving` [MoE-SpeQ: Speculative Quantized Decoding with Proactive Expert Prefetching and Offloading for Mixture-of-Experts](http://arxiv.org/abs/2511.14102v1)
  > **TL;DR**: Addresses the I/O bottleneck of expert offloading in MoE model inference. Proposes MoE-SpeQ, a system that uses a draft model for speculative expert prefetching and an adaptive governor to overlap I/O with computation. Achieves a 2.34x speedup over the state-of-the-art offloading framework.

### 2025-11-17
* `kernel` `inference` `sparse` [MACKO: Sparse Matrix-Vector Multiplication for Low Sparsity](http://arxiv.org/abs/2511.13061v1)
  > **TL;DR**: Proposes MACKO-SpMV, a GPU-optimized kernel and storage format for efficient sparse matrix-vector multiplication at low (30-90%) sparsity levels common in pruned LLMs. Applied to Llama2-7B, it achieves 1.5x memory reduction and 1.5x faster inference at 50% sparsity compared to a dense baseline.

### 2025-11-16
* `kernel` `training` [Iris: First-Class Multi-GPU Programming Experience in Triton](http://arxiv.org/abs/2511.12500v1)
  > **TL;DR**: Presents Iris, a multi-GPU communication library implemented in Python/Triton to simplify and optimize compute-communication overlap. Introduces tile-based symmetric memory abstractions for single-source kernels. Achieves up to 1.79x speedup over PyTorch and RCCL in GEMM+All-Scatter workloads.

### 2025-11-15
* `video` `serving` [PipeDiT: Accelerating Diffusion Transformers in Video Generation with Task Pipelining and Model Decoupling](http://arxiv.org/abs/2511.12056v1)
  > **TL;DR**: Proposes PipeDiT, a pipelining framework to reduce inference latency and memory consumption for DiT-based video generation. Key innovations include pipeline sequence parallelism, decoupling diffusion/VAE modules, and attention co-processing. Achieves 1.06x-4.02x speedups over baseline frameworks.
* `serving` `kernel` `offloading` [Striking the Right Balance between Compute and Copy: Improving LLM Inferencing Under Speculative Decoding](http://arxiv.org/abs/2511.12031v1)
  > **TL;DR**: Proposes BMC, a KV cache allocation method balancing memory copies and compute redundancy for LLM inference. It pre-allocates tensors with extra rows for in-place updates, repurposing redundancy for speculative decoding. Achieves up to 3.2x throughput acceleration over baseline HuggingFace.

### 2025-11-14
* `agentic` `edge` `serving` [UFO$^3$: Weaving the Digital Agent Galaxy](http://arxiv.org/abs/2511.11332v1)
  > **TL;DR**: Presents UFO3, a system for orchestrating LLM-powered agents across heterogeneous devices. Models user requests as mutable distributed DAGs with asynchronous execution and dynamic optimization. Achieves 31% lower end-to-end latency compared to a sequential baseline.
* `edge` `offloading` `networking` [SemanticNN: Compressive and Error-Resilient Semantic Offloading for Extremely Weak Devices](http://arxiv.org/abs/2511.11038v1)
  > **TL;DR**: Addresses how to perform accurate AI inference offloading for resource-constrained IoT devices over unreliable networks. Proposes SemanticNN, a semantic codec with a BER-aware decoder and soft quantization, that is resilient to bit errors. Reduces feature transmission volume by 56.82-344.83x while maintaining accuracy.

### 2025-11-13
* `training` `kernel` [Scalable Synthesis of distributed LLM workloads through Symbolic Tensor Graphs](http://arxiv.org/abs/2511.10480v1)
  > **TL;DR**: Presents STAGE, a framework to synthesize high-fidelity execution traces for modeling distributed LLM training workloads using symbolic tensor graphs. It enables systematic exploration of parallelization strategies and scales to model configurations spanning over 32K GPUs with tensor-level accuracy.
* `training` `hardware` [Lit Silicon: A Case Where Thermal Imbalance Couples Concurrent Execution in Multiple GPUs](http://arxiv.org/abs/2511.09861v1)
  > **TL;DR**: Identifies Lit Silicon, a thermal imbalance causing straggler GPUs in multi-GPU LLM training systems. Proposes detection/mitigation techniques and power management models, including GPU/CPU power optimization. Achieves up to 6% performance and 4% power improvements on two LLM training frameworks.
* `training` [MoFa: A Unified Performance Modeling Framework for LLM Pretraining](http://arxiv.org/abs/2511.09837v1)
  > **TL;DR**: Presents MoFa, a performance modeling framework for distributed LLM pretraining that integrates optimization features and fault tolerance overhead. It uses an enhanced cost model and fault tolerance analysis to guide system tuning. Achieves high prediction accuracy across various scenarios.
* `hardware` `offloading` [Taiji: A DPU Memory Elasticity Solution for In-production Cloud Environments](http://arxiv.org/abs/2511.09936v1)
  > **TL;DR**: Proposes Taiji, a resource-elasticity architecture for Data Processing Units (DPUs) using hybrid virtualization and parallel memory swapping to enable memory overcommitment. Achieves over 50% memory expansion with ~5% virtualization overhead and 90% of swap-ins under 10 microseconds.

### 2025-11-12
* `training` `networking` [TawPipe: Topology-Aware Weight Pipeline Parallelism for Accelerating Long-Context Large Models Training](http://arxiv.org/abs/2511.09741v1)
  > **TL;DR**: Proposes TawPipe, a topology-aware weight pipeline parallelism method for LLM training that optimizes communication hierarchy to reduce cross-node traffic. Groups devices by topology, assigns fixed weight shards, and overlaps communication. Achieves 1.56x higher throughput than WeiPipe on 24 GPUs with long sequences.
* `serving` `networking` [LLM Inference Beyond a Single Node: From Bottlenecks to Mitigations with Fast All-Reduce Communication](http://arxiv.org/abs/2511.09557v2)
  > **TL;DR**: Analyzes bottlenecks in multi-node LLM inference. Proposes NVRAR, a low-latency hierarchical all-reduce algorithm using NVSHMEM and recursive doubling. Reduces communication latency by up to 3.6x and end-to-end batch latency by 1.72x for large models like Llama 3.1 405B.
* `training` `kernel` [No Cords Attached: Coordination-Free Concurrent Lock-Free Queues](http://arxiv.org/abs/2511.09410v1)
  > **TL;DR**: Addresses high coordination overhead in concurrent queues for massively parallel AI workloads. Proposes Cyclic Memory Protection (CMP), a coordination-free lock-free queue using bounded protection windows. Outperforms state-of-the-art queues by 1.72-4x under high contention with hundreds of threads.
* `hardware` `serving` [Flex-MIG: Enabling Distributed Execution on MIG](http://arxiv.org/abs/2511.09143v2)
  > **TL;DR**: Addresses GPU underutilization from rigid NVIDIA MIG partitioning. Proposes Flex-MIG, a software framework enabling one-to-many allocation and shared-memory collectives for distributed execution across MIG instances. Improves cluster makespan by up to 17% on diverse traces.

### 2025-11-11
* `kernel` `sparse` [\uline{LO}w-c\uline{O}st yet High-\uline{P}erformant \uline{S}parse Matrix-Matrix Multiplication on Arm SME Architectures](http://arxiv.org/abs/2511.08158v1)
  > **TL;DR**: Proposes LOOPS, a hybrid framework for efficient SpMM on Arm SME architectures. Combines row-wise and vector-wise layouts to co-utilize NEON and SME units via an adaptive parallelization scheme. Achieves up to 14.4x (FP64) speedup over the baseline TACO on CPU.

### 2025-11-06
* `quantization` `sparse` `edge` [Enabling Dynamic Sparsity in Quantized LLM Inference](http://arxiv.org/abs/2511.04477v1)
  > **TL;DR**: Proposes techniques to enable dynamic sparsity in quantized LLM inference for edge devices. Key designs include a zigzag-patterned quantization layout and a specialized GEMV kernel for commodity GPUs. Achieves up to 1.55x faster decoding throughput while maintaining accuracy.

### 2025-11-05
* `edge` `serving` `kernel` [UMDAM: A Unified Data Layout and DRAM Address Mapping for Heterogenous NPU-PIM](http://arxiv.org/abs/2511.03293v1)
  > **TL;DR**: Proposes UMDAM, a unified data layout and DRAM mapping scheme for NPU-PIM co-execution to optimize LLM inference on edge devices. Uses a column-major, tile-based layout to eliminate bandwidth loss and redundant storage. Reduces TTFT by up to 3.0x and TTLT by 2.18x.
* `serving` `offloading` [SnapStream: Efficient Long Sequence Decoding on Dataflow Accelerators](http://arxiv.org/abs/2511.03092v1)
  > **TL;DR**: Proposes SnapStream, a KV cache compression method for efficient long-sequence LLM inference with continuous batching. It integrates sparsification into static-graph dataflow accelerators. Achieves 4× improved on-chip memory usage while maintaining throughput of 1832 tokens/sec for DeepSeek-671B at 128k context length.

### 2025-11-04
* `serving` `edge` `networking` [Federated Attention: A Distributed Paradigm for Collaborative LLM Inference over Edge Networks](http://arxiv.org/abs/2511.02647v1)
  > **TL;DR**: Proposes Federated Attention (FedAttn), a distributed LLM inference framework for edge networks that performs local self-attention and periodic KV matrix aggregation to preserve privacy and reduce communication. Achieves a 3.2x reduction in communication cost while maintaining response quality.
* `serving` `kernel` [From Models to Operators: Rethinking Autoscaling Granularity for Large Generative Models](http://arxiv.org/abs/2511.02248v1)
  > **TL;DR**: Proposes operator-level autoscaling for large generative models to replace inefficient model-level scaling. The framework profiles individual model operators and independently scales resources for each. Achieves up to 40% fewer GPUs while preserving SLOs, or 1.6x higher throughput under fixed resources.
* `training` `kernel` `networking` [Eliminating Multi-GPU Performance Taxes: A Systems Approach to Efficient Distributed LLMs](http://arxiv.org/abs/2511.02168v1)
  > **TL;DR**: Addresses performance inefficiencies in distributed LLM execution across multiple GPUs due to the Bulk Synchronous Parallel (BSP) model. Proposes fine-grained programming patterns using in-kernel communication primitives to replace global barriers with dataflow synchronization. Achieves a 10-20% speedup in end-to-end latency.
* `serving` `offloading` `agentic` [Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live](http://arxiv.org/abs/2511.02230v1)
  > **TL;DR**: Proposes Continuum, a serving system optimizing multi-turn LLM agent job completion time by predicting tool call durations to set KV cache time-to-live and enable program-level scheduling. Reduces average job completion time and prevents scheduling bubbles for real-world agent workloads.

### 2025-11-03
* `kernel` `training` `serving` [Optimizing Attention on GPUs by Exploiting GPU Architectural NUMA Effects](http://arxiv.org/abs/2511.02132v1)
  > **TL;DR**: Addresses performance degradation of attention kernels on disaggregated GPUs due to NUMA effects. Proposes Swizzled Head-first Mapping, a scheduling strategy aligning attention heads with NUMA domains for cache reuse. Achieves 50% higher performance on AMD MI300X with L2 cache hit rates of 80-97%.

### 2025-11-02
* `serving` `networking` [FREESH: Fair, Resource- and Energy-Efficient Scheduling for LLM Serving on Heterogeneous GPUs](http://arxiv.org/abs/2511.00807v1)
  > **TL;DR**: Explores fair, energy/carbon-efficient LLM serving on distributed, heterogeneous GPUs. Proposes FREESH, a joint routing and scheduling system that optimizes query placement and GPU frequency based on spatiotemporal power/carbon variability. Achieves 45.45% emissions reduction and 28.6% energy saving while improving SLO attainment.
* `RL` `training` [AReaL-Hex: Accommodating Asynchronous RL Training over Heterogeneous GPUs](http://arxiv.org/abs/2511.00796v1)
  > **TL;DR**: Introduces AReaL-Hex, a heterogeneity-aware system for asynchronous RL training on heterogeneous GPUs. It uses a two-phase scheduler (MILP-based planning and graph partitioning) to assign stages optimally. On reasoning tasks, it achieves 1.50x higher throughput or 1.46x cost reduction versus homogeneous deployments.

### 2025-11-01
* `serving` `edge` `multi-modal` [EPARA: Parallelizing Categorized AI Inference in Edge Clouds](http://arxiv.org/abs/2511.00603v1)
  > **TL;DR**: Proposes EPARA, an end-to-end parallel inference framework for edge clouds that categorizes AI tasks by latency sensitivity and GPU needs. It uses a task allocator, distributed handler, and state-aware scheduler to improve resource allocation. Achieves up to 2.1x higher goodput compared to prior frameworks.

### 2025-10-31
* `networking` `serving` `RL` [RDMA Point-to-Point Communication for LLM Systems](http://arxiv.org/abs/2510.27656v1)
  > **TL;DR**: Addresses the need for flexible point-to-point communication in LLM systems using diverse NICs. Proposes TransferEngine, a uniform interface that exposes one-sided WriteImm operations with completion primitives. Achieves 400 Gbps throughput and enables 1.3-second RL weight updates for trillion-parameter models.
* `training` `multi-modal` [Synergistic Tensor and Pipeline Parallelism](http://arxiv.org/abs/2510.27257v1)
  > **TL;DR**: Proposes a synergistic schedule for tensor and pipeline parallelism to reduce communication and synchronization bubbles during LLM/MLLM training. Decouples forward/backward passes into fine-grained units and braids them into a composite sequence. Improves training throughput by up to 16% over baselines.
* `serving` `offloading` [SERFLOW: A Cross-Service Cost Optimization Framework for SLO-Aware Dynamic ML Inference](http://arxiv.org/abs/2510.27182v1)
  > **TL;DR**: Addresses cost-efficient, SLO-aware serving for dynamic ML inference where requests may exit early. Proposes SERFLOW, a framework that offloads model stages between IaaS VMs and FaaS functions using stage-specific provisioning and adaptive load balancing. Reduces cloud costs by over 23%.
* `serving` `RL` [Glia: A Human-Inspired AI for Automated Systems Design and Optimization](http://arxiv.org/abs/2510.27176v1)
  > **TL;DR**: Presents Glia, an automated AI system for designing computer systems using a multi-agent LLM workflow with reasoning and experimentation. Applied to distributed GPU clusters for LLM inference, it generates novel algorithms for routing and scheduling, achieving human-expert level performance in less time.

### 2025-10-30
* `training` `agentic` `RL` [FlowMesh: A Service Fabric for Composable LLM Workflows](http://arxiv.org/abs/2510.26913v1)
  > **TL;DR**: Proposes FlowMesh, a service fabric for fine-grained execution of composite LLM workflows (e.g., RLHF, agent workflows). It decomposes workflows into operators for cross-user deduplication, batching, and global scheduling. Achieves up to 3.8x cost reduction compared to baseline pipelines.
* `serving` `MoE` `offloading` [ExpertFlow: Adaptive Expert Scheduling and Memory Coordination for Efficient MoE Inference](http://arxiv.org/abs/2510.26730v1)
  > **TL;DR**: Proposes ExpertFlow, a runtime system for MoE inference that uses adaptive expert prefetching and cache-aware routing to reduce latency from parameter transfers. It dynamically predicts expert needs to minimize cache misses, reducing model stall time to <0.1% of the baseline.
* `training` `sparse` `networking` [An All-Reduce Compatible Top-K Compressor for Communication-Efficient Distributed Learning](http://arxiv.org/abs/2510.26709v2)
  > **TL;DR**: Proposes ARC-Top-K, an All-Reduce-compatible gradient compressor for distributed training. It aligns sparsity patterns via a lightweight sketch to enable index-free communication. Achieves up to 60.7% reduction in wall-clock training time while matching Top-K accuracy.
* `RL` `training` `serving` [ReSpec: Towards Optimizing Speculative Decoding in Reinforcement Learning Systems](http://arxiv.org/abs/2510.26475v1)
  > **TL;DR**: Adapts speculative decoding to accelerate generation in RL training systems. Proposes ReSpec with dynamic SD tuning, drafter distillation, and reward-weighted updates to mitigate staleness and policy drift. Achieves up to 4.5x speedup on Qwen models (3B-14B) while preserving reward convergence.

### 2025-10-29
* `MoE` `serving` `networking` [MoEntwine: Unleashing the Potential of Wafer-scale Chips for Large-scale Expert Parallel Inference](http://arxiv.org/abs/2510.25258v1)
  > **TL;DR**: Proposes ER-Mapping and NI-Balancer to optimize MoE inference on wafer-scale chips by co-designing expert and attention layer mappings and overlapping expert migration with idle network links, achieving 62% communication reduction and 39% higher per-device performance than NVL72.

### 2025-10-27
* `edge` `offloading` `serving` [Bayes-Split-Edge: Bayesian Optimization for Constrained Collaborative Inference in Wireless Edge Systems](http://arxiv.org/abs/2510.23503v1)
  > **TL;DR**: Proposes Bayes-Split-Edge, a Bayesian optimization framework for jointly optimizing neural network split points and transmission power in edge-served inference to meet energy and latency constraints. Achieves 2.4x reduction in evaluation cost and near-linear convergence with as few as 20 function evaluations.
* `offloading` `edge` `serving` [Rethinking Inference Placement for Deep Learning across Edge and Cloud Platforms: A Multi-Objective Optimization Perspective and Future Directions](http://arxiv.org/abs/2510.22909v1)
  > **TL;DR**: Addresses optimal placement of DL model inference across edge and cloud to balance latency, cost, and privacy. Proposes a multi-objective optimization framework for partitioning and offloading, enabling tailored deployment for latency-sensitive applications like chatbots.

### 2025-10-23
* `training` `networking` `hardware` [Collective Communication for 100k+ GPUs](http://arxiv.org/abs/2510.20171v1)
  > **TL;DR**: Addresses communication bottlenecks in training LLMs at 100k+ GPU scales. Proposes NCCLX, a collective communication framework optimizing all-reduce and all-gather for ultra-scale clusters, achieving significant throughput and latency improvements over standard NCCL on Llama4 training.
* `training` `MoE` `offloading` [AsyncHZP: Hierarchical ZeRO Parallelism with Asynchronous Scheduling for Scalable LLM Training](http://arxiv.org/abs/2510.20111v1)
  > **TL;DR**: Proposes AsyncHZP, an asynchronous hierarchical ZeRO variant that reduces communication overhead and improves memory efficiency in large-scale LLM training. By adaptively resharding and overlapping communication with computation via multi-stream scheduling, it achieves superior scalability over ND parallelism on both dense and MoE models.

### 2025-10-22
* `MoE` `training` `networking` [HybridEP: Scaling Expert Parallelism to Cross-Datacenter Scenario via Hybrid Expert/Data Transmission](http://arxiv.org/abs/2510.19470v1)
  > **TL;DR**: Addresses scalability limits of MoE training across datacenters due to low cross-DC bandwidth. Proposes HybridEP, a framework that dynamically optimizes expert and data communication patterns via modeling-guided hybrid transmission, achieving up to 5.6x speedup under constrained bandwidth.
* `training` `MoE` `networking` [RailS: Load Balancing for All-to-All Communication in Distributed Mixture-of-Experts Training](http://arxiv.org/abs/2510.19262v2)
  > **TL;DR**: Addresses all-to-all communication bottlenecks in distributed MoE training by leveraging Rail topology symmetry to enable local, topology-aware load balancing. RailS uses multipath spraying and LPT scheduling to reduce iteration time by up to 40% and boost bus bandwidth by up to 78%.
* `RL` `serving` `offloading` [RLBoost: Harvesting Preemptible Resources for Cost-Efficient Reinforcement Learning on LLMs](http://arxiv.org/abs/2510.19225v1)
  > **TL;DR**: RLBoost improves cost-efficiency of LLM reinforcement learning by harvesting preemptible GPUs for rollout stages, using adaptive offloading, pull-based weight transfer, and token-level response migration. It achieves 1.51x–1.97x higher throughput and 28%–49% better cost efficiency than on-demand-only setups.

### 2025-10-21
* `training` `sparse` `distributed` [MTraining: Distributed Dynamic Sparse Attention for Efficient Ultra-Long Context Training](http://arxiv.org/abs/2510.18830v1)
  > **TL;DR**: Addresses inefficient training of LLMs with ultra-long contexts due to computational imbalance. Proposes MTraining, a distributed method with dynamic sparse attention and balanced ring attention, achieving 6× higher training throughput while scaling context from 32K to 512K tokens on 32 A100 GPUs.
* `serving` `offloading` [Tokencake: A KV-Cache-centric Serving Framework for LLM-based Multi-Agent Applications](http://arxiv.org/abs/2510.18586v1)
  > **TL;DR**: Addresses KV-cache inefficiencies in LLM-based multi-agent serving due to memory contention and idle stalls. Tokencake introduces agent-aware space and time schedulers with proactive KV-cache offloading and predictive upload, reducing end-to-end latency by 47.06% and boosting GPU memory utilization by 16.9% over vLLM.
* `serving` `edge` `thinking` [SLICE: SLO-Driven Scheduling for LLM Inference on Edge Computing Devices](http://arxiv.org/abs/2510.18544v1)
  > **TL;DR**: Addresses SLO-aware LLM inference scheduling on edge devices by optimizing TTFT, TPOT, and end-to-end latency. Proposes SLICE, a utility-driven scheduler with dynamic generation rate control, achieving up to 35× higher SLO attainment than Orca and FastServe.

### 2025-10-20
* `training` `kernel` `sparse` [Efficient Long-context Language Model Training by Core Attention Disaggregation](http://arxiv.org/abs/2510.18121v1)
  > **TL;DR**: Proposes Core Attention Disaggregation (CAD) to eliminate load imbalance in long-context LLM training by offloading attention computation to dedicated devices. Leverages stateless, composable attention kernels with dynamic rebatching, achieving up to 1.35x training throughput on 512k context lengths.

### 2025-10-19
* `serving` `offloading` `thinking` [Justitia: Fair and Efficient Scheduling for LLM Applications](http://arxiv.org/abs/2510.17015v1)
  > **TL;DR**: Addresses unfair and inefficient scheduling of LLM applications in shared GPU environments. Proposes Justitia, a memory-centric scheduler using neural demand prediction and virtual-time fair queuing to balance efficiency and worst-case guarantees, reducing completion time by up to 3.2× while ensuring fairness compared to vLLM.

### 2025-10-18
* `networking` `training` [Reimagining RDMA Through the Lens of ML](http://arxiv.org/abs/2510.16606v1)
  > **TL;DR**: Celeris redesigns RDMA transport for distributed ML training by eliminating strict reliability and in-order delivery, leveraging ML's fault tolerance to reduce tail latency. By removing retransmissions and using software-level recovery (e.g., Hadamard Transform), it cuts 99th-percentile latency by 2.3x and reduces BRAM usage by 67%.
* `serving` `offloading` `quantization` [FourierCompress: Layer-Aware Spectral Activation Compression for Efficient and Accurate Collaborative LLM Inference](http://arxiv.org/abs/2510.16418v1)
  > **TL;DR**: Addresses communication bottlenecks in collaborative LLM inference by compressing intermediate activations across edge-client and server boundaries. Proposes FourierCompress, a layer-aware FFT-based method retaining low-frequency coefficients, achieving 7.6x compression with <0.3% accuracy loss and 32x faster compression than Top-k.
* `training` `offloading` `sparse` [MeCeFO: Enhancing LLM Training Robustness via Fault-Tolerant Optimization](http://arxiv.org/abs/2510.16415v1)
  > **TL;DR**: Proposes MeCeFO, a fault-tolerant LLM training system that transfers failed node workloads to neighbors with minimal overhead using skip-connections, recomputation, and low-rank gradient approximation. Achieves 5.0–6.7× higher resilience than SOTA with only 4.18% throughput drop under failures.

### 2025-10-17
* `training` `serving` `hardware` [GOGH: Correlation-Guided Orchestration of GPUs in Heterogeneous Clusters](http://arxiv.org/abs/2510.15652v1)
  > **TL;DR**: Proposes GOGH, a learning-based system for adaptive GPU resource orchestration in heterogeneous clusters to minimize energy and meet performance targets. Uses two neural networks to predict model-hardware compatibility and co-location effects, improving allocation over time. Reduces energy consumption by up to 27% while maintaining SLOs.
* `training` `kernel` `sparse` [PRISM: Probabilistic Runtime Insights and Scalable Performance Modeling for Large-Scale Distributed Training](http://arxiv.org/abs/2510.15596v1)
  > **TL;DR**: PRISM models stochastic performance variability in large-scale distributed training, offering probabilistic guarantees on training time. It identifies communication kernels (e.g., AllGather, ReduceScatter) as primary variability sources and enables 1.26x performance gains via placement-aware optimization, with 20.8% KS distance in prediction accuracy.
* `serving` `thinking` [BeLLMan: Controlling LLM Congestion](http://arxiv.org/abs/2510.15330v1)
  > **TL;DR**: Addresses LLM inference congestion due to uncontrolled autoregressive token generation. Proposes beLLMan, a feedback controller that dynamically adjusts output length based on system load, reducing end-to-end latency by up to 8× and energy use by 25% while increasing request throughput by 19%.

### 2025-10-16
* `serving` `multi-modal` `offloading` [xLLM Technical Report](http://arxiv.org/abs/2510.14686v1)
  > **TL;DR**: Designs xLLM, a high-performance LLM serving framework with decoupled service-engine architecture for multimodal inference, featuring dynamic PD/EPD disaggregation and global KV cache management. Achieves up to 2.2x higher throughput than vLLM-Ascend under identical TPOT constraints on Qwen models.
* `training` `offloading` `hardware` [ScalePool: Hybrid XLink-CXL Fabric for Composable Resource Disaggregation in Unified Scale-up Domains](http://arxiv.org/abs/2510.14580v1)
  > **TL;DR**: Proposes ScalePool, a hybrid XLink-CXL fabric for disaggregated memory and accelerator interconnection in LLM training clusters. Achieves 1.22x average speedup and 4.5x lower latency for memory-intensive workloads by enabling coherent, tiered memory pooling beyond RDMA.
* `serving` `offline` [FairBatching: Fairness-Aware Batch Formation for LLM Inference](http://arxiv.org/abs/2510.14392v1)
  > **TL;DR**: Addresses computational unfairness in LLM inference batching by redesigning batch formation to balance prefill and decode tasks. Introduces adaptive budgeting and dynamic scheduling to reduce TTFT tail latency by up to 2.29x while improving single-node and cluster capacity by 20.0% and 54.3%, respectively.

### 2025-10-15
* `serving` `offloading` `networking` [FIRST: Federated Inference Resource Scheduling Toolkit for Scientific AI Model Access](http://arxiv.org/abs/2510.13724v1)
  > **TL;DR**: FIRST enables federated LLM inference across distributed HPC clusters using a cloud-like API, auto-scaling resources and maintaining hot nodes for low-latency serving. It achieves scalable, on-premises generation of billions of tokens daily without commercial cloud reliance.
* `serving` `offloading` `thinking` [Adaptive Rescheduling in Prefill-Decode Disaggregated LLM Inference](http://arxiv.org/abs/2510.13668v1)
  > **TL;DR**: Addresses workload imbalance in disaggregated LLM inference due to unpredictable decode lengths. Proposes ARES, a system using LLM-internal state to predict output length and dynamically reschedule decode tasks, reducing P99 TPOT by 74.77% and improving goodput by 2.24×.
* `quantization` `hardware` `edge` [F-BFQ: Flexible Block Floating-Point Quantization Accelerator for LLMs](http://arxiv.org/abs/2510.13401v1)
  > **TL;DR**: Designs a hardware accelerator (F-BFQ) to efficiently execute mixed block-floating-point quantized LLMs on edge devices, dynamically switching between BFP variants without reconfiguration. Achieves 1.4x faster inference than Arm NEON CPU and 5.2 tokens/s on AMD Kria.
* `serving` `offloading` `RAG` [BanaServe: Unified KV Cache and Dynamic Module Migration for Balancing Disaggregated LLM Serving in AI Infrastructure](http://arxiv.org/abs/2510.13223v1)
  > **TL;DR**: Addresses load imbalance in disaggregated LLM serving by dynamically migrating KV cache and model layers between prefill and decode nodes. Enables cache-agnostic scheduling with overlapped transmission, achieving 1.2x-3.9x higher throughput and up to 78.4% lower latency than vLLM.

### 2025-10-14
* `RL` `training` `offloading` [Laminar: A Scalable Asynchronous RL Post-Training Framework](http://arxiv.org/abs/2510.12633v1)
  > **TL;DR**: Addresses scalability bottlenecks in RL post-training of LLMs caused by trajectory latency skew. Proposes Laminar, a fully decoupled architecture with tiered relay workers for asynchronous parameter updates and dynamic trajectory repackaging. Achieves up to 5.48× training throughput speedup on a 1024-GPU cluster.

### 2025-10-13
* `training` `serving` `offloading` [An Explorative Study on Distributed Computing Techniques in Training and Inference of Large Language Models](http://arxiv.org/abs/2510.11211v1)
  > **TL;DR**: Explores distributed computing techniques for training and serving LLMs, including system modifications to enable consumer-grade deployment and a comparative analysis of three serving frameworks. Implements a metaheuristic-based offloading method that reduces memory usage by up to 40% on consumer hardware.

### 2025-10-12
* `training` `sparse` `offloading` [DCP: Addressing Input Dynamism In Long-Context Training via Dynamic Context Parallelism](http://arxiv.org/abs/2510.10620v1)
  > **TL;DR**: Addresses dynamic sequence length and attention pattern variability in long-context LLM training. Proposes DCP, a fine-grained dynamic context parallelism framework that adapts data and computation blocks to device resources, achieving up to 1.46x end-to-end training speed-up over static methods.

### 2025-10-11
* `serving` `offloading` `MoE` [SP-MoE: Speculative Decoding and Prefetching for Accelerating MoE-based Model Inference](http://arxiv.org/abs/2510.10302v1)
  > **TL;DR**: Proposes SP-MoE, an SD-aware offloading framework for MoE-based LLM inference that prefetches experts using draft-target model correspondence and pipelines I/O to reduce latency. Achieves 1.07–3.5× speedup in tokens-per-token (TPOT) over state-of-the-art methods.

### 2025-10-10
* `serving` `hardware` [SPAD: Specialized Prefill and Decode Hardware for Disaggregated LLM Inference](http://arxiv.org/abs/2510.08544v1)
  > Designs specialized hardware chips for disaggregated LLM inference, tailoring prefill (compute-heavy) and decode (memory-heavy) stages to their distinct workloads. SPAD achieves 19%-41% lower hardware cost and 2%-17% lower TDP than GPU-based systems while maintaining performance.

### 2025-10-09
* `serving` `MoE` `offloading` [From Tokens to Layers: Redefining Stall-Free Scheduling for LLM Serving with Layered Prefill](http://arxiv.org/abs/2510.08055v1)
  > Addresses high energy and latency in MoE LLM serving due to redundant expert weight loads during chunked prefill. Proposes layered prefill, which schedules by layer groups instead of tokens to eliminate reloads. Reduces TTFT by up to 70% and per-token energy by 22% while maintaining stall-free decoding.

### 2025-10-08
* `kernel` [Vectorized FlashAttention with Low-cost Exponential Computation in RISC-V Vector Processors](http://arxiv.org/abs/2510.06834v1)
  > **TL;DR**: Vectorizes FlashAttention on RISC-V vector processors using low-cost exponential approximations and tiling to optimize attention kernels. Achieves significant performance gains without custom ISA extensions.
* `RL` `training` [EARL: Efficient Agentic Reinforcement Learning Systems for Large Language Models](http://arxiv.org/abs/2510.05943v1)
  > **TL;DR**: Addresses scalability bottlenecks in agentic RL training for LLMs by dynamically adapting parallelism and decentralizing intermediate data exchange. Achieves 2.1× higher throughput and eliminates OOM failures during long-context RL training.

### 2025-10-01 ~ 2025-10-07
* `agentic` `offloading` `serving` [Toward Systems Foundations for Agentic Exploration](http://arxiv.org/abs/2510.05556v1)
  > **TL;DR**: Addresses the need for efficient execution branching in LLM agents. Proposes foundational support for fork semantics, side-effect isolation, and microsecond-scale forking. Enables scalable agentic exploration with order-of-magnitude faster snapshot/restore than existing tools.
* `MoE` `serving` [Orders in Chaos: Enhancing Large-Scale MoE LLM Serving with Data Movement Forecasting](http://arxiv.org/abs/2510.05497v1)
  > **TL;DR**: Addresses data movement bottlenecks in large-scale MoE LLM serving by forecasting expert selection patterns via massive profiling, enabling architectural optimizations that achieve up to 6.3X speedup on DeepSeek V3.
* `training` `offloading` [OptPipe: Memory- and Scheduling-Optimized Pipeline Parallelism for LLM Training](http://arxiv.org/abs/2510.05186v1)
  > **TL;DR**: Optimizes pipeline parallelism for LLM training by formulating scheduling as a constrained optimization problem that balances memory, computation, and bubble minimization. Dynamically adjusts activation offloading and scheduling to reduce idle time by up to 50% under fixed memory constraints.
* `agentic` `serving` `thinking` [Speculative Actions: A Lossless Framework for Faster Agentic Systems](http://arxiv.org/abs/2510.04371v1)
  > **TL;DR**: Proposes speculative actions to accelerate agentic systems by predicting future actions with faster models, enabling parallel execution. Achieves up to 55% accuracy in action prediction and significantly reduces end-to-end latency in real-world environments.
* `serving` `thinking` `MoE` [SATER: A Self-Aware and Token-Efficient Approach to Routing and Cascading](http://arxiv.org/abs/2510.05164v1)
  > **TL;DR**: How to reduce cost and latency of LLM inference while maintaining performance? SATER introduces a self-aware routing and cascade framework with confidence-aware rejection and preference optimization, cutting computational cost by >50% and cascade latency by >80%.
* `diffusion` `MoE` [Paris: A Decentralized Trained Open-Weight Diffusion Model](http://arxiv.org/abs/2510.03434v1)
  > **TL;DR**: Can high-quality diffusion models be trained decentralized without gradient synchronization? Paris uses 8 isolated expert diffusion models with a router for inference, achieving comparable quality to centralized baselines using 16× less compute and 14× less data.
* `serving` `diffusion` [TridentServe: A Stage-level Serving System for Diffusion Pipelines](http://arxiv.org/abs/2510.02838v1)
  > **TL;DR**: Addresses inefficient static serving of diffusion pipelines by introducing dynamic stage-level resource allocation. TridentServe co-optimizes stage placement and request routing, achieving up to 4.1x lower P95 latency while improving SLO attainment.
* `MoE` `serving` [ElasticMoE: An Efficient Auto Scaling Method for Mixture-of-Experts Models](http://arxiv.org/abs/2510.02613v1)
  > **TL;DR**: Enables fine-grained, zero-downtime scaling of MoE LLMs during inference by decoupling execution from memory operations and using zero-copy remapping. Achieves up to 9× lower scale-up latency and 2× higher throughput during scaling.
* `serving` `diffusion` [TetriServe: Efficient DiT Serving for Heterogeneous Image Generation](http://arxiv.org/abs/2510.01565v1)
  > **TL;DR**: Addresses efficient serving of DiT models under heterogeneous SLOs by introducing step-level sequence parallelism and round-based scheduling. TetriServe dynamically adjusts parallelism per request step, achieving up to 32% higher SLO attainment while maintaining image quality.
* `agentic` `serving` [FlashResearch: Real-time Agent Orchestration for Efficient Deep Research](http://arxiv.org/abs/2510.05145v1)
  > **TL;DR**: How to accelerate deep research agents by parallelizing sequential reasoning? FlashResearch dynamically decomposes queries into tree-structured tasks and orchestrates parallel execution across breadth and depth, achieving 5x speedup while maintaining report quality.
* `training` `networking` [An Efficient, Reliable and Observable Collective Communication Library in Large-scale GPU Training Clusters](http://arxiv.org/abs/2510.00991v1)
  > **TL;DR**: Designs ICCL, a collective communication library for large-scale LLM training, to improve P2P efficiency, tolerate NIC failures, and enable microsecond-level anomaly observability, achieving 28.5% lower latency and 6.02% higher training throughput than NCCL.
* `training` `offloading` [ElasWave: An Elastic-Native System for Scalable Hybrid-Parallel Training](http://arxiv.org/abs/2510.00606v3)
  > **TL;DR**: Designs an elastic-native LLM training system that maintains parameter consistency and low recovery time during dynamic scaling. Introduces multi-dimensional scheduling, online resharding, and asynchronous migration with in-memory snapshots. Achieves 1.6× higher throughput and 51% lower MTTR than baselines.
* `MoE` `training` [FlowMoE: A Scalable Pipeline Scheduling Framework for Distributed Mixture-of-Experts Training](http://arxiv.org/abs/2510.00207v2)
  > **TL;DR**: FlowMoE develops a unified pipeline scheduling framework for distributed MoE training by integrating MHA, gating, expert computation, and communication. It uses tensor chunk-based priority scheduling to overlap all-reduce with computing, reducing training time by up to 57%.
* `training` `kernel` [LoRAFusion: Efficient LoRA Fine-Tuning for LLMs](http://arxiv.org/abs/2510.00206v1)
  > **TL;DR**: Improves LoRA fine-tuning efficiency by fusing memory-bound ops via kernel optimization and scheduling multiple LoRA adapters with adaptive batching. Achieves up to 1.96× speedup over Megatron-LM and 1.46× over mLoRA.
* `networking` `training` `serving` [Lattica: A Decentralized Cross-NAT Communication Framework for Scalable AI Inference and Training](http://arxiv.org/abs/2510.00183v2)
  > **TL;DR**: Designs a decentralized cross-NAT framework to enable scalable AI training and inference without centralized infrastructure. Uses NAT traversal, CRDTs, and DHT-based discovery for peer-to-peer model synchronization. Achieves reliable communication in permissionless environments with low latency and high throughput.
* `serving` [TASP: Topology-aware Sequence Parallelism](http://arxiv.org/abs/2509.26541v2)
  > **TL;DR**: Addresses inefficient communication in sequence parallelism for long-context LLMs by decomposing Ring AllGather into topology-aware concurrent ring paths. TASP exploits AlltoAll accelerator topology to boost communication efficiency, achieving up to 3.58x speedup over Ring Attention.
* `serving` `offloading` [Parallax: Efficient LLM Inference Service over Decentralized Environment](http://arxiv.org/abs/2509.26182v1)
  > **TL;DR**: How to efficiently serve LLMs over decentralized, heterogeneous GPU pools? Parallax uses a two-phase scheduler for layer-wise model allocation and dynamic pipeline construction, reducing latency by up to 40% and improving throughput versus decentralized baselines.

### 2025-09-16 ~ 2025-09-30
* `serving` `storage` [Accelerating LLM Inference with Precomputed Query Storage](http://arxiv.org/abs/2509.25919v1)
  > **TL;DR**: Reduces LLM inference latency by precomputing and storing response pairs for predictable queries. Uses LLM-driven query generation and disk-backed vector indexing for efficient retrieval. Achieves up to 17.3% latency reduction without compromising response quality.
* `edge` `hardware` `kernel` [Context-Driven Performance Modeling for Causal Inference Operators on Neural Processing Units](http://arxiv.org/abs/2509.25155v1)
  > **TL;DR**: How to enable efficient long-context LLM inference on edge NPUs? Analyzes quadratic vs. sub-quadratic attention operators on NPUs, identifying memory-bound vs. compute-bound bottlenecks, and proposes hardware-aware model co-design. Achieves up to 95% reduction in pipeline stalls for long contexts.
* `MoE` `serving` [GRACE-MoE: Grouping and Replication with Locality-Aware Routing for Efficient Distributed MoE Inference](http://arxiv.org/abs/2509.25041v1)
  > **TL;DR**: Addresses high communication overhead and load imbalance in distributed MoE inference. Proposes GRACE-MoE with expert grouping, dynamic replication, and locality-aware routing to co-optimize communication and computation. Achieves up to 3.79x latency reduction over SOTA systems.
* `MoE` `serving` `load-balancing` [From Score Distributions to Balance: Plug-and-Play Mixture-of-Experts Routing](http://arxiv.org/abs/2510.03293v1)
  > **TL;DR**: How to improve MoE inference efficiency without retraining? LASER dynamically balances expert load using gate score distributions, routing tokens to least-loaded experts when scores are ambiguous. Achieves up to 30% lower latency and higher throughput on Mixtral and DeepSeek-MoE with near-zero accuracy drop.
* `training` [HAPT: Heterogeneity-Aware Automated Parallel Training on Heterogeneous Clusters](http://arxiv.org/abs/2509.24859v1)
  > **TL;DR**: HAPT automates parallel training on heterogeneous GPU clusters by optimizing inter-operator parallel strategies and adaptive 1F1B scheduling to maximize computation-communication overlap, achieving 1.3x-1.6x higher training throughput than existing frameworks.
* `serving` `offloading` [SparseServe: Unlocking Parallelism for Dynamic Sparse Attention in Long-Context LLM Serving](http://arxiv.org/abs/2509.24626v1)
  > **TL;DR**: How to enable efficient serving of long-context LLMs using dynamic sparse attention? SparseServe introduces hierarchical HBM-DRAM KV cache management with fragmentation-aware transfers, working-set-aware batching, and layer-segmented prefill, achieving up to 9.26x lower TTFT and 3.14x higher throughput.
* `serving` `multi-modal` [RServe: Overlapping Encoding and Prefill for Efficient LMM Inference](http://arxiv.org/abs/2509.24381v1)
  > **TL;DR**: Addressing high latency in LMM inference, REDServe overlaps multimodal encoding with language model prefill via disaggregation and fine-grained scheduling, achieving up to 66% lower latency and 109% higher throughput.
* `RL` `training` [RL in the Wild: Characterizing RLVR Training in LLM Deployment](http://arxiv.org/abs/2509.25279v1)
  > **TL;DR**: Characterizes system challenges in RL with verifiable rewards (RLVR) for LLM training, identifying issues like GPU idling and load imbalance due to skewed workloads; proposes PolyTrace benchmark achieving 94.7% accuracy in workload simulation.
* `serving` `training` `edge` [MACE: A Hybrid LLM Serving System with Colocated SLO-aware Continuous Retraining Alignment](http://arxiv.org/abs/2510.03283v1)
  > **TL;DR**: How to jointly serve LLM inference and fine-tuning on edge devices without violating SLOs? MACE collocates inference and iteration-level retraining with dynamic GPU resource allocation, achieving up to 63% lower latency while maintaining >85% GPU utilization on NVIDIA AGX Orin.
* `training` `sparse` [AdaPtis: Reducing Pipeline Bubbles with Adaptive Pipeline Parallelism on Heterogeneous Models](http://arxiv.org/abs/2509.23722v1)
  > **TL;DR**: Addresses pipeline bubbles in LLM training caused by model heterogeneity by jointly optimizing partition, placement, and scheduling. AdaPtis uses a performance model to guide adaptive pipeline parallelism, achieving up to 2.14x speedup over Megatron-LM.
* `serving` [A Predictive and Synergistic Two-Layer Scheduling Framework for LLM Serving](http://arxiv.org/abs/2509.23384v3)
  > **TL;DR**: Addresses inefficient two-layer LLM serving by introducing predictive, synergistic scheduling to bridge cluster- and engine-layer information gaps. Uses a performancemodel for adaptive batching and state-driven routing, improving SLO attainment by 43% and throughput by 3x.
* `serving` `quantization` `edge` [Scaling LLM Test-Time Compute with Mobile NPU on Smartphones](http://arxiv.org/abs/2509.23324v1)
  > **TL;DR**: Can smaller LLMs match larger models' accuracy on smartphones by leveraging underused NPU compute via test-time scaling? Proposes hardware-aware quantization and LUT optimizations for NPU-efficient inference, achieving up to 2.2× speedup and matching larger model accuracy.
* `training` [A Flexible Programmable Pipeline Parallelism Framework for Efficient DNN Training](http://arxiv.org/abs/2510.05112v2)
  > **TL;DR**: Designs FlexPipe, a programmable framework for automated and customizable pipeline parallelism in DNN training, using a DSL and scheduler to explore efficient schedules; achieves up to 2.28× speedup over Megtron-LM.
* `MoE` `quantization` `offloading` [Breaking the MoE LLM Trilemma: Dynamic Expert Clustering with Structured Compression](http://arxiv.org/abs/2510.02345v1)
  > **TL;DR**: Addresses the MoE trilemma by dynamically clustering experts and applying structured compression with hierarchical routing, mixed-precision storage (FP16/INT4), and dynamic offloading, reducing parameters by 80% while improving throughput by 10–20% and load balance by 3×.
* `training` `hardware` [Efficient Fine-Grained GPU Performance Modeling for Distributed Deep Learning of LLM](http://arxiv.org/abs/2509.22832v1)
  > **TL;DR**: Predicts end-to-end LLM training time across distributed GPUs by decomposing models into primitives and using lightweight hardware-aware models. Achieves <10% prediction error on 20B models across 128 GPUs while running entirely on CPU.
* `training` `sparse` [Zeppelin: Balancing Variable-length Workloads in Data Parallel Large Model Training](http://arxiv.org/abs/2509.21841v2)
  > **TL;DR**: Addresses load imbalance in data-parallel LLM training due to variable sequence lengths. Introduces hierarchical sequence partitioning, dynamic NIC routing, and module-aware remapping to balance computation and communication. Achieves 2.80x speedup over state-of-the-art.
* `multi-modal` `serving` `edge` `kernel` [Tiny but Mighty: A Software-Hardware Co-Design Approach for Efficient Multimodal Inference on Battery-Powered Small Devices](http://arxiv.org/abs/2510.05109v1)
  > **TL;DR**: Designs a software-hardware co-designed system to efficiently run multimodal models on battery-powered edge devices by modularly scheduling vision, audio, and language components across heterogeneous accelerators. Uses optimized low-bit kernels and token-aware buffering, reducing energy consumption by 42.3% and enabling all-day LMM inference on-device.
* `training` `sparse` [Data-Centric Elastic Pipeline Parallelism for Efficient Long-Context LLM Training](http://arxiv.org/abs/2509.21275v1)
  > **TL;DR**: Addresses inefficient pipeline parallelism in long-context LLM training by adaptively switching between token- and batch-level partitioning. InfiniPipe uses workload-aware sequence packing and stage-aware checkpointing to balance load and reduce memory. Achieves 1.69x speedup over SOTA.
* `training` `offloading` [SuperOffload: Unleashing the Power of Large-Scale LLM Training on Superchips](http://arxiv.org/abs/2509.21271v1)
  > **TL;DR**: How to optimize large-scale LLM training on Superchips using offloading? SuperOffload introduces Superchip-aware techniques like adaptive weight offloading and CPU-optimized Adam, achieving 2.5x higher throughput and enabling 25B model training on a single GH200.
* `training` `networking` [Go With The Flow: Churn-Tolerant Decentralized Training of Large Language Models](http://arxiv.org/abs/2509.21221v1)
  > **TL;DR**: Proposes GWTF, a decentralized framework for LLM training tolerant to node churn and network instability. Uses a novel flow-based routing algorithm to optimize microbatch scheduling across heterogeneous clients. Reduces training time by up to 45% under high churn.
* `RL` `serving` [RollPacker: Mitigating Long-Tail Rollouts for Fast, Synchronous RL Post-Training](http://arxiv.org/abs/2509.21009v1)
  > **TL;DR**: Addresses GPU underutilization in synchronous RL post-training caused by long-tail response delays. Introduces tail batching to schedule long responses separately, enabling balanced workloads across training stages. Achieves up to 2.56x faster training time on 128 H800 GPUs.
* `serving` [PARS: Low-Latency LLM Serving via Pairwise Learning-to-Rank](http://arxiv.org/abs/2510.03243v1)
  > **TL;DR**: How to reduce LLM serving latency caused by Head-of-Line blocking? PARS uses pairwise learning-to-rank to predict optimal task ordering by response length, integrated into vLLM. Achieves up to 35% lower average latency without sacrificing throughput.
* `training` `serving` [Kant: An Efficient Unified Scheduling System for Large-Scale AI Clusters](http://arxiv.org/abs/2510.01256v1)
  > **TL;DR**: Designs Kant, a unified scheduler for co-scheduling LLM training and inference in large AI clusters. Uses Backfill and E-Binpack to improve GPU utilization and reduce fragmentation. Achieves up to 30% higher GPU Allocation Ratio (GAR) compared to baseline schedulers.
* `serving` `hardware` `offline` [Energy Use of AI Inference: Efficiency Pathways and Test-Time Compute](http://arxiv.org/abs/2509.20241v1)
  > **TL;DR**: Estimates energy use per LLM inference query at scale, accounting for real-world GPU utilization and PUE. Proposes a bottom-up methodology to quantify efficiency gains at model, platform, and hardware levels, achieving up to 20x reduction in energy per query for 1B queries/day.
* `training` `offloading` [BurstEngine: an Efficient Distributed Framework for Training Transformers on Extremely Long Sequences of over 1M Tokens](http://arxiv.org/abs/2509.19836v1)
  > **TL;DR**: Designs BurstEngine to efficiently train LLMs on sequences >1M tokens by introducing topology-aware BurstAttention, selective checkpointing, and fused loss computation, achieving 1.2× speedup and reduced memory overhead compared to state-of-the-art methods.
* `serving` `offloading` [Gyges: Dynamic Cross-Instance Parallelism Transformation for Efficient LLM Inference](http://arxiv.org/abs/2509.19729v1)
  > **TL;DR**: Addresses dynamic context length variance in LLM serving by adaptively transforming parallelism strategies across instances. Proposes a header-centric KV cache layout, weight padding, and transformation-aware scheduler, achieving up to 6.57× higher throughput than state-of-the-art systems.
* `RAG` [On The Reproducibility Limitations of RAG Systems](http://arxiv.org/abs/2509.18869v1)
  > **TL;DR**: Addresses the reproducibility limitations of RAG systems by introducing ReproRAG, a benchmarking framework that quantifies non-determinism across embedding models, retrieval algorithms, and hardware. Evaluates trade-offs using metrics like Exact Match Rate and Jaccard Similarity.
* `MoE` `serving` [Expert-as-a-Service: Towards Efficient, Scalable, and Robust Large-scale MoE Serving](http://arxiv.org/abs/2509.17863v1)
  > **TL;DR**: Addresses efficient serving of large-scale MoE models by disaggregating experts into stateless services. Uses peer-to-peer communication for low-overhead routing and dynamic resource scaling. Achieves 37.5% resource savings with <2% throughput loss under failures.
* `serving` `hardware` [Disaggregated Prefill and Decoding Inference System for Large Language Model Serving on Multi-Vendor GPUs](http://arxiv.org/abs/2509.17542v2)
  > **TL;DR**: Designs a disaggregated LLM inference system using heterogeneous GPUs to separate prefill and decoding stages, enabling cost-efficient deployment. Introduces a heterogeneous-compatible transmission module and joint optimization for parallelism and instance allocation. Achieves 38% higher resource utilization compared to homogeneous setups.
* `agentic` `serving` `RAG` [Asteria: Semantic-Aware Cross-Region Caching for Agentic LLM Tool Access](http://arxiv.org/abs/2509.17360v1)
  > **TL;DR**: Asteria improves agentic LLM performance by introducing semantic-aware cross-region caching for tool access. It uses semantic embeddings and a lightweight LLM judger for precise retrieval, achieving 3.6× higher throughput with 85%+ cache hit rates while maintaining accuracy.
* `serving` `heterogeneous` [Cronus: Efficient LLM inference on Heterogeneous GPU Clusters via Partially Disaggregated Prefill](http://arxiv.org/abs/2509.17357v1)
  > **TL;DR**: Cronus improves LLM inference throughput on heterogeneous GPU clusters by partially disaggregating prefill across low- and high-end GPUs, overlapping stages to balance load. It reduces P99 TTFT and TBT by up to 40% while maintaining high throughput.
* `multi-modal` `offloading` `edge` [MoA-Off: Adaptive Heterogeneous Modality-Aware Offloading with Edge-Cloud Collaboration for Efficient Multimodal LLM Inference](http://arxiv.org/abs/2509.16995v1)
  > **TL;DR**: How to efficiently infer multimodal LLMs on edge devices? MoA-Off proposes a modality-aware offloading framework that dynamically splits computation between edge and cloud based on input complexity, reducing latency by 30% and resource overhead by 30%-65% while preserving accuracy.
* `serving` `offloading` `hardware` [ShadowServe: Interference-Free KV Cache Fetching for Distributed Prefix Caching](http://arxiv.org/abs/2509.16857v1)
  > **TL;DR**: Addresses KV cache fetch interference in distributed prefix caching for LLM serving. Proposes ShadowServe, a SmartNIC-offloaded system with chunked pipelining and minimal-copy memory management. Achieves up to 2.2x lower TPOT and 1.38x lower TTFT in low-bandwidth scenarios.
* `serving` [Shift Parallelism: Low-Latency, High-Throughput LLM Inference for Dynamic Workloads](http://arxiv.org/abs/2509.16495v1)
  > **TL;DR**: Addresses the latency-throughput tradeoff in LLM serving by introducing Shift Parallelism, which dynamically switches between tensor and sequence parallelism to leverage KV cache invariance. Achieves 1.51× lower latency in interactive workloads and 50% higher throughput in batch workloads than tensor parallelism alone.
* `training` [Robust LLM Training Infrastructure at ByteDance](http://arxiv.org/abs/2509.16293v2)
  > **TL;DR**: How to ensure stable large-scale LLM training amid frequent failures? ByteRobust introduces data-driven fault detection and recovery tailored to LLM parallelism, achieving 97% effective training time ratio (ETTR) over 9,600 GPUs.
* `RL` `training` [RLinf: Flexible and Efficient Large-scale Reinforcement Learning via Macro-to-Micro Flow Transformation](http://arxiv.org/abs/2509.15965v1)
  > **TL;DR**: Addresses low hardware utilization in RL training by introducing M2Flow, a macro-to-micro flow transformation that optimizes workflow execution via context switching and elastic pipelining. Achieves 1.1x–2.13x speedup in end-to-end training throughput.
* `networking` `training` [Efficient Pre-Training of LLMs via Topology-Aware Communication Alignment on More Than 9600 GPUs](http://arxiv.org/abs/2509.15940v1)
  > **TL;DR**: Addresses communication inefficiencies in large-scale LLM training by aligning communication patterns with data center topology. Proposes Arnold, a scheduling system that reduces communication spread and improves end-to-end training throughput by 10.6% on 9600+ GPUs.
* `hardware` `networking` [PCCL: Photonic circuit-switched collective communication for distributed ML](http://arxiv.org/abs/2509.15450v1)
  > **TL;DR**: Addresses communication bottlenecks in distributed ML training by reconfiguring photonic networks to eliminate congestion. Proposes PCCL, a hardware-agnostic system that creates direct circuits for collective operations, achieving up to 3X faster communication and 1.3X end-to-end training speedup.
* `RAG` `agentic` [LLM Agents for Interactive Workflow Provenance: Reference Architecture and Evaluation Methodology](http://arxiv.org/abs/2509.13978v2)
  > **TL;DR**: Explores using LLM agents to interpret and query scientific workflow provenance via natural language. Combines metadata-driven design and RAG to translate prompts into structured queries, achieving high accuracy on real-world chemistry workflows.
* `serving` `kernel` `hardware` [FLAME: A Serving System Optimized for Large-Scale Generative Recommendation with Efficiency](http://arxiv.org/abs/2509.22681v1)
  > **TL;DR**: Designs a production-grade serving system for large-scale generative recommendation models by decoupling pre-processing and computation, optimizing memory with PDA, and accelerating inference via TensorRT-based fused kernels. Achieves up to 6.3x throughput gain and 2.3x latency reduction.
* `diffusion` `hardware` [AERIS: Argonne Earth Systems Model for Reliable and Skillful Predictions](http://arxiv.org/abs/2509.13523v1)
  > **TL;DR**: Designs AERIS, a billion-parameter Swin diffusion transformer for high-resolution weather prediction, using SWiPe to enable efficient window, sequence, and pipeline parallelism; achieves 10.21 ExaFLOPS on Aurora with 95.5% weak scaling efficiency.
* `serving` `offloading` [Scaling Up Throughput-oriented LLM Inference Applications on Heterogeneous Opportunistic GPU Clusters with Pervasive Context Management](http://arxiv.org/abs/2509.13201v1)
  > **TL;DR**: Addresses how to improve throughput of non-latency-sensitive LLM inference on opportunistic GPU clusters. Introduces pervasive context management to reuse computational context across dynamic resources, enabling 98.1% reduction in execution time.
* `agentic` `serving` `offloading` [Toward Systems Foundations for Agentic Exploration](http://arxiv.org/abs/2510.05556v1)
  > **TL;DR**: Addresses the lack of efficient system support for LLM agentic exploration. Proposes fundamental challenges in fork semantics, side-effect handling, and microsecond-level native forking. Achieves scalable branching with minimal overhead in multi-agent deployments.
* `agentic` `serving` `offloading` [Nova: Real-Time Agentic Vision-Language Model Serving with Adaptive Cross-Stage Parallelization](http://arxiv.org/abs/2509.21301v1)
  > **TL;DR**: Nova enables efficient real-time serving of agentic vision-language models by adaptively partitioning GPU resources across vision, prefill, and decode stages, plus lightweight vision encoder offloading. It achieves up to 23.3% lower max latency while maintaining high throughput.

### 2025-09-15

* [Characterizing the Efficiency of Distributed Training: A Power, Performance, and Thermal Perspective](https://arxiv.org/abs/2509.10371)
* [Ordered Consensus with Equal Opportunity](https://arxiv.org/abs/2509.09868)
* [The (R)evolution of Scientific Workflows in the Agentic AI Era: Towards Autonomous Science](https://arxiv.org/abs/2509.09915)
* [DBOS Network Sensing: A Web Services Approach to Collaborative Awareness](https://arxiv.org/abs/2509.09898)
* [XBOF: A Cost-Efficient CXL JBOF with Inter-SSD Compute Resource Sharing](https://arxiv.org/abs/2509.10251)
* [DBOS Network Sensing: A Web Services Approach to Collaborative Awareness](https://arxiv.org/abs/2509.09898)


### 2025-09-12

* [TrEnv: Transparently Share Serverless Execution Environments Across Different Functions and Nodes](https://arxiv.org/abs/2509.09525)
* [Weaker Assumptions for Asymmetric Trust](https://arxiv.org/abs/2509.09493)
* [Barycentric Coded Distributed Computing with Flexible Recovery Threshold for Collaborative Mobile Edge Computing](https://arxiv.org/abs/2509.09435)
* [WebAssembly and Unikernels: A Comparative Study for Serverless at the Edge](https://arxiv.org/abs/2509.09400)
* [Coherence-Aware Task Graph Modeling for Realistic Application](https://arxiv.org/abs/2509.09094)
* [Optimizing the Variant Calling Pipeline Execution on Human Genomes Using GPU-Enabled Machines](https://arxiv.org/abs/2509.09058)
* [A Comparative Analysis of Identifier Schemes: UUIDv4, UUIDv7, and ULID for Distributed Systems](https://arxiv.org/abs/2509.08969)
* [Towards A High-Performance Quantum Data Center Network Architecture](https://arxiv.org/abs/2509.09653)
* [HARD: A Performance Portable Radiation Hydrodynamics Code based on FleCSI Framework](https://arxiv.org/abs/2509.08971)
* [μFork: Supporting POSIX fork Within a Single-Address-Space OS](https://arxiv.org/abs/2509.09439)
* [TrEnv: Transparently Share Serverless Execution Environments Across Different Functions and Nodes](https://arxiv.org/abs/2509.09525)


### 2025-09-11

* [Reconfigurable Holographic Surfaces and Near Field Communication for Non-Terrestrial Networks: Potential and Challenges](https://arxiv.org/abs/2509.08770)
* [A 410GFLOP/s, 64 RISC-V Cores, 204.8GBps Shared-Memory Cluster in 12nm FinFET with Systolic Execution Support for Efficient B5G/6G AI-Enhanced O-RAN](https://arxiv.org/abs/2509.08608)
* [An HPC Benchmark Survey and Taxonomy for Characterization](https://arxiv.org/abs/2509.08347)
* [Hetis: Serving LLMs in Heterogeneous GPU Clusters with Fine-grained and Dynamic Parallelism](https://arxiv.org/abs/2509.08309)
* [Design and Implementation of Code Completion System Based on LLM and CodeBERT Hybrid Subsystem](https://arxiv.org/abs/2509.08215)
* [Aurora: Architecting Argonne's First Exascale Supercomputer for Accelerated Scientific Discovery](https://arxiv.org/abs/2509.08207)
* [Towards Scalable Proteomics: Opportunistic SMC Samplers on HTCondor](https://arxiv.org/abs/2509.08020)


### 2025-09-10

* [Scaling atomic ordering in shared memory](https://arxiv.org/abs/2509.07781)
* [AgentX: Towards Orchestrating Robust Agentic Workflow Patterns with FaaS-hosted MCP Services](https://arxiv.org/abs/2509.07595)
* [Navigating Energy Doldrums: Modeling the Impact of Energy Price Volatility on HPC Cost of Ownership](https://arxiv.org/abs/2509.07567)
* [Astra: A Multi-Agent System for GPU Kernel Performance Optimization](https://arxiv.org/abs/2509.07506)
* [DREAMS: Decentralized Resource Allocation and Service Management across the Compute Continuum Using Service Affinity](https://arxiv.org/abs/2509.07497)
* [Dependency-Aware Execution Mechanism in Hyperledger Fabric Architecture](https://arxiv.org/abs/2509.07425)
* [DuoServe-MoE: Dual-Phase Expert Prefetch and Cache Scheduling for Efficient MoE LLM Inference](https://arxiv.org/abs/2509.07379)
* [Optimizing Task Scheduling in Fog Computing with Deadline Awareness](https://arxiv.org/abs/2509.07378)
* [A Study on Messaging Trade-offs in Data Streaming for Scientific Workflows](https://arxiv.org/abs/2509.07199)
* [Bodega: Serving Linearizable Reads Locally from Anywhere at Anytime via Roster Leases](https://arxiv.org/abs/2509.07158)
* [Crossword: Adaptive Consensus for Dynamic Data-Heavy Workloads](https://arxiv.org/abs/2509.07157)
* [MoE-Compression: How the Compression Error of Experts Affects the Inference Accuracy of MoE Model?](https://arxiv.org/abs/2509.07727)
* [HYLU: Hybrid Parallel Sparse LU Factorization](https://arxiv.org/abs/2509.07690)
* [veScale: Consistent and Efficient Tensor Programming with Eager-Mode SPMD](https://arxiv.org/abs/2509.07003)


### 2025-09-09

* [IM-PIR: In-Memory Private Information Retrieval](https://arxiv.org/abs/2509.06514)
* [MaaSO: SLO-aware Orchestration of Heterogeneous Model Instances for MaaS](https://arxiv.org/abs/2509.06362)
* [FineServe: Precision-Aware KV Slab and Two-Level Scheduling for Heterogeneous Precision LLM Serving](https://arxiv.org/abs/2509.06261)
* [20 Years in Life of a Smart Building: A retrospective](https://arxiv.org/abs/2509.06229)
* [Gathering in Non-Vertex-Transitive Graphs Under Round Robin](https://arxiv.org/abs/2509.06064)
* [DISTRIBUTEDANN: Efficient Scaling of a Single DISKANN Graph Across Thousands of Computers](https://arxiv.org/abs/2509.06046)
* [A Simple and Robust Protocol for Distributed Counting](https://arxiv.org/abs/2509.05870)
* [Multi-IaC-Eval: Benchmarking Cloud Infrastructure as Code Across Multiple Formats](https://arxiv.org/abs/2509.05303)
* [Distributed Automatic Generation Control subject to Ramp-Rate-Limits: Anytime Feasibility and Uniform Network-Connectivity](https://arxiv.org/abs/2509.06588)
* [Tackling Device Data Distribution Real-time Shift via Prototype-based Parameter Editing](https://arxiv.org/abs/2509.06552)
* [Several Performance Bounds on Decentralized Online Optimization are Highly Conservative and Potentially Misleading](https://arxiv.org/abs/2509.06466)
* [Social Dynamics of DAOs: Power, Onboarding, and Inclusivity](https://arxiv.org/abs/2509.06163)
* [Introduction to Number Theoretic Transform](https://arxiv.org/abs/2509.05884)
* [Tiga: Accelerating Geo-Distributed Transactions with Synchronized Clocks [Technical Report]](https://arxiv.org/abs/2509.05759)
* [Distributed Deep Learning using Stochastic Gradient Staleness](https://arxiv.org/abs/2509.05679)
* [Workflow for High-Fidelity Dynamic Analysis of Structures with Pile Foundation](https://arxiv.org/abs/2509.05675)
* [Efficient Fault Localization in a Cloud Stack Using End-to-End Application Service Topology](https://arxiv.org/abs/2509.05511)
* [MambaLite-Micro: Memory-Optimized Mamba Inference on MCUs](https://arxiv.org/abs/2509.05488)


### 2025-09-08

* [Scaling Performance of Large Language Model Pretraining](https://arxiv.org/abs/2509.05258)
* [Dynamic reconfiguration for malleable applications using RMA](https://arxiv.org/abs/2509.05248)
* [Toward Distributed 3D Gaussian Splatting for High-Resolution Isosurface Visualization](https://arxiv.org/abs/2509.05216)
* [VoltanaLLM: Feedback-Driven Frequency Control and State-Space Routing for Energy-Efficient LLM Serving](https://arxiv.org/abs/2509.04827)
* [STADI: Fine-Grained Step-Patch Diffusion Parallelism for Heterogeneous GPUs](https://arxiv.org/abs/2509.04719)


### 2025-09-05

* [On the impact of unlimited computational power in OBLOT: consequences for synchronous robots on graphs](https://arxiv.org/abs/2509.04383)
* [Trustworthy Second-hand Marketplace for Built Environment](https://arxiv.org/abs/2509.04085)
* [LowDiff: Efficient Frequent Checkpointing via Low-Cost Differential for High-Performance Distributed Training Systems](https://arxiv.org/abs/2509.04084)
* [Counterfactual simulations for large scale systems with burnout variables](https://arxiv.org/abs/2509.04038)
* [Gathering of asynchronous robots on circle with limited visibility using finite communication](https://arxiv.org/abs/2509.04004)
* [Distributed Download from an External Data Source in Asynchronous Faulty Settings](https://arxiv.org/abs/2509.03755)
* [Combining Performance and Productivity: Accelerating the Network Sensing Graph Challenge with GPUs and Commodity Data Science Software](https://arxiv.org/abs/2509.03653)
* [Massively-Parallel Implementation of Inextensible Elastic Rods Using Inter-block GPU Synchronization](https://arxiv.org/abs/2509.04277)
* [Cloud-Assisted Remote Control for Aerial Robots: From Theory to Proof-of-Concept Implementation](https://arxiv.org/abs/2509.04095)
* [Prob-GParareal: A Probabilistic Numerical Parallel-in-Time Solver for Differential Equations](https://arxiv.org/abs/2509.03945)
* [Towards Deterministic Sub-0.5 us Response on Linux through Interrupt Isolation](https://arxiv.org/abs/2509.03855)


### 2025-09-04

* [CloudFormer: An Attention-based Performance Prediction for Public Clouds with Unknown Workload](https://arxiv.org/abs/2509.03394)
* [Efficient and Secure Sleepy Model for BFT Consensus](https://arxiv.org/abs/2509.03145)
* [The High Cost of Keeping Warm: Characterizing Overhead in Serverless Autoscaling Policies](https://arxiv.org/abs/2509.03104)
* [FlashRecovery: Fast and Low-Cost Recovery from Failures for Large-Scale Training of LLMs](https://arxiv.org/abs/2509.03047)
* [Mycroft: Tracing Dependencies in Collective Communication Towards Reliable LLM Training](https://arxiv.org/abs/2509.03018)
* [A Novel IaaS Tax Model as Leverage Towards Green Cloud Computing](https://arxiv.org/abs/2509.02767)
* [DPQuant: Efficient and Differentially-Private Model Training via Dynamic Quantization Scheduling](https://arxiv.org/abs/2509.03472)
* [A description of the radio astronomy data processing tool DDF Pipeline](https://arxiv.org/abs/2509.03075)
* [Treasure Hunt in Anonymous Graphs with Quantum Pebbles by Oblivious Agents](https://arxiv.org/abs/2509.02909)
* [\textit{In Silico} Benchmarking of Detectable Byzantine Agreement in Noisy Quantum Networks](https://arxiv.org/abs/2509.02629)
* [On the Optimization of Methods for Establishing Well-Connected Communities](https://arxiv.org/abs/2509.02590)
* [Safe Sharing of Fast Kernel-Bypass I/O Among Nontrusting Applications](https://arxiv.org/abs/2509.02899)


### 2025-09-03

* [Energy-Efficient Split Learning for Resource-Constrained Environments: A Smart Farming Solution](https://arxiv.org/abs/2509.02549)
* [MLP-Offload: Multi-Level, Multi-Path Offloading for LLM Pre-training to Break the GPU Memory Wall](https://arxiv.org/abs/2509.02480)
* [Safe Memory Reclamation Techniques](https://arxiv.org/abs/2509.02457)
* [KubeIntellect: A Modular LLM-Orchestrated Agent Framework for End-to-End Kubernetes Management](https://arxiv.org/abs/2509.02449)
* [An Efficient and Adaptive Watermark Detection System with Tile-based Error Correction](https://arxiv.org/abs/2509.02447)
* [Efficient Pyramidal Analysis of Gigapixel Images on a Decentralized Modest Computer Cluster](https://arxiv.org/abs/2509.02440)
* [A Continuous Energy Ising Machine Leveraging Difference-of-Convex Programming](https://arxiv.org/abs/2509.01928)
* [Optimal Parallel Scheduling under Concave Speedup Functions](https://arxiv.org/abs/2509.01811)
* [STZ: A High Quality and High Speed Streaming Lossy Compression Framework for Scientific Data](https://arxiv.org/abs/2509.01626)
* [HiCR, an Abstract Model for Distributed Heterogeneous Programming](https://arxiv.org/abs/2509.01425)
* [LiquidGEMM: Hardware-Efficient W4A8 GEMM Kernel for High-Performance LLM Serving](https://arxiv.org/abs/2509.01229)
* [LobRA: Multi-tenant Fine-tuning over Heterogeneous Data](https://arxiv.org/abs/2509.01193)
* [DSDE: Dynamic Speculative Decoding with KLD Stability for Real-World Serving](https://arxiv.org/abs/2509.01083)
* [Parallelizing Drug Discovery: HPC Pipelines for Alzheimer's Molecular Docking and Simulation](https://arxiv.org/abs/2509.00937)
* [Accelerating Latency-Critical Applications with AI-Powered Semi-Automatic Fine-Grained Parallelization on SMT Processors](https://arxiv.org/abs/2509.00883)
* [HADIS: Hybrid Adaptive Diffusion Model Serving for Efficient Text-to-Image Generation](https://arxiv.org/abs/2509.00642)
* [KVComp: A High-Performance, LLM-Aware, Lossy Compression Framework for KV Cache](https://arxiv.org/abs/2509.00579)
* [HydroGAT: Distributed Heterogeneous Graph Attention Transformer for Spatiotemporal Flood Prediction](https://arxiv.org/abs/2509.02481)
* [Online Identification of IT Systems through Active Causal Learning](https://arxiv.org/abs/2509.02130)
* [Batch Query Processing and Optimization for Agentic Workflows](https://arxiv.org/abs/2509.02121)
* [OASIS: Object-based Analytics Storage for Intelligent SQL Query Offloading in Scientific Tabular Workloads](https://arxiv.org/abs/2509.01966)
* [AdaptCache: KV Cache Native Storage Hierarchy for Low-Delay and High-Quality Language Model Serving](https://arxiv.org/abs/2509.00105)
* [Towards Agentic OS: An LLM Agent Framework for Linux Schedulers](https://arxiv.org/abs/2509.01245)


### 2025-09-01

* [Accelerating Mixture-of-Experts Inference by Hiding Offloading Latency with Speculative Decoding](https://arxiv.org/abs/2508.21706)
* [Odyssey: Adaptive Policy Selection for Resilient Distributed Training](https://arxiv.org/abs/2508.21613)
* [Unpacking Maximum Extractable Value on Polygon: A Study on Atomic Arbitrage](https://arxiv.org/abs/2508.21473)
* [Addressing Reproducibility Challenges in HPC with Continuous Integration](https://arxiv.org/abs/2508.21289)
* [Fast and Scalable Mixed Precision Euclidean Distance Calculations Using GPU Tensor Cores](https://arxiv.org/abs/2508.21230)
* [An Optimistic Gradient Tracking Method for Distributed Minimax Optimization](https://arxiv.org/abs/2508.21431)


### 2025-08-29

* [Collaborative Evolution of Intelligent Agents in Large-Scale Microservice Systems](https://arxiv.org/abs/2508.20508)
* [pdGRASS: A Fast Parallel Density-Aware Algorithm for Graph Spectral Sparsification](https://arxiv.org/abs/2508.20403)
* [CoFormer: Collaborating with Heterogeneous Edge Devices for Scalable Transformer Inference](https://arxiv.org/abs/2508.20375)
* [Predictable LLM Serving on GPU Clusters](https://arxiv.org/abs/2508.20274)
* [SwizzlePerf: Hardware-Aware LLMs for GPU Kernel Performance Optimization](https://arxiv.org/abs/2508.20258)
* [SpeedMalloc: Improving Multi-threaded Applications via a Lightweight Core for Memory Allocation](https://arxiv.org/abs/2508.20253)
* [A Hybrid Stochastic Gradient Tracking Method for Distributed Online Optimization Over Time-Varying Directed Networks](https://arxiv.org/abs/2508.20645)
* [High performance visualization for Astronomy and Cosmology: the VisIVO's pathway toward Exascale systems](https://arxiv.org/abs/2508.20603)
* [Poison Once, Refuse Forever: Weaponizing Alignment for Injecting Bias in LLMs](https://arxiv.org/abs/2508.20333)


### 2025-08-28

* [HPC Digital Twins for Evaluating Scheduling Policies, Incentive Structures and their Impact on Power and Cooling](https://arxiv.org/abs/2508.20016)
* [Separation of Three or More Autonomous Mobile Models under Hierarchical Schedulers](https://arxiv.org/abs/2508.19805)
* [Beyond the Bermuda Triangle of Contention: IOMMU Interference in Mixed Criticality Systems](https://arxiv.org/abs/2508.19670)
* [Taming the Chaos: Coordinated Autoscaling for Heterogeneous and Disaggregated LLM Inference](https://arxiv.org/abs/2508.19559)
* [Formal Modeling and Verification of the Algorand Consensus Protocol in CADP](https://arxiv.org/abs/2508.19452)
* [HAP: Hybrid Adaptive Parallelism for Efficient Mixture-of-Experts Inference](https://arxiv.org/abs/2508.19373)
* [New Tools, Programming Models, and System Support for Processing-in-Memory Architectures](https://arxiv.org/abs/2508.19868)
* [Aegis: Taxonomy and Optimizations for Overcoming Agent-Environment Failures in LLM Agents](https://arxiv.org/abs/2508.19504)


### 2025-08-27

* [Ab-initio Quantum Transport with the GW Approximation, 42,240 Atoms, and Sustained Exascale Performance](https://arxiv.org/abs/2508.19138)
* [CARMA: Collocation-Aware Resource Manager with GPU Memory Estimator](https://arxiv.org/abs/2508.19073)
* [Deep Learning-Enabled Supercritical Flame Simulation at Detailed Chemistry and Real-Fluid Accuracy Towards Trillion-Cell Scale](https://arxiv.org/abs/2508.18969)
* [SIREN: Software Identification and Recognition in HPC Systems](https://arxiv.org/abs/2508.18950)
* [ClusterFusion: Expanding Operator Fusion Scope for LLM Inference via Cluster-Level Collective Primitive](https://arxiv.org/abs/2508.18850)
* [Examining MPI and its Extensions for Asynchronous Multithreaded Communication](https://arxiv.org/abs/2508.18667)
* [Strata: Hierarchical Context Caching for Long Context Language Model Serving](https://arxiv.org/abs/2508.18572)
* [Managing Multi Instance GPUs for High Throughput and Energy Savings](https://arxiv.org/abs/2508.18556)
* [Experiences with Model Context Protocol Servers for Science and High Performance Computing](https://arxiv.org/abs/2508.18489)
* [Architecting Distributed Quantum Computers: Design Insights from Resource Estimation](https://arxiv.org/abs/2508.19160)
* [History Rhymes: Accelerating LLM Reinforcement Learning with RhymeRL](https://arxiv.org/abs/2508.18588)
* [DualSparse-MoE: Coordinating Tensor/Neuron-Level Sparsity with Expert Partition and Reconstruction](https://arxiv.org/abs/2508.18376)


### 2025-08-26

* [Flash Sparse Attention: An Alternative Efficient Implementation of Native Sparse Attention Kernel](https://arxiv.org/abs/2508.18224)
* [Practical GPU Choices for Earth Observation: ResNet-50 Training Throughput on Integrated, Laptop, and Cloud Accelerators](https://arxiv.org/abs/2508.18206)
* [Wait-free Replicated Data Types and Fair Reconciliation](https://arxiv.org/abs/2508.18193)
* [Scalable Engine and the Performance of Different LLM Models in a SLURM based HPC architecture](https://arxiv.org/abs/2508.17814)
* [ExpertWeave: Efficiently Serving Expert-Specialized Fine-Tuned Adapters at Scale](https://arxiv.org/abs/2508.17624)
* [Zen-Attention: A Compiler Framework for Dynamic Attention Folding on AMD NPUs](https://arxiv.org/abs/2508.17593)
* [Easy Acceleration with Distributed Arrays](https://arxiv.org/abs/2508.17493)
* [Bine Trees: Enhancing Collective Operations by Optimizing Communication Locality](https://arxiv.org/abs/2508.17311)
* [TokenLake: A Unified Segment-level Prefix Cache Pool for Fine-grained Elastic Long-Context LLM Serving](https://arxiv.org/abs/2508.17219)
* [PICO: Performance Insights for Collective Operations](https://arxiv.org/abs/2508.16809)
* [Neuromorphic Simulation of Drosophila Melanogaster Brain Connectome on Loihi 2](https://arxiv.org/abs/2508.16792)
* [Equinox: Holistic Fair Scheduling in Serving Large Language Models](https://arxiv.org/abs/2508.16646)
* [GPU Acceleration for Faster Evolutionary Spatial Cyclic Game Systems](https://arxiv.org/abs/2508.16639)
* [Performance measurements of modern Fortran MPI applications with Score-P](https://arxiv.org/abs/2508.16592)
* [Views: A Hardware-friendly Graph Database Model For Storing Semantic Information](https://arxiv.org/abs/2508.18123)
* [Systematic Characterization of LLM Quantization: A Performance, Energy, and Quality Perspective](https://arxiv.org/abs/2508.16712)
* [GPT-OSS-20B: A Comprehensive Deployment-Centric Analysis of OpenAI's Open-Weight Mixture of Experts Model](https://arxiv.org/abs/2508.16700)
* [Scalable Hybrid quantum Monte Carlo simulation of U(1) gauge field coupled to fermions on GPU](https://arxiv.org/abs/2508.16298)
* [Iridescent: A Framework Enabling Online System Implementation Specialization](https://arxiv.org/abs/2508.16690)
* [Puzzle: Scheduling Multiple Deep Learning Models on Mobile Device with Heterogeneous Processors](https://arxiv.org/abs/2508.17764)


### 2025-08-25

* [Generalizing Brooks' theorem via Partial Coloring is Hard Classically and Locally](https://arxiv.org/abs/2508.16308)
* [HyperFlexis: Joint Design of Algorithms and Systems for Multi-SLO Serving and Fast Scaling](https://arxiv.org/abs/2508.15919)
* [On the Duality of Task and Actor Programming Models](https://arxiv.org/abs/2508.16522)
* [Hybrid Classical-Quantum Supercomputing: A demonstration of a multi-user, multi-QPU and multi-GPU environment](https://arxiv.org/abs/2508.16297)
* [Self-Healing Network of Interconnected Edge Devices Empowered by Infrastructure-as-Code and LoRa Communication](https://arxiv.org/abs/2508.16268)
* [Towards Integrated Energy-Communication-Transportation Hub: A Base-Station-Centric Design in 5G and Beyond](https://arxiv.org/abs/2508.15833)
* [CXLAimPod: CXL Memory is all you need in AI era](https://arxiv.org/abs/2508.15980)


### 2025-08-22

* [CausalMesh: A Formally Verified Causal Cache for Stateful Serverless Computing](https://arxiv.org/abs/2508.15647)
* [Efficient Mixed-Precision Large Language Model Inference with TurboMind](https://arxiv.org/abs/2508.15601)
* [Lower Bounds for $k$-Set Agreement in Fault-Prone Networks](https://arxiv.org/abs/2508.15562)
* [Universal Dancing by Luminous Robots under Sequential Schedulers](https://arxiv.org/abs/2508.15484)
* [Databelt: A Continuous Data Path for Serverless Workflows in the 3D Compute Continuum](https://arxiv.org/abs/2508.15351)
* [Declarative Data Pipeline for Large Scale ML Services](https://arxiv.org/abs/2508.15105)
* [Mitigating context switching in densely packed Linux clusters with Latency-Aware Group Scheduling](https://arxiv.org/abs/2508.15703)
* [On the Effectiveness of Graph Reordering for Accelerating Approximate Nearest Neighbor Search on GPU](https://arxiv.org/abs/2508.15436)
* [Optimizing Compilation for Distributed Quantum Computing via Clustering and Annealing](https://arxiv.org/abs/2508.15267)
* [Reliable Multi-view 3D Reconstruction for `Just-in-time' Edge Environments](https://arxiv.org/abs/2508.15158)
* [TOAST: Fast and scalable auto-partitioning based on principled static analysis](https://arxiv.org/abs/2508.15010)
* [Scalable FPGA Framework for Real-Time Denoising in High-Throughput Imaging: A DRAM-Optimized Pipeline using High-Level Synthesis](https://arxiv.org/abs/2508.14917)
* [Mitigating context switching in densely packed Linux clusters with Latency-Aware Group Scheduling](https://arxiv.org/abs/2508.15703)


### 2025-08-21

* [The Cost Advantage of Virtual Machine Migrations: Empirical Insights into Amazon's EC2 Marketspace](https://arxiv.org/abs/2508.14883)
* [Leveraging Hardware-Aware Computation in Mixed-Precision Matrix Multiply: A Tile-Centric Approach](https://arxiv.org/abs/2508.14848)
* [MOHAF: A Multi-Objective Hierarchical Auction Framework for Scalable and Fair Resource Allocation in IoT Ecosystems](https://arxiv.org/abs/2508.14830)
* [DAG it off: Latency Prefers No Common Coins](https://arxiv.org/abs/2508.14716)
* [A Systematic Evaluation of the Potential of Carbon-Aware Execution for Scientific Workflows](https://arxiv.org/abs/2508.14625)
* [Boosting Payment Channel Network Liquidity with Topology Optimization and Transaction Selection](https://arxiv.org/abs/2508.14524)
* [Auditable Shared Objects: From Registers to Synchronization Primitives](https://arxiv.org/abs/2508.14506)
* [SSSP-Del: Fully Dynamic Distributed Algorithm for Single-Source Shortest Path](https://arxiv.org/abs/2508.14319)
* [Pure Data Spaces](https://arxiv.org/abs/2508.14271)
* [Time-optimal Asynchronous Minimal Vertex Covering by Myopic Robots](https://arxiv.org/abs/2508.14247)
* [Cooperative SGD with Dynamic Mixing Matrices](https://arxiv.org/abs/2508.14565)
* [Lagrangian Simulation Volume-Based Contour Tree Simplification](https://arxiv.org/abs/2508.14339)
* [Power Stabilization for AI Training Datacenters](https://arxiv.org/abs/2508.14318)
* [A High Performance GPU CountSketch Implementation and Its Application to Multisketching and Least Squares Problems](https://arxiv.org/abs/2508.14209)


### 2025-08-20

* [Is RISC-V ready for High Performance Computing? An evaluation of the Sophon SG2044](https://arxiv.org/abs/2508.13840)
* [Estimating CO$_2$ emissions of distributed applications and platforms with SimGrid/Batsim](https://arxiv.org/abs/2508.13693)
* [LUNDIsim: model meshes for flow simulation and scientific data compression benchmarks](https://arxiv.org/abs/2508.13636)
* [LAMMPS-KOKKOS: Performance Portable Molecular Dynamics Across Exascale Architectures](https://arxiv.org/abs/2508.13523)
* [DDoS Attacks in Cloud Computing: Detection and Prevention](https://arxiv.org/abs/2508.13522)
* [Optimizing Allreduce Operations for Heterogeneous Architectures with Multiple Processes per GPU](https://arxiv.org/abs/2508.13397)
* [OrbitChain: Orchestrating In-orbit Real-time Analytics of Earth Observation Data](https://arxiv.org/abs/2508.13374)
* [Persistent and Partitioned MPI for Stencil Communication](https://arxiv.org/abs/2508.13370)
* [Harnessing the Full Potential of RRAMs through Scalable and Distributed In-Memory Computing with Integrated Error Correction](https://arxiv.org/abs/2508.13298)
* [Analog computation with transcriptional networks](https://arxiv.org/abs/2508.14017)
* [PennyLane-Lightning MPI: A massively scalable quantum circuit simulator based on distributed computing in CPU clusters](https://arxiv.org/abs/2508.13615)
* [X-MoE: Enabling Scalable Training for Emerging Mixture-of-Experts Architectures on HPC Platforms](https://arxiv.org/abs/2508.13337)
* [Sustainable AI Training via Hardware-Software Co-Design on NVIDIA, AMD, and Emerging GPU Architectures](https://arxiv.org/abs/2508.13163)
* [Towards Timing Isolation for Mixed-Criticality Communication in Software-Defined Vehicles](https://arxiv.org/abs/2508.13652)


### 2025-08-19

* [Team Formation and Applications](https://arxiv.org/abs/2508.13084)
* [Congested Clique Counting for Local Gibbs Distributions](https://arxiv.org/abs/2508.13083)
* [WANify: Gauging and Balancing Runtime WAN Bandwidth for Geo-distributed Data Analytics](https://arxiv.org/abs/2508.12961)
* [Accelerating Edge Inference for Distributed MoE Models with Latency-Optimized Expert Placement](https://arxiv.org/abs/2508.12851)
* [Dissecting CPU-GPU Unified Physical Memory on AMD MI300A APUs](https://arxiv.org/abs/2508.12743)
* [DIT: Dimension Reduction View on Optimal NFT Rarity Meters](https://arxiv.org/abs/2508.12671)
* [Proceedings 18th Interaction and Concurrency Experience](https://arxiv.org/abs/2508.12308)
* [Data-driven Trust Bootstrapping for Mobile Edge Computing-based Industrial IoT Services](https://arxiv.org/abs/2508.12560)
* [Attack Graph Generation on HPC Clusters](https://arxiv.org/abs/2508.12161)
* [OS-R1: Agentic Operating System Kernel Tuning with Reinforcement Learning](https://arxiv.org/abs/2508.12551)


### 2025-08-18

* [Efficient GPU-Centered Singular Value Decomposition Using the Divide-and-Conquer Method](https://arxiv.org/abs/2508.11467)
* [Time, Fences and the Ordering of Events in TSO](https://arxiv.org/abs/2508.11415)
* [Space-efficient population protocols for exact majority in general graphs](https://arxiv.org/abs/2508.11384)
* [Inter-APU Communication on AMD MI300A Systems via Infinity Fabric: a Deep Dive](https://arxiv.org/abs/2508.11298)
* [Element and Everything Tokens: Two-Tier Architecture for Mobilizing Alternative Assets](https://arxiv.org/abs/2508.11266)
* [EMLIO: Minimizing I/O Latency and Energy Consumption for Large-Scale AI Training](https://arxiv.org/abs/2508.11035)
* [OpenCXD: An Open Real-Device-Guided Hybrid Evaluation Framework for CXL-SSDs](https://arxiv.org/abs/2508.11477)


### 2025-08-15

* [Minimmit: Fast Finality with Even Faster Blocks](https://arxiv.org/abs/2508.10862)
* [Introducing CQ: A C-like API for Quantum Accelerated HPC](https://arxiv.org/abs/2508.10854)
* [Dalek: An Unconventional and Energy-Aware Heterogeneous Cluster](https://arxiv.org/abs/2508.10481)
* [GPZ: GPU-Accelerated Lossy Compressor for Particle Data](https://arxiv.org/abs/2508.10305)
* [Mixed-Precision Performance Portability of FFT-Based GPU-Accelerated Algorithms for Block-Triangular Toeplitz Matrices](https://arxiv.org/abs/2508.10202)
* [Hard Shell, Reliable Core: Improving Resilience in Replicated Systems with Selective Hybridization](https://arxiv.org/abs/2508.10141)
* [Leveraging OS-Level Primitives for Robotic Action Management](https://arxiv.org/abs/2508.10259)


### 2025-08-14

* [Closing the HPC-Cloud Convergence Gap: Multi-Tenant Slingshot RDMA for Kubernetes](https://arxiv.org/abs/2508.09663)
* [HierMoE: Accelerating MoE Training with Hierarchical Token Deduplication and Expert Swap](https://arxiv.org/abs/2508.09591)
* [Verify Distributed Deep Learning Model Implementation Refinement with Iterative Relation Inference](https://arxiv.org/abs/2508.09505)
* [Distributed Diamond Formation of Sliding Squares](https://arxiv.org/abs/2508.09638)
* [Cluster Topology-Driven Placement of Experts Reduces Network Traffic in MoE Inference](https://arxiv.org/abs/2508.09229)
* [Semantic-Aware LLM Orchestration for Proactive Resource Management in Predictive Digital Twin Vehicular Networks](https://arxiv.org/abs/2508.09149)
* [Holistic Heterogeneous Scheduling for Autonomous Applications using Fine-grained, Multi-XPU Abstraction](https://arxiv.org/abs/2508.09503)
* [A Limits Study of Memory-side Tiering Telemetry](https://arxiv.org/abs/2508.09351)


### 2025-08-13

* [P/D-Device: Disaggregated Large Language Model between Cloud and Devices](https://arxiv.org/abs/2508.09035)
* [A Reinforcement Learning-Driven Task Scheduling Algorithm for Multi-Tenant Distributed Systems](https://arxiv.org/abs/2508.08525)
* [Profiling Concurrent Vision Inference Workloads on NVIDIA Jetson -- Extended](https://arxiv.org/abs/2508.08430)
* [Ultra Ethernet's Design Principles and Architectural Innovations](https://arxiv.org/abs/2508.08906)
* [Scalable Graph Indexing using GPUs for Approximate Nearest Neighbor Search](https://arxiv.org/abs/2508.08744)
* [Two for One, One for All: Deterministic LDC-based Robust Computation in Congested Clique](https://arxiv.org/abs/2508.08740)
* [A Survey on Parallel Text Generation: From Parallel Decoding to Diffusion Language Models](https://arxiv.org/abs/2508.08712)
* [Vector-Centric Machine Learning Systems: A Cross-Stack Approach](https://arxiv.org/abs/2508.08469)
* [Towards Efficient and Practical GPU Multitasking in the Era of LLM](https://arxiv.org/abs/2508.08448)
* [Extremely Scalable Distributed Computation of Contour Trees via Pre-Simplification](https://arxiv.org/abs/2508.08433)
* [XDMA: A Distributed, Extensible DMA Architecture for Layout-Flexible Data Movements in Heterogeneous Multi-Accelerator SoCs](https://arxiv.org/abs/2508.08396)
* [Towards Efficient and Practical GPU Multitasking in the Era of LLM](https://arxiv.org/abs/2508.08448)
* [Ultra Ethernet's Design Principles and Architectural Innovations](https://arxiv.org/abs/2508.08906)
* [Selective KV-Cache Sharing to Mitigate Timing Side-Channels in LLM Inference](https://arxiv.org/abs/2508.08438)


### 2025-08-12

* [On the Operational Resilience of CBDC: Threats and Prospects of Formal Validation for Offline Payments](https://arxiv.org/abs/2508.08064)
* [Performance Evaluation of Brokerless Messaging Libraries](https://arxiv.org/abs/2508.07934)
* [Towards Lock Modularization for Heterogeneous Environments](https://arxiv.org/abs/2508.07756)
* [Over-the-Top Resource Broker System for Split Computing: An Approach to Distribute Cloud Computing Infrastructure](https://arxiv.org/abs/2508.07744)
* [Perpetual exploration in anonymous synchronous networks with a Byzantine black hole](https://arxiv.org/abs/2508.07703)
* [Taming Cold Starts: Proactive Serverless Scheduling with Model Predictive Control](https://arxiv.org/abs/2508.07640)
* [Coordinated Power Management on Heterogeneous Systems](https://arxiv.org/abs/2508.07605)
* [An Experimental Exploration of In-Memory Computing for Multi-Layer Perceptrons](https://arxiv.org/abs/2508.07317)
* [FlashMP: Fast Discrete Transform-Based Solver for Preconditioning Maxwell's Equations on GPUs](https://arxiv.org/abs/2508.07193)
* [The Fused Kernel Library: A C++ API to Develop Highly-Efficient GPU Libraries](https://arxiv.org/abs/2508.07071)
* [Convergence Sans Synchronization](https://arxiv.org/abs/2508.06949)
* [Kairos: Low-latency Multi-Agent Serving with Shared LLMs and Excessive Loads in the Public Cloud](https://arxiv.org/abs/2508.06948)
* [PiKV: KV Cache Management System for Mixture of Experts](https://arxiv.org/abs/2508.06526)
* [Fully-Fluctuating Participation in Sleepy Consensus](https://arxiv.org/abs/2508.08068)
* [GPU-Accelerated Syndrome Decoding for Quantum LDPC Codes below the 63 $μ$s Latency Threshold](https://arxiv.org/abs/2508.07879)
* [Enhancing Privacy in Decentralized Min-Max Optimization: A Differentially Private Approach](https://arxiv.org/abs/2508.07505)
* [Real-Time Analysis of Unstructured Data with Machine Learning on Heterogeneous Architectures](https://arxiv.org/abs/2508.07423)
* [DSperse: A Framework for Targeted Verification in Zero-Knowledge Machine Learning](https://arxiv.org/abs/2508.06972)
* [A Portable Multi-GPU Solver for Collisional Plasmas with Coulombic Interactions](https://arxiv.org/abs/2508.06771)
* [PANAMA: A Network-Aware MARL Framework for Multi-Agent Path Finding in Digital Twin Ecosystems](https://arxiv.org/abs/2508.06767)


### 2025-08-11

* [Performant Unified GPU Kernels for Portable Singular Value Computation Across Hardware and Precision](https://arxiv.org/abs/2508.06339)
* [KV Cache Compression for Inference Efficiency in LLMs: A Review](https://arxiv.org/abs/2508.06297)
* [EC2MoE: Adaptive End-Cloud Pipeline Collaboration Enabling Scalable Mixture-of-Experts Inference](https://arxiv.org/abs/2508.06024)
* [KnapFormer: An Online Load Balancer for Efficient Diffusion Transformers Training](https://arxiv.org/abs/2508.06001)
* [Snowpark: Performant, Secure, User-Friendly Data Engineering and AI/ML Next To Your Data](https://arxiv.org/abs/2508.05904)
* [A Dynamic Approach to Load Balancing in Cloud Infrastructure: Enhancing Energy Efficiency and Resource Utilization](https://arxiv.org/abs/2508.05821)
* [Accelerating Data Chunking in Deduplication Systems using Vector Instructions](https://arxiv.org/abs/2508.05797)
* [Voting-Based Semi-Parallel Proof-of-Work Protocol](https://arxiv.org/abs/2508.06489)


### 2025-08-08

* [Simulating LLM training workloads for heterogeneous compute and network infrastructure](https://arxiv.org/abs/2508.05370)


### 2025-08-07

* [S2M3: Split-and-Share Multi-Modal Models for Distributed Multi-Task Inference on the Edge](https://arxiv.org/abs/2508.04271)


### 2025-08-06

* [Block: Balancing Load in LLM Serving with Context, Knowledge and Predictive Scheduling](https://arxiv.org/abs/2508.03611)
* [Frontier: Simulating the Next Generation of LLM Inference Systems](https://arxiv.org/abs/2508.03148)


### 2025-08-05

* [PUSHtap: PIM-based In-Memory HTAP with Unified Data Storage Format](https://arxiv.org/abs/2508.02309)
* [Prefill-Decode Aggregation or Disaggregation? Unifying Both for Goodput-Optimized LLM Serving](https://arxiv.org/abs/2508.01989)


### 2025-08-04

* [SwarnRaft: Leveraging Consensus for Robust Drone Swarm Coordination in GNSS-Degraded Environments](https://arxiv.org/abs/2508.00622)
* [Adacc: Adaptive Compression and Activation Checkpointing for LLM Memory Management](https://arxiv.org/abs/2508.00806)
* [Quality-of-Service Aware LLM Routing for Edge Computing with Multiple Experts](https://arxiv.org/abs/2508.00234)


### 2025-07-31

* [DSPE: Profit Maximization in Edge-Cloud Storage System using Dynamic Space Partitioning with Erasure Code](https://arxiv.org/abs/2507.22801)
* [Leveraging Caliper and Benchpark to Analyze MPI Communication Patterns: Insights from AMG2023, Kripke, and Laghos](https://arxiv.org/abs/2507.22372)


### 2025-07-30

* [LeMix: Unified Scheduling for LLM Training and Inference on Multi-GPU Systems](https://arxiv.org/abs/2507.21276)
* [Advancing Compositional LLM Reasoning with Structured Task Relations in Interactive Multimodal Communications](https://arxiv.org/abs/2507.21199)


### 2025-07-29

* [MegatronApp: Efficient and Comprehensive Management on Distributed LLM Training](https://arxiv.org/abs/2507.19845)


### 2025-07-28

* [RailX: A Flexible, Scalable, and Low-Cost Network Architecture for Hyper-Scale LLM Training Systems](https://arxiv.org/abs/2507.18889)


### 2025-07-25

* [Cloud Native System for LLM Inference Serving](https://arxiv.org/abs/2507.18007)
* [Unlock the Potential of Fine-grained LLM Serving via Dynamic Module Scaling](https://arxiv.org/abs/2507.18006)
* [Sandwich: Separating Prefill-Decode Compilation for Efficient CPU LLM Serving](https://arxiv.org/abs/2507.18454)


### 2025-07-24

* [BrownoutServe: SLO-Aware Inference Serving under Bursty Workloads for MoE-based LLMs](https://arxiv.org/abs/2507.17133)
* [BucketServe: Bucket-Based Dynamic Batching for Smart and Efficient LLM Inference Serving](https://arxiv.org/abs/2507.17120)


### 2025-07-23

* [Cooling Matters: Benchmarking Large Language Models and Vision-Language Models on Liquid-Cooled Versus Air-Cooled H100 GPU Systems](https://arxiv.org/abs/2507.16781)
* [Collaborative Inference and Learning between Edge SLMs and Cloud LLMs: A Survey of Algorithms, Execution, and Open Challenges](https://arxiv.org/abs/2507.16731)
* [Reducing GPU Memory Fragmentation via Spatio-Temporal Planning for Efficient Large-Scale Model Training](https://arxiv.org/abs/2507.16274)


### 2025-07-22

* [Efficient Routing of Inference Requests across LLM Instances in Cloud-Edge Computing](https://arxiv.org/abs/2507.15553)
* [GALE: Leveraging Heterogeneous Systems for Efficient Unstructured Mesh Data Analysis](https://arxiv.org/abs/2507.15230)
* [Byzantine-Robust Decentralized Coordination of LLM Agents](https://arxiv.org/abs/2507.14928)
* [Characterizing Communication Patterns in Distributed Large Language Model Inference](https://arxiv.org/abs/2507.14392)
* [IDSS, a Novel P2P Relational Data Storage Service](https://arxiv.org/abs/2507.14682)
* [A Sparsity Predicting Approach for Large Language Models via Activation Pattern Clustering](https://arxiv.org/abs/2507.14179)


### 2025-07-21

* [DistFlow: A Fully Distributed RL Framework for Scalable and Efficient LLM Post-Training](https://arxiv.org/abs/2507.13833)
* [Leveraging Multi-Instance GPUs through moldable task scheduling](https://arxiv.org/abs/2507.13601)
* [An End-to-End DNN Inference Framework for the SpiNNaker2 Neuromorphic MPSoC](https://arxiv.org/abs/2507.13736)


### 2025-07-18

* [BootSeer: Analyzing and Mitigating Initialization Bottlenecks in Large-Scale LLM Training](https://arxiv.org/abs/2507.12619)


### 2025-07-17

* [Toward Efficient SpMV in Sparse LLMs via Block Extraction and Compressed Storage](https://arxiv.org/abs/2507.12205)
* [Arctic Inference with Shift Parallelism: Fast and Efficient Open Source Inference System for Enterprise AI](https://arxiv.org/abs/2507.11830)


### 2025-07-16

* [Quantifying the Energy Consumption and Carbon Emissions of LLM Inference via Simulations](https://arxiv.org/abs/2507.11417)
* [MIRAGE: KV Cache Optimization through Parameter Remapping for Multi-tenant LLM Serving](https://arxiv.org/abs/2507.11507)


### 2025-07-15

* [Zorse: Optimizing LLM Training Efficiency on Heterogeneous GPU Clusters](https://arxiv.org/abs/2507.10392)
* [Cross-Timeslot Optimization for Distributed GPU Inference Using Reinforcement Learning](https://arxiv.org/abs/2507.10259)
* [Past-Future Scheduler for LLM Serving under SLA Guarantees](https://arxiv.org/abs/2507.10150)
* [ElasticMM: Efficient Multimodal LLMs Serving with Elastic Multimodal Parallelism](https://arxiv.org/abs/2507.10069)
* [EAT: QoS-Aware Edge-Collaborative AIGC Task Scheduling via Attention-Guided Diffusion Reinforcement Learning](https://arxiv.org/abs/2507.10026)
* [Green-LLM: Optimal Workload Allocation for Environmentally-Aware Distributed Inference](https://arxiv.org/abs/2507.09942)
* [SLIM: A Heterogeneous Accelerator for Edge Inference of Sparse Large Language Model via Adaptive Thresholding](https://arxiv.org/abs/2507.09201)
* [On Evaluating Performance of LLM Inference Serving Systems](https://arxiv.org/abs/2507.09019)


### 2025-07-11

* [KIS-S: A GPU-Aware Kubernetes Inference Simulator with RL-Based Auto-Scaling](https://arxiv.org/abs/2507.07932)
* [KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows](https://arxiv.org/abs/2507.07400)
* [Helix Parallelism: Rethinking Sharding Strategies for Interactive Multi-Million-Token LLM Decoding](https://arxiv.org/abs/2507.07120)
* [Analysing semantic data storage in Distributed Ledger Technologies for Data Spaces](https://arxiv.org/abs/2507.07116)


### 2025-07-10

* [Nexus: Taming Throughput-Latency Tradeoff in LLM Serving via Efficient GPU Sharing](https://arxiv.org/abs/2507.06608)
* [SlimCaching: Edge Caching of Mixture-of-Experts for Distributed Inference](https://arxiv.org/abs/2507.06567)


### 2025-07-08

* [On Fault Tolerance of Data Storage Systems: A Holistic Perspective](https://arxiv.org/abs/2507.03849)
* [Analysis and Optimized CXL-Attached Memory Allocation for Long-Context LLM Fine-Tuning](https://arxiv.org/abs/2507.03305)
* [Symbiosis: Multi-Adapter Inference and Fine-Tuning](https://arxiv.org/abs/2507.03220)
* [ZettaLith: An Architectural Exploration of Extreme-Scale AI Inference Acceleration](https://arxiv.org/abs/2507.02871)
* [Performance Evaluation of General Purpose Large Language Models for Basic Linear Algebra Subprograms Code Generation](https://arxiv.org/abs/2507.04697)


### 2025-07-04

* [FlowSpec: Continuous Pipelined Speculative Decoding for Efficient Distributed LLM Inference](https://arxiv.org/abs/2507.02620)
* [Dissecting the Impact of Mobile DVFS Governors on LLM Inference Performance and Energy Efficiency](https://arxiv.org/abs/2507.02135)


### 2025-07-03

* [Deep Recommender Models Inference: Automatic Asymmetric Data Flow Optimization](https://arxiv.org/abs/2507.01676)
* [EdgeLoRA: An Efficient Multi-Tenant LLM Serving System on Edge Devices](https://arxiv.org/abs/2507.01438)


### 2025-07-02

* [Accelerating Loading WebGraphs in ParaGrapher](https://arxiv.org/abs/2507.00716)
* [DynoStore: A wide-area distribution system for the management of data over heterogeneous storage](https://arxiv.org/abs/2507.00576)
* [LLM-Mesh: Enabling Elastic Sharing for Serverless LLM Inference](https://arxiv.org/abs/2507.00507)
* [Serving LLMs in HPC Clusters: A Comparative Study of Qualcomm Cloud AI 100 Ultra and High-Performance GPUs](https://arxiv.org/abs/2507.00418)
* [Toward Edge General Intelligence with Multiple-Large Language Model (Multi-LLM): Architecture, Trust, and Orchestration](https://arxiv.org/abs/2507.00672)
* [HelixPipe: Efficient Distributed Training of Long Sequence Transformers with Attention Parallel Pipeline Parallelism](https://arxiv.org/abs/2507.00394)


### 2025-07-01

* [Agent.xpu: Efficient Scheduling of Agentic LLM Workloads on Heterogeneous SoC](https://arxiv.org/abs/2506.24045)
* [QPART: Adaptive Model Quantization and Dynamic Workload Balancing for Accuracy-aware Edge Inference](https://arxiv.org/abs/2506.23934)
* [Towards Building Private LLMs: Exploring Multi-Node Expert Parallelism on Apple Silicon for Mixture-of-Experts Large Language Model](https://arxiv.org/abs/2506.23635)


### 2025-06-30

* [MPipeMoE: Memory Efficient MoE for Pre-trained Models with Adaptive Pipeline Parallelism](https://arxiv.org/abs/2506.22175)
* [SiPipe: Bridging the CPU-GPU Utilization Gap for Efficient Pipeline-Parallel LLM Inference](https://arxiv.org/abs/2506.22033)


### 2025-06-27

* [ParEval-Repo: A Benchmark Suite for Evaluating LLMs with Repository-level HPC Translation Tasks](https://arxiv.org/abs/2506.20938)


### 2025-06-26

* [Breaking the Boundaries of Long-Context LLM Inference: Adaptive KV Management on a Single Commodity GPU](https://arxiv.org/abs/2506.20187)
* [MNN-AECS: Energy Optimization for LLM Decoding on Mobile Devices via Adaptive Core Selection](https://arxiv.org/abs/2506.19884)


### 2025-06-25

* [Shelby: Decentralized Storage Designed to Serve](https://arxiv.org/abs/2506.19233)
* [Vertex addition to a ball graph with application to reliability and area coverage in autonomous swarms](https://arxiv.org/abs/2506.19197)
* [Binsparse: A Specification for Cross-Platform Storage of Sparse Matrices and Tensors](https://arxiv.org/abs/2506.19175)


### 2025-06-24

* [Leveraging Cloud-Fog Automation for Autonomous Collision Detection and Classification in Intelligent Unmanned Surface Vehicles](https://arxiv.org/abs/2506.18024)
* [Research on Model Parallelism and Data Parallelism Optimization Methods in Large Language Model-Based Recommendation Systems](https://arxiv.org/abs/2506.17551)
* [Leveraging Large Language Model for Intelligent Log Processing and Autonomous Debugging in Cloud AI Platforms](https://arxiv.org/abs/2506.17900)
* [VeriLocc: End-to-End Cross-Architecture Register Allocation via LLM](https://arxiv.org/abs/2506.17506)


### 2025-06-23

* [TrainVerify: Equivalence-Based Verification for Distributed LLM Training](https://arxiv.org/abs/2506.15961)


### 2025-06-19

* [All is Not Lost: LLM Recovery without Checkpoints](https://arxiv.org/abs/2506.15461)
* [eLLM: Elastic Memory Management Framework for Efficient LLM Serving](https://arxiv.org/abs/2506.15155)
* [Cost-Efficient Serving of LLM Agents via Test-Time Plan Caching](https://arxiv.org/abs/2506.14852)
* [Efficient Serving of LLM Applications with Probabilistic Demand Modeling](https://arxiv.org/abs/2506.14851)


### 2025-06-18

* [Keigo: Co-designing Log-Structured Merge Key-Value Stores with a Non-Volatile, Concurrency-aware Storage Hierarchy (Extended Version)](https://arxiv.org/abs/2506.14630)


### 2025-06-17

* [Serving Large Language Models on Huawei CloudMatrix384](https://arxiv.org/abs/2506.12708)
* [HarMoEny: Efficient Multi-GPU Inference of MoE Models](https://arxiv.org/abs/2506.12417)
* [NaSh: Guardrails for an LLM-Powered Natural Language Shell](https://arxiv.org/abs/2506.13028)
* [Semantic Scheduling for LLM Inference](https://arxiv.org/abs/2506.12204)


### 2025-06-16

* [A retrospective on DISPEED -- Leveraging heterogeneity in a drone swarm for IDS execution](https://arxiv.org/abs/2506.11800)
* [SwiftSpec: Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding](https://arxiv.org/abs/2506.11309)


### 2025-06-13

* [TD-Pipe: Temporally-Disaggregated Pipeline Parallelism Architecture for High-Throughput LLM Inference](https://arxiv.org/abs/2506.10470)
* [HPCTransCompile: An AI Compiler Generated Dataset for High-Performance CUDA Transpilation and LLM Preliminary Exploration](https://arxiv.org/abs/2506.10401)


### 2025-06-12

* [Understanding the Performance and Power of LLM Inferencing on Edge Accelerators](https://arxiv.org/abs/2506.09554)
* [SLED: A Speculative LLM Decoding Framework for Efficient Edge Serving](https://arxiv.org/abs/2506.09397)
* [ScalableHD: Scalable and High-Throughput Hyperdimensional Computing Inference on Multi-Core CPUs](https://arxiv.org/abs/2506.09282)
* [EdgeProfiler: A Fast Profiling Framework for Lightweight LLMs on Edge Using Analytical Model](https://arxiv.org/abs/2506.09061)


### 2025-06-11

* [Recipes for Pre-training LLMs with MXFP8](https://arxiv.org/abs/2506.08027)


### 2025-06-10

* [Addressing tokens dynamic generation, propagation, storage and renewal to secure the GlideinWMS pilot based jobs and system](https://arxiv.org/abs/2506.07379)
* [Cost-Efficient LLM Training with Lifetime-Aware Tensor Offloading via GPUDirect Storage](https://arxiv.org/abs/2506.06472)
* [Towards Efficient Multi-LLM Inference: Characterization and Analysis of LLM Routing and Hierarchical Techniques](https://arxiv.org/abs/2506.06579)


### 2025-06-09

* [Beyond the Buzz: A Pragmatic Take on Inference Disaggregation](https://arxiv.org/abs/2506.05508)


### 2025-06-06

* [FlashDMoE: Fast Distributed MoE in a Single Kernel](https://arxiv.org/abs/2506.04667)
* [SkimROOT: Accelerating LHC Data Filtering with Near-Storage Processing](https://arxiv.org/abs/2506.04507)
* [Knowledge-Guided Attention-Inspired Learning for Task Offloading in Vehicle Edge Computing](https://arxiv.org/abs/2506.04456)
* [Inference economics of language models](https://arxiv.org/abs/2506.04645)


### 2025-06-05

* [Cascadia: A Cascade Serving System for Large Language Models](https://arxiv.org/abs/2506.04203)
* [Crowd-SFT: Crowdsourcing for LLM Alignment](https://arxiv.org/abs/2506.04063)
* [Parallel CPU-GPU Execution for LLM Inference on Constrained GPUs](https://arxiv.org/abs/2506.03296)


### 2025-06-04

* [Adaptive Configuration Selection for Multi-Model Inference Pipelines in Edge Computing](https://arxiv.org/abs/2506.02814)
* [Simplifying Root Cause Analysis in Kubernetes with StateGraph and LLM](https://arxiv.org/abs/2506.02490)
* [D-Rex: Heterogeneity-Aware Reliability Framework and Adaptive Algorithms for Distributed Storage](https://arxiv.org/abs/2506.02026)
* [Evaluating the Efficacy of LLM-Based Reasoning for Multiobjective HPC Job Scheduling](https://arxiv.org/abs/2506.02025)
* [NestedFP: High-Performance, Memory-Efficient Dual-Precision Floating Point Support for LLMs](https://arxiv.org/abs/2506.02024)
* [DistMLIP: A Distributed Inference Platform for Machine Learning Interatomic Potentials](https://arxiv.org/abs/2506.02023)
* [Efficient and Workload-Aware LLM Serving via Runtime Layer Swapping and KV Cache Resizing](https://arxiv.org/abs/2506.02006)


### 2025-06-03

* [Adaptive, Efficient and Fair Resource Allocation in Cloud Datacenters leveraging Weighted A3C Deep Reinforcement Learning](https://arxiv.org/abs/2506.00929)
* [Advancing AI-assisted Hardware Design with Hierarchical Decentralized Training and Personalized Inference-Time Optimization](https://arxiv.org/abs/2506.00002)


### 2025-06-02

* [Distributed Intelligence in the Computing Continuum with Active Inference](https://arxiv.org/abs/2505.24618)
* [SkyLB: A Locality-Aware Cross-Region Load Balancer for LLM Inference](https://arxiv.org/abs/2505.24095)
* [EmbAdvisor: Adaptive Cache Management for Sustainable LLM Serving](https://arxiv.org/abs/2505.23970)


### 2025-05-30

* [Sustainable Carbon-Aware and Water-Efficient LLM Scheduling in Geo-Distributed Cloud Datacenters](https://arxiv.org/abs/2505.23554)
* [MemAscend: System Memory Optimization for SSD-Offloaded LLM Fine-Tuning](https://arxiv.org/abs/2505.23254)
* [Ghidorah: Fast LLM Inference on Edge with Speculative Decoding and Hetero-Core Parallelism](https://arxiv.org/abs/2505.23219)
* [Accelerating AllReduce with a Persistent Straggler](https://arxiv.org/abs/2505.23523)


### 2025-05-29

* [Towards Efficient Key-Value Cache Management for Prefix Prefilling in LLM Inference](https://arxiv.org/abs/2505.21919)

### 2025-05-27

* [DGRAG: Distributed Graph-based Retrieval-Augmented Generation in Edge-Cloud Systems](https://arxiv.org/abs/2505.19847)
* [Win Fast or Lose Slow: Balancing Speed and Accuracy in Latency-Sensitive Decisions of LLMs](https://arxiv.org/abs/2505.19481)

### 2025-05-26

* [H2:Towards Efficient Large-Scale LLM Training on Hyper-Heterogeneous Cluster over 1,000 Chips](https://arxiv.org/abs/2505.17548)
* [Trinity-RFT: A General-Purpose and Unified Framework for Reinforcement Fine-Tuning of Large Language Models](https://arxiv.org/abs/2505.17826)

### 2025-05-23

* [Edge-First Language Model Inference: Models, Metrics, and Tradeoffs](https://arxiv.org/abs/2505.16508)
* [Recursive Offloading for LLM Serving in Multi-tier Networks](https://arxiv.org/abs/2505.16502)

### 2025-05-22

* [Balanced and Elastic End-to-end Training of Dynamic LLMs](https://arxiv.org/abs/2505.14864)


### 2025-05-21

* [ServerlessLoRA: Minimizing Latency and Cost in Serverless Inference for LoRA-Based LLMs](https://arxiv.org/abs/2505.14468)

### 2025-05-20

* [HydraInfer: Hybrid Disaggregated Scheduling for Multimodal Large Language Model Serving](https://arxiv.org/abs/2505.12658)
* [Arrow: Adaptive Scheduling Mechanisms for Disaggregated LLM Inference Architecture](https://arxiv.org/abs/2505.11916)
* [Occult: Optimizing Collaborative Communication across Experts for Accelerated Parallel MoE Training and Inference](https://arxiv.org/abs/2505.13345)

### 2025-05-19

* [TokenWeave: Efficient Compute-Communication Overlap for Distributed LLM Inference](https://arxiv.org/abs/2505.11329)
* [MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production](https://arxiv.org/abs/2505.11432)
* [MoE-CAP: Benchmarking Cost, Accuracy and Performance of Sparse Mixture-of-Experts Systems](https://arxiv.org/abs/2505.11415)


### 2025-05-16

* [ServeGen: Workload Characterization and Generation of Large Language Model Serving in Production](https://arxiv.org/abs/2505.09999)


### 2025-05-15

* [ELIS: Efficient LLM Iterative Scheduling System with Response Length Predictor](https://arxiv.org/abs/2505.09142)

### 2025-05-14

* [Fused3S: Fast Sparse Attention on Tensor Cores](https://arxiv.org/abs/2505.08098)
* [Patchwork: A Unified Framework for RAG Serving](https://arxiv.org/abs/2505.07833)

### 2025-05-13

* [PrefillOnly: An Inference Engine for Prefill-only Workloads in Large Language Model Applications](https://arxiv.org/abs/2505.07203)
* [SneakPeek: Data-Aware Model Selection and Scheduling for Inference Serving on the Edge](https://arxiv.org/abs/2505.06641)
* [Challenging GPU Dominance: When CPUs Outperform for On-Device LLM Inference](https://arxiv.org/abs/2505.06461)
* [SpecRouter: Adaptive Routing for Multi-Level Speculative Decoding in Large Language Models](https://arxiv.org/abs/2505.07680)
* [QoS-Efficient Serving of Multiple Mixture-of-Expert LLMs Using Partial Runtime Reconfiguration](https://arxiv.org/abs/2505.06481)
* [Towards Efficient LLM Storage Reduction via Tensor Deduplication and Delta Compression](https://arxiv.org/abs/2505.06252)


### 2025-05-12

* [Understanding Stragglers in Large Model Training Using What-if Analysis](https://arxiv.org/abs/2505.05713)


### 2025-05-09

* [Walrus: An Efficient Decentralized Storage Network](https://arxiv.org/abs/2505.05370)
* [Exploring Influence Factors on LLM Suitability for No-Code Development of End User IoT Applications](https://arxiv.org/abs/2505.04710)
* [HiPerRAG: High-Performance Retrieval Augmented Generation for Scientific Insights](https://arxiv.org/abs/2505.04846)


### 2025-05-08

* [Prism: Unleashing GPU Sharing for Cost-Efficient Multi-LLM Serving](https://arxiv.org/abs/2505.04021)
* [Rollbaccine : Herd Immunity against Storage Rollback Attacks in TEEs [Technical Report]](https://arxiv.org/abs/2505.04014)
* [Splitwiser: Efficient LM inference with constrained resources](https://arxiv.org/abs/2505.03763)


### 2025-05-06

* [Large Language Model Partitioning for Low-Latency Inference at the Edge](https://arxiv.org/abs/2505.02533)
* [Opt-GPTQ: An Optimized GPTQ Combining Sparse Attention and Quantization Techniques](https://arxiv.org/abs/2505.02351)
* [HAS-GPU: Efficient Hybrid Auto-scaling with Fine-grained GPU Allocation for SLO-aware Serverless Inferences](https://arxiv.org/abs/2505.01968)
* [HSplitLoRA: A Heterogeneous Split Parameter-Efficient Fine-Tuning Framework for Large Language Models](https://arxiv.org/abs/2505.02795)

### 2025-05-05

* [CaGR-RAG: Context-aware Query Grouping for Disk-based Vector Search in RAG Systems](https://arxiv.org/abs/2505.01164)


### 2025-04-30

* [Leveraging Neural Graph Compilers in Machine Learning Research for Edge-Cloud Systems](https://arxiv.org/abs/2504.20198)
* [GenTorrent: Scaling Large Language Model Serving with An Overley Network](https://arxiv.org/abs/2504.20101)
* [Tempo: Application-aware LLM Serving with Mixed SLO Requirements](https://arxiv.org/abs/2504.20068)
* [OSVBench: Benchmarking LLMs on Specification Generation Tasks for Operating System Verification](https://arxiv.org/abs/2504.20964)


### 2025-04-29

* [Bullet: Boosting GPU Utilization for LLM Serving via Dynamic Spatial-Temporal Orchestration](https://arxiv.org/abs/2504.19516)
* [Adaptra: Straggler-Resilient Hybrid-Parallel Training with Pipeline Adaptation](https://arxiv.org/abs/2504.19232)
* [semi-PD: Towards Efficient LLM Serving via Phase-Wise Disaggregated Computation and Unified Storage](https://arxiv.org/abs/2504.19867)
* [Taming the Titans: A Survey of Efficient LLM Inference Serving](https://arxiv.org/abs/2504.19720)


### 2025-04-28

* [EcoServe: Enabling Cost-effective LLM Serving with Proactive Intra- and Inter-Instance Orchestration](https://arxiv.org/abs/2504.18154)


### 2025-04-24

* [Preemption Aware Task Scheduling for Priority and Deadline Constrained DNN Inference Task Offloading in Homogeneous Mobile-Edge Networks](https://arxiv.org/abs/2504.16792)
* [Real-time Bayesian inference at extreme scale: A digital twin for tsunami early warning applied to the Cascadia subduction zone](https://arxiv.org/abs/2504.16344)
* [HPU: High-Bandwidth Processing Unit for Scalable, Cost-effective LLM Inference via GPU Co-processing](https://arxiv.org/abs/2504.16112)

### 2025-04-23

* [SeaLLM: Service-Aware and Latency-Optimized Resource Sharing for Large Language Model Inference](https://arxiv.org/abs/2504.15720)
* [High-Throughput LLM inference on Heterogeneous Clusters](https://arxiv.org/abs/2504.15303)
* [RAGDoll: Efficient Offloading-based Online RAG System on a Single GPU](https://arxiv.org/abs/2504.15302)
* [D$^{2}$MoE: Dual Routing and Dynamic Scheduling for Efficient On-Device MoE-based LLM Serving](https://arxiv.org/abs/2504.15299)
* [Scalability Optimization in Cloud-Based AI Inference Services: Strategies for Real-Time Load Balancing and Automated Scaling](https://arxiv.org/abs/2504.15296)
* [StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation](https://arxiv.org/abs/2504.15930)
* [RAGDoll: Efficient Offloading-based Online RAG System on a Single GPU](https://arxiv.org/abs/2504.15302)

### 2025-04-22

* [SLO-Aware Scheduling for Large Language Model Inferences](https://arxiv.org/abs/2504.14966)
* [gLLM: Global Balanced Pipeline Parallelism System for Distributed LLM Serving with Token Throttling](https://arxiv.org/abs/2504.14775)
* [Joint Optimization of Offloading, Batching and DVFS for Multiuser Co-Inference](https://arxiv.org/abs/2504.14611)
* [MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training with Megatron Core](https://arxiv.org/abs/2504.14960)
* [Optimizing SLO-oriented LLM Serving with PD-Multiplexing](https://arxiv.org/abs/2504.14489)

### 2025-04-18

* [You Don't Need All Attentions: Distributed Dynamic Fine-Tuning for Foundation Models](https://arxiv.org/abs/2504.12471)

### 2025-04-17

* [Characterizing and Optimizing LLM Inference Workloads on CPU-GPU Coupled Architectures](https://arxiv.org/abs/2504.11750)
* [Cost-Efficient LLM Serving in the Cloud: VM Selection with KV Cache Offloading](https://arxiv.org/abs/2504.11816)
* [70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float](https://arxiv.org/abs/2504.11651)

### 2025-04-16

* [Optimizing LLM Inference: Fluid-Guided Online Scheduling with Memory Constraints](https://arxiv.org/abs/2504.11320)

### 2025-04-15

* [Optimal Graph Stretching for Distributed Averaging](https://arxiv.org/abs/2504.10289)
* [Training LLMs on HPC Systems: Best Practices from the OpenGPT-X Project](https://arxiv.org/abs/2504.10013)
* [MoE-Lens: Towards the Hardware Limit of High-Throughput MoE LLM Serving Under Resource Constraints](https://arxiv.org/abs/2504.09345)
* [Lumos: Efficient Performance Modeling and Estimation for Large-scale LLM Training](https://arxiv.org/abs/2504.09307)
* [DynaServe: Unified and Elastic Tandem-Style Execution for Dynamic Disaggregated LLM Serving](https://arxiv.org/abs/2504.09285)
* [SpecEE: Accelerating Large Language Model Inference with Speculative Early Exiting](https://arxiv.org/abs/2504.08850)
* [DARIS: An Oversubscribed Spatio-Temporal Scheduler for Real-Time DNN Inference on GPUs](https://arxiv.org/abs/2504.08795)
* [PRIMA.CPP: Speeding Up 70B-Scale LLM Inference on Low-Resource Everyday Home Clusters](https://arxiv.org/abs/2504.08791)
* [SLOs-Serve: Optimized Serving of Multi-SLO LLMs](https://arxiv.org/abs/2504.08784)
* [MigGPT: Harnessing Large Language Models for Automated Migration of Out-of-Tree Linux Kernel Patches Across Versions](https://arxiv.org/abs/2504.09474)

### 2025-04-14

* [Jupiter: Fast and Resource-Efficient Collaborative Inference of Generative LLMs on Edge Devices](https://arxiv.org/abs/2504.08242)

### 2025-04-11

* [Token Level Routing Inference System for Edge Devices](https://arxiv.org/abs/2504.07878)

### 2025-04-09

* [Nonuniform-Tensor-Parallelism: Mitigating GPU failure impact for Scaled-up LLM Training](https://arxiv.org/abs/2504.06095)
* [HybriMoE: Hybrid CPU-GPU Scheduling and Cache Management for Efficient MoE Inference](https://arxiv.org/abs/2504.05897)

### 2025-04-08

* [IntentContinuum: Using LLMs to Support Intent-Based Computing Across the Compute Continuum](https://arxiv.org/abs/2504.04429)
* [HeterMoE: Efficient Training of Mixture-of-Experts Models on Heterogeneous GPUs](https://arxiv.org/abs/2504.03871)
* [FlowKV: A Disaggregated Inference Framework with Low-Latency KV Cache Transfer and Load-Aware Scheduling](https://arxiv.org/abs/2504.03775)
* [Adaptive Orchestration for Inference of Large Foundation Models at the Edge](https://arxiv.org/abs/2504.03668)
* [LLM & HPC:Benchmarking DeepSeek's Performance in High-Performance Computing Tasks](https://arxiv.org/abs/2504.03665)
* [PIPO: Pipelined Offloading for Efficient Inference on Consumer Devices](https://arxiv.org/abs/2504.03664)

### 2025-04-07

* [LLMSched: Uncertainty-Aware Workload Scheduling for Compound LLM Applications](https://arxiv.org/abs/2504.03444)

### 2025-04-04

* [FT-Transformer: Resilient and Reliable Transformer with End-to-End Fault Tolerant Attention](https://arxiv.org/abs/2504.02211)

### 2025-04-02

* [AMP4EC: Adaptive Model Partitioning Framework for Efficient Deep Learning Inference in Edge Computing Environments](https://arxiv.org/abs/2504.00407)

### 2025-04-01

* [OrchMLLM: Orchestrate Multimodal Data with Batch Post-Balancing to Accelerate Multimodal Large Language Model Training](https://arxiv.org/abs/2503.23830)
* [MVDRAM: Enabling GeMV Execution in Unmodified DRAM for Low-Bit LLM Acceleration](https://arxiv.org/abs/2503.23817)


### 2025-03-31

* [Niyama : Breaking the Silos of LLM Inference Serving](https://arxiv.org/abs/2503.22562)


### 2025-03-28

* [Robust DNN Partitioning and Resource Allocation Under Uncertain Inference Time](https://arxiv.org/abs/2503.21476)
* [Optimizing Multi-DNN Inference on Mobile Devices through Heterogeneous Processor Co-Execution](https://arxiv.org/abs/2503.21109)
* [Scalability Evaluation of HPC Multi-GPU Training for ECG-based LLMs](https://arxiv.org/abs/2503.21033)


### 2025-03-27

* [Injecting Adrenaline into LLM Serving: Boosting Resource Utilization and Throughput via Attention Disaggregation](https://arxiv.org/abs/2503.20552)
* [Harmonia: A Multi-Agent Reinforcement Learning Approach to Data Placement and Migration in Hybrid Storage Systems](https://arxiv.org/abs/2503.20507)
* [L4: Diagnosing Large-scale LLM Training Failures via Automated Log Analysis](https://arxiv.org/abs/2503.20263)


### 2025-03-26

* [Mist: Efficient Distributed Training of Large Language Models via Memory-Parallelism Co-Optimization](https://arxiv.org/abs/2503.19050)


### 2025-03-25

* [Jenga: Effective Memory Management for Serving LLM with Heterogeneity](https://arxiv.org/abs/2503.18292)
* [Risk Management for Distributed Arbitrage Systems: Integrating Artificial Intelligence](https://arxiv.org/abs/2503.18265)
* [WLB-LLM: Workload-Balanced 4D Parallelism for Large Language Model Training](https://arxiv.org/abs/2503.17924)
* [PipeBoost: Resilient Pipelined Architecture for Fast Serverless LLM Scaling](https://arxiv.org/abs/2503.17707)
* [A Generative Caching System for Large Language Models](https://arxiv.org/abs/2503.17603)


### 2025-03-24

* [Improving the End-to-End Efficiency of Offline Inference for Multi-LLM Applications Based on Sampling and Simulation](https://arxiv.org/abs/2503.16893)
* [Distributed LLMs and Multimodal Large Language Models: A Survey on Advances, Challenges, and Future Directions](https://arxiv.org/abs/2503.16585)


### 2025-03-21

* [SPIN: Accelerating Large Language Model Inference with Heterogeneous Speculative Models](https://arxiv.org/abs/2503.15921)
* [ATTENTION2D: Communication Efficient Distributed Self-Attention Mechanism](https://arxiv.org/abs/2503.15758)


### 2025-03-20

* [Efficient allocation of image recognition and LLM tasks on multi-GPU system](https://arxiv.org/abs/2503.15252)
* [Prada: Black-Box LLM Adaptation with Private Data on Resource-Constrained Devices](https://arxiv.org/abs/2503.14932)
* [RAGO: Systematic Performance Optimization for Retrieval-Augmented Generation Serving](https://arxiv.org/abs/2503.14649)


### 2025-03-19

* [Do Large Language Models Understand Performance Optimization?](https://arxiv.org/abs/2503.13772)


### 2025-03-18

* [Adaptive Fault Tolerance Mechanisms of Large Language Models in Cloud Computing Environments](https://arxiv.org/abs/2503.12228)
* [FAILS: A Framework for Automated Collection and Analysis of LLM Service Incidents](https://arxiv.org/abs/2503.12185)


### 2025-03-17

* [Beyond A Single AI Cluster: A Survey of Decentralized LLM Training](https://arxiv.org/abs/2503.11023)
* [LLMPerf: GPU Performance Modeling meets Large Language Models](https://arxiv.org/abs/2503.11244)
* [Samoyeds: Accelerating MoE Models with Structured Sparsity Leveraging Sparse Tensor Cores](https://arxiv.org/abs/2503.10725)


### 2025-03-14

* [SPPO:Efficient Long-sequence LLM Training via Adaptive Sequence Pipeline Parallel Offloading](https://arxiv.org/abs/2503.10377)
* [Collaborative Speculative Inference for Efficient LLM Inference Serving](https://arxiv.org/abs/2503.10325)
* [MoE-Gen: High-Throughput MoE Inference on a Single GPU with Module-Based Batching](https://arxiv.org/abs/2503.09716)


### 2025-03-13

* [Performance Models for a Two-tiered Storage System](https://arxiv.org/abs/2503.08966)
* [Priority-Aware Preemptive Scheduling for Mixed-Priority Workloads in MoE Inference](https://arxiv.org/abs/2503.09304)
* [Sometimes Painful but Certainly Promising: Feasibility and Trade-offs of Language Model Inference at the Edge](https://arxiv.org/abs/2503.09114)


### 2025-03-12

* [TokenSim: Enabling Hardware and Software Exploration for Large Language Model Inference Systems](https://arxiv.org/abs/2503.08415)
* [Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference](https://arxiv.org/abs/2503.08311)
* [Will LLMs Scaling Hit the Wall? Breaking Barriers via Distributed Resources on Massive Edge Devices](https://arxiv.org/abs/2503.08223)
* [Accelerating MoE Model Inference with Expert Sharding](https://arxiv.org/abs/2503.08467)
* [FastCache: Optimizing Multimodal LLM Serving through Lightweight KV-Cache Compression Framework](https://arxiv.org/abs/2503.08461)
* [DynTaskMAS: A Dynamic Task Graph-driven Framework for Asynchronous and Parallel LLM-based Multi-Agent Systems](https://arxiv.org/abs/2503.07675)


### 2025-03-11

* [Seesaw: High-throughput LLM Inference via Model Re-sharding](https://arxiv.org/abs/2503.06433)
* [eMoE: Task-aware Memory Efficient Mixture-of-Experts-Based (MoE) Model Inference](https://arxiv.org/abs/2503.06823)
* [Distributed Graph Neural Network Inference With Just-In-Time Compilation For Industry-Scale Graphs](https://arxiv.org/abs/2503.06208)


### 2025-03-10

* [Optimizing LLM Inference Throughput via Memory-aware and SLA-constrained Dynamic Batching](https://arxiv.org/abs/2503.05248)
* [Linear-MoE: Linear Sequence Modeling Meets Mixture-of-Experts](https://arxiv.org/abs/2503.05447)


### 2025-03-07

* [Dynamic Pricing for On-Demand DNN Inference in the Edge-AI Market](https://arxiv.org/abs/2503.04521)
* [Speculative MoE: Communication Efficient Parallel MoE Inference with Speculative Token and Expert Pre-scheduling](https://arxiv.org/abs/2503.04398)
* [Malware Detection at the Edge with Lightweight LLMs: A Performance Evaluation](https://arxiv.org/abs/2503.04302)


### 2025-03-06

* [Enhancing Memory Efficiency in Large Language Model Training Through Chronos-aware Pipeline Parallelism](https://arxiv.org/abs/2503.03182)
* [Environment-Aware Dynamic Pruning for Pipelined Edge Inference](https://arxiv.org/abs/2503.03070)


### 2025-03-05

* [SpecInF: Exploiting Idle GPU Resources in Distributed DL Training via Speculative Inference Filling](https://arxiv.org/abs/2503.02550)
* [CoServe: Efficient Collaboration-of-Experts (CoE) Model Inference with Limited Memory](https://arxiv.org/abs/2503.02354)
* [VQ-LLM: High-performance Code Generation for Vector Quantization Augmented LLM Inference](https://arxiv.org/abs/2503.02236)
### 2025-03-04

* [Improving inference time in multi-TPU systems with profiled model segmentation](https://arxiv.org/abs/2503.01025)

### 2025-03-03

* [ByteScale: Efficient Scaling of LLM Training with a 2048K Context Length on More Than 12,000 GPUs](https://arxiv.org/abs/2502.21231)
* [TeleRAG: Efficient Retrieval-Augmented Generation Inference with Lookahead Retrieval](https://arxiv.org/abs/2502.20969)
* [Cicada: A Pipeline-Efficient Approach to Serverless Inference with Decoupled Management](https://arxiv.org/abs/2502.20959)
* [SkyStore: Cost-Optimized Object Storage Across Regions and Clouds](https://arxiv.org/abs/2502.20818)
* [LADs: Leveraging LLMs for AI-Driven DevOps](https://arxiv.org/abs/2502.20825)

### 2025-02-28

* [SkipPipe: Partial and Reordered Pipelining Framework for Training LLMs in Heterogeneous Networks](https://arxiv.org/abs/2502.19913)

### 2025-02-27

* [CLLoRA: An Approach to Measure the Effects of the Context Length for LLM Fine-Tuning](https://arxiv.org/abs/2502.18910)

### 2025-02-25

* [FairKV: Balancing Per-Head KV Cache for Fast Multi-GPU Inference](https://arxiv.org/abs/2502.15804)
* [Hybrid Offline-online Scheduling Method for Large Language Model Inference Optimization](https://arxiv.org/abs/2502.15763)
* [LoXR: Performance Evaluation of Locally Executing LLMs on XR Devices](https://arxiv.org/abs/2502.15761)
* [DistrEE: Distributed Early Exit of Deep Neural Network Inference on Edge Devices](https://arxiv.org/abs/2502.15735)

### 2025-02-24

* [Towards Swift Serverless LLM Cold Starts with ParaServe](https://arxiv.org/abs/2502.15524)
* [FlexPie: Accelerate Distributed Inference on Edge Devices with Flexible Combinatorial Optimization[Technical Report]](https://arxiv.org/abs/2502.15312)

### 2025-02-21

* [Serving Models, Fast and Slow:Optimizing Heterogeneous LLM Inferencing Workloads at Scale](https://arxiv.org/abs/2502.14617)
* [Optimizing the Longhorn Cloud-native Software Defined Storage Engine for High Performance](https://arxiv.org/abs/2502.14419)
* [CarbonEdge: Leveraging Mesoscale Spatial Carbon-Intensity Variations for Low Carbon Edge Computing](https://arxiv.org/abs/2502.14076)
* [LServe: Efficient Long-sequence LLM Serving with Unified Sparse Attention](https://arxiv.org/abs/2502.14866)
* [LLM4FaaS: No-Code Application Development using LLMs and FaaS](https://arxiv.org/abs/2502.14450)

### 2025-02-20

* [Autellix: An Efficient Serving Engine for LLM Agents as General Programs](https://arxiv.org/abs/2502.13965)

### 2025-02-19

* [SparkAttention: High-Performance Multi-Head Attention for Large Models on Volta GPU Architecture](https://arxiv.org/abs/2502.12784)
* [Distributed On-Device LLM Inference With Over-the-Air Computation](https://arxiv.org/abs/2502.12559)
* [Understanding Silent Data Corruption in LLM Training](https://arxiv.org/abs/2502.12340)
* [Semantica: Decentralized Search using a LLM-Guided Semantic Tree Overlay](https://arxiv.org/abs/2502.10151)

### 2025-02-18

* [Scalable and Cost-Efficient ML Inference: Parallel Batch Processing with Serverless Functions](https://arxiv.org/abs/2502.12017)
* [BagChain: A Dual-functional Blockchain Leveraging Bagging-based Distributed Learning](https://arxiv.org/abs/2502.11464)
* [DreamDDP: Accelerating Data Parallel Distributed LLM Training with Layer-wise Scheduled Partial Synchronization](https://arxiv.org/abs/2502.11058)
* [Bitnet.cpp: Efficient Edge Inference for Ternary LLMs](https://arxiv.org/abs/2502.11880)
* [DiSCo: Device-Server Collaborative LLM-Based Text Streaming Services](https://arxiv.org/abs/2502.11417)
* [Local-Cloud Inference Offloading for LLMs in Multi-Modal, Multi-Task, Multi-Dialogue Settings](https://arxiv.org/abs/2502.11007)

### 2025-02-17

* [λScale: Enabling Fast Scaling for Serverless Large Language Model Inference](https://arxiv.org/abs/2502.09922)

### 2025-02-14

* [ThunderServe: High-performance and Cost-efficient LLM Serving in Cloud Environments](https://arxiv.org/abs/2502.09334)

### 2025-02-13

* [Memory Offloading for Large Language Model Inference with Latency SLO Guarantees](https://arxiv.org/abs/2502.08182)
* [HexGen-2: Disaggregated Generative Inference of LLMs in Heterogeneous Environment](https://arxiv.org/abs/2502.07903)
* [Democratizing AI: Open-source Scalable LLM Training on GPU-based Supercomputers](https://arxiv.org/abs/2502.08145)

### 2025-02-11

* [MoETuner: Optimized Mixture of Expert Serving with Balanced Expert Placement and Token Routing](https://arxiv.org/abs/2502.06643)
* [fMoE: Fine-Grained Expert Offloading for Large Mixture-of-Experts Serving](https://arxiv.org/abs/2502.05370)

### 2025-02-10

* [EcoServe: Designing Carbon-Aware AI Inference Systems](https://arxiv.org/abs/2502.05043)
* [WaferLLM: A Wafer-Scale LLM Inference System](https://arxiv.org/abs/2502.04563)

### 2025-02-07

* [HACK: Homomorphic Acceleration via Compression of the Key-Value Cache for Disaggregated LLM Inference](https://arxiv.org/abs/2502.03589)
* [InfinitePOD: Building Datacenter-Scale High-Bandwidth Domain for LLM with Optical Circuit Switching Transceivers](https://arxiv.org/abs/2502.03885)

### 2025-02-05

* [LV-XAttn: Distributed Cross-Attention for Long Visual Inputs in Multimodal Large Language Models](https://arxiv.org/abs/2502.02406)
* [Longer Attention Span: Increasing Transformer Context Length with Sparse Graph Processing Techniques](https://arxiv.org/abs/2502.01659)

### 2025-02-04

* [OCTOPINF: Workload-Aware Inference Serving for Edge Video Analytics](https://arxiv.org/abs/2502.01277)
* [Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs](https://arxiv.org/abs/2502.00722)
* [General Coded Computing in a Probabilistic Straggler Regime](https://arxiv.org/abs/2502.00645)
* [Leveraging InfiniBand Controller to Configure Deadlock-Free Routing Engines for Dragonflies](https://arxiv.org/abs/2502.01214)

### 2025-02-03

* [Infer-EDGE: Dynamic DNN Inference Optimization in 'Just-in-time' Edge-AI Implementations](https://arxiv.org/abs/2501.18842)

### 2025-01-30

* [Dual-Lagrange Encoding for Storage and Download in Elastic Computing for Resilience](https://arxiv.org/abs/2501.17275)

### 2025-01-29

* [On the Shape Containment Problem within the Amoebot Model with Reconfigurable Circuits](https://arxiv.org/abs/2501.16892)

### 2025-01-28

* [Static Batching of Irregular Workloads on GPUs: Framework and Application to Efficient MoE Model Inference](https://arxiv.org/abs/2501.16103)
* [Aging-aware CPU Core Management for Embodied Carbon Amortization in Cloud LLM Inference](https://arxiv.org/abs/2501.15829)
* [HyGen: Efficient LLM Serving via Elastic Online-Offline Request Co-location](https://arxiv.org/abs/2501.14808)
* [HeteroLLM: Accelerating Large Language Model Inference on Mobile SoCs platform with Heterogeneous AI Accelerators](https://arxiv.org/abs/2501.14794)
* [DeServe: Towards Affordable Offline LLM Inference via Decentralization](https://arxiv.org/abs/2501.14784)
* [Dynamic Adaptation in Data Storage: Real-Time Machine Learning for Enhanced Prefetching](https://arxiv.org/abs/2501.14771)

### 2025-01-27

* [Locality-aware Fair Scheduling in LLM Serving](https://arxiv.org/abs/2501.14312)

### 2025-01-22

* [Accelerating End-Cloud Collaborative Inference via Near Bubble-free Pipeline Optimization](https://arxiv.org/abs/2501.12388)
* [DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference](https://arxiv.org/abs/2501.10375)
* [AdaServe: SLO-Customized LLM Serving with Fine-Grained Speculative Decoding](https://arxiv.org/abs/2501.12162)
* [Glinthawk: A Two-Tiered Architecture for High-Throughput LLM Inference](https://arxiv.org/abs/2501.11779)

### 2025-01-20

* [Over-the-Air Multi-Sensor Inference with Neural Networks Using Memristor-Based Analog Computing](https://arxiv.org/abs/2501.10245)

### 2025-01-17

* [PICE: A Semantic-Driven Progressive Inference System for LLM Serving in Cloud-Edge Networks](https://arxiv.org/abs/2501.09367)

### 2025-01-15

* [PRESERVE: Prefetching Model Weights and KV-Cache in Distributed LLM Serving](https://arxiv.org/abs/2501.08192)
* [HgPCN: A Heterogeneous Architecture for E2E Embedded Point Cloud Inference](https://arxiv.org/abs/2501.07767)

### 2025-01-14

* [CoCoI: Distributed Coded Inference System for Straggler Mitigation](https://arxiv.org/abs/2501.06856)
* [Ladder-residual: parallelism-aware architecture for accelerating large model inference with communication overlapping](https://arxiv.org/abs/2501.06589)

### 2025-01-13

* [A Practical Cross-Layer Approach for ML-Driven Storage Placement in Warehouse-Scale Computers](https://arxiv.org/abs/2501.05651)

### 2025-01-10

* [Optimizing Distributed Deployment of Mixture-of-Experts Model Inference in Serverless Computing](https://arxiv.org/abs/2501.05313)

### 2025-01-09

* [Collaborative Inference Acceleration with Non-Penetrative Tensor Partitioning](https://arxiv.org/abs/2501.04489)
* [Scalable Data Notarization Leveraging Hybrid DLTs](https://arxiv.org/abs/2501.04571)

### 2025-01-07

* [TAPAS: Thermal- and Power-Aware Scheduling for LLM Inference in Cloud Platforms](https://arxiv.org/abs/2501.02600)

### 2025-01-06

* [Efficient LLM Inference with Activation Checkpointing and Hybrid Caching](https://arxiv.org/abs/2501.01792)

### 2025-01-03

* [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005)
* [Dynamic Optimization of Storage Systems Using Reinforcement Learning Techniques](https://arxiv.org/abs/2501.00068)

