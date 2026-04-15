---
venue: neurips
title: "Adaptive Retrieval-Augmented Reasoning for Long-Context QA"
---

# Idea Summary

We propose ARAR (Adaptive Retrieval-Augmented Reasoning), a method that dynamically decides when to retrieve external context during multi-hop question answering. The core insight is that not every reasoning step requires retrieval: a routing module predicts retrieval necessity per step, reducing latency by ~40% while maintaining accuracy. Theoretically, this is an instance of conditional computation applied to retrieval-augmented generation.

# Experimental Log

## Table 1: Main results on HotpotQA / 2WikiMultiHop

| Method | HotpotQA EM | 2Wiki EM | Avg latency (s) |
| --- | --- | --- | --- |
| Baseline RAG | 51.2 | 47.3 | 2.4 |
| Always-retrieve | 53.1 | 49.0 | 2.6 |
| ARAR (ours) | 55.7 | 51.4 | 1.5 |

## Observation: Ablation on routing module

Removing the routing module (always retrieve) drops EM by 2.6 points on HotpotQA and increases latency 73%. Replacing the learned router with random gating keeps latency low but EM drops 4.1 points.

## Observation: Training curve

Training loss converges in ~3 epochs; validation EM plateaus at epoch 4 then slightly degrades — early stopping at epoch 4.

# Figures Info

## fig1: architecture
[conceptual] System diagram with three modules: Question Encoder, Routing Module (binary gate), Retrieval-Augmented Decoder. Arrows show conditional flow: encoder output → router → (retrieve|skip) → decoder.

## fig2: training_curve
[plot] Training loss (left axis) and validation EM (right axis) vs epoch (1-6) on HotpotQA. Two y-axes, shared x-axis.

## fig3: latency_accuracy_tradeoff
[plot] Scatter of latency (x, seconds) vs HotpotQA EM (y) for the three methods. Annotate each point with method name.
