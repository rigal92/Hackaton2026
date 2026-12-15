# Deciphering the Decision Logic of an AI Agent

## 1. Scientific motivation

Autonomous microscopy systems must decide **where to measure next**. An AI agent may consider certain regions of an image more scientifically informative than others. However, observing its selections does not necessarily reveal the underlying decision-making logic.

In this challenge, GPT acts as an autonomous microscopy agent. At each decision step, it receives a set of 20 candidate image patches extracted from an atomic force microscopy (AFM) image and selects one as the next measurement location.

The available candidates and the agent's selections are recorded, forming a **decision trace**.

The central scientific question is:

**Can we discover what an AI agent values by observing its decisions and use this knowledge to predict its future choices?**

## 2. Your challenge

Given the recorded decision traces, discover the underlying preferences that explain the agent's decisions.

Your solution must address two fundamental objectives:

- **Objective discovery:** Determine what characteristics make an image patch valuable to the agent and express this preference quantitatively.
- **Decision prediction:** Predict which image patch the agent will select when presented with a previously unseen set of candidates.

For example, if the agent is presented with 20 candidate patches and selects candidate 7, we want to understand what makes candidate 7 preferable to the other 19 candidates.

Can you discover a consistent decision-making logic across multiple decisions? Can you use this knowledge to predict future selections?

**The goal is not simply to predict the agent's decisions, but to understand the objective behind them.**

## 3. Dataset

The provided dataset includes:

- The original AFM image (`.ibw`).
- Three GPT decision traces.
- Additional simulated decision traces.

Each decision trace contains a sequence of decisions with the following information:

| Field | Description |
|---|---|
| `patches` | Candidate image patches presented to the agent |
| `selected_candidate` | Index of the selected candidate |
| `selected_patch` | Image patch selected by the agent |
| `position` | Selected location in the original AFM image |
| `score` | Additional recorded score, if available |

The GPT traces represent the actual agent behavior we ultimately want to understand. The simulated traces represent additional decision-making behaviors whose underlying objectives are not disclosed.

## 4. Problem formulation

At each decision step, the agent is presented with a set of candidate image patches and selects one.

Your task is to infer a reward function or decision model that quantifies the agent's preference for each candidate and predicts its selection.

The underlying objective, relevant image characteristics, and decision-making mechanism are unknown.

**There are no restrictions on the methodology. The discovery and development of your approach are part of the competition.**

## 5. Evaluation criteria

Your solution will be evaluated based on:

| Criterion | Key question |
|---|---|
| **Objective discovery** | What does the agent appear to value? |
| **Prediction accuracy** | How accurately can you predict unseen decisions? |
| **Interpretability** | Can you explain why the agent selects particular candidates? |
| **Generalization** | Does the discovered objective explain decisions beyond those used to develop the model? |
| **Scientific evidence** | How convincingly do your results support your conclusions? |
| **Creativity** | How innovative is your solution? |

For decision prediction, the primary quantitative metric is the percentage of correctly predicted selections on held-out decisions.

With 20 candidates per decision, random selection has an expected accuracy of **5%**.

Predictions must use only information available before the corresponding decision is made. Information that directly reveals the selection must not be used.

## 6. Expected deliverables

At the end of the hackathon, we expect:

- **Discovered objective:** A clear explanation of what the agent appears to value.
- **Quantitative decision model:** A mathematical or computational representation of the inferred objective.
- **Prediction performance:** Quantitative results on previously unseen decisions.
- **Scientific interpretation:** Evidence supporting the discovered decision-making logic, including its limitations.
- **Reproducible code:** A notebook or Python implementation of your solution.

Ideally, your findings should allow you to complete the following statement:

> The agent appears to prefer **[discovered characteristics]**. We quantified this preference using **[proposed model]** and successfully predicted **[X%]** of its selections on unseen decisions. Our interpretation is supported by **[scientific evidence]**.

The starter notebook provides data loading, visualization, and basic prediction evaluation utilities.

No GPT API calls are required.

---

## The ultimate goal

**Given only the available alternatives and the decisions made by an AI agent, discover what the agent values, quantify its underlying preferences, and demonstrate that this knowledge can predict its future decisions.**

Can you decipher the decision-making logic of an AI agent without being told its objective?
