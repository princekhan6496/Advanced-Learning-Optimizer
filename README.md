# Context-Aware Personal Learning Optimizer

A lightweight, local AI system that models user learning behavior from daily activity and provides intelligent, personalized study recommendations.

This system does not rely on heavy deep learning or external APIs. Instead, it combines probabilistic modeling and online decision-making to continuously adapt to the user.

---

## Overview

The system observes user activity (applications and browser usage), converts it into structured learning signals, estimates knowledge state over time, and selects optimal learning actions.

It is designed to work entirely offline with minimal system resources.

---

## Core ML Components

### 1. Knowledge Modeling — Hidden Markov Model (HMM)

The system treats user knowledge as a hidden state that cannot be directly observed.

Hidden states:

* Low knowledge
* Medium knowledge
* High knowledge

Observations:

* Time spent on activity
* Activity type (active learning, passive learning, distraction)
* Session consistency

Each new activity updates the belief distribution over these states using:

* Transition probabilities (learning progression)
* Emission probabilities (likelihood of observed behavior)

This allows the system to continuously estimate how well the user understands each topic.

---

### 2. Learning Signal Extraction

Raw activity is transformed into a numerical signal representing learning quality.

Factors:

* Effort (time spent)
* Quality (type of activity)
* Consistency (session frequency)

This signal is used as the observation input for the HMM.

---

### 3. Forgetting Curve Modeling

The system models memory decay using an exponential forgetting function.

* Knowledge weakens over time without reinforcement
* High-skill topics decay slower than low-skill topics

This enables the system to prioritize revision before knowledge is lost.

---

### 4. Contextual Decision Engine — Multi-Armed Bandit (UCB)

The system selects actions using a contextual bandit approach.

Actions:

* Practice topic
* Watch concept
* Revise topic
* Take a break

Context includes:

* Current skill distribution
* Time of day
* Recent activity patterns
* Distraction level
* Session length

Each action is scored using:

* Historical reward (what worked before)
* Exploration bonus (uncertainty)
* Contextual relevance

The system balances exploration and exploitation to improve decisions over time.

---

### 5. Reward Function

The system evaluates its own recommendations based on user behavior.

Positive signals:

* Time spent on learning
* Topic alignment with recommendation

Negative signals:

* Distraction
* Ignoring recommendation

This feedback updates the bandit model, allowing it to learn user-specific preferences.

---

## System Pipeline

Activity → Feature Extraction → HMM (Skill Estimation) → Context Builder → Bandit (Decision) → Recommendation

---

## Key Features

* Fully local (no cloud or external services)
* Lightweight and fast
* Adaptive learning behavior
* Topic-wise skill tracking
* Intelligent recommendations with explanations
* Start/Stop tracking control
* Cross-platform activity tracking

---

## Project Structure

* `main.py` — Streamlit dashboard
* `tracker.py` — Activity tracking engine
* `model.py` — ML logic (HMM, bandit, reward)
* `db.py` — SQLite persistence
* `utils.py` — Feature extraction

---

## Installation

```bash
pip install -r requirements.txt
```

Initialize database:

```bash
python -c "import db; db.init_db()"
```

Run the application:

```bash
streamlit run main.py
```

---

## Usage

1. Start tracking from the dashboard
2. Use your system normally (coding, browsing, studying)
3. The system logs activity and updates knowledge state
4. Generate recommendations based on your behavior

---

## Design Philosophy

The system avoids heavy deep learning and instead focuses on:

* Interpretable probabilistic models
* Online learning
* Real-time adaptation
* Minimal resource usage

This makes it practical for everyday use while still maintaining strong ML foundations.

---

## Limitations

* Topic detection is keyword-based (can be improved with NLP)
* Reward signal is behavior-based, not direct learning assessment
* Requires sufficient usage data to adapt effectively

---

## Future Improvements

* Learnable context weights (replace fixed affinity matrix)
* Improved topic detection using embeddings
* Better reward modeling using learning gain
* Cross-device synchronization (optional)

---

## Summary

This project demonstrates how intelligent systems can be built using lightweight machine learning techniques.

Instead of relying on large models, it focuses on modeling human learning behavior and optimizing decisions over time.

---
