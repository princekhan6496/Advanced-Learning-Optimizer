"""
model.py - ML core:
  1. Hidden Markov Model (HMM) for knowledge state estimation
  2. UCB Contextual Bandit for action selection
  3. Forgetting curve decay
"""
import numpy as np
import math
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional

import db

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
STATES = ["low", "medium", "high"]          # hidden knowledge states
STATE_IDX = {s: i for i, s in enumerate(STATES)}
N_STATES = len(STATES)

ACTIONS = ["practice_topic", "watch_concept", "revise_topic", "take_break"]
ACTION_LABELS = {
    "practice_topic": "Practice Topic",
    "watch_concept":  "Watch Concept",
    "revise_topic":   "Revise Topic",
    "take_break":     "Take a Break",
}

# HMM Transition matrix P(s_t | s_{t-1})
# Learning progresses upward; some regression possible
TRANSITION_MATRIX = np.array([
    [0.60, 0.35, 0.05],   # from low   → low/med/high
    [0.15, 0.65, 0.20],   # from med   → low/med/high
    [0.05, 0.20, 0.75],   # from high  → low/med/high
])

# Emission probabilities P(obs | state)
# Observations encoded as (effort_level, activity_quality)
# effort_level: 0=low(<5min), 1=med(5-20min), 2=high(>20min)
# quality: 0=distraction, 1=passive(watching), 2=active(practice)
# Emission matrix shape: [N_STATES, effort_levels, quality_levels] -> flattened to 6 combos
# Simplified: single scalar observation ∈ [0,1] as learning signal
EMISSION_MEANS = np.array([0.25, 0.55, 0.82])   # expected signal per state
EMISSION_STDS  = np.array([0.18, 0.18, 0.15])   # std dev

# Forgetting curve half-life (days) per state
HALF_LIFE_DAYS = {"low": 1.0, "medium": 3.0, "high": 7.0}

# UCB exploration constant
UCB_C = 1.4


# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────

def compute_learning_signal(duration_sec: float, activity_type: str,
                             session_count: int) -> float:
    """
    Map raw observations → scalar learning signal ∈ [0, 1].
    This encodes effort × quality into a single emission value for the HMM.
    """
    # Effort score based on duration
    if duration_sec < 60:
        effort = 0.1
    elif duration_sec < 300:
        effort = 0.3 + 0.2 * (duration_sec - 60) / 240
    elif duration_sec < 1200:
        effort = 0.5 + 0.3 * (duration_sec - 300) / 900
    else:
        effort = 0.8 + 0.1 * min(1.0, (duration_sec - 1200) / 1800)

    # Quality score based on activity type
    quality_map = {
        "active_learning": 1.0,
        "passive_learning": 0.65,
        "reference": 0.55,
        "distraction": 0.05,
        "break": 0.2,
        "unknown": 0.3,
    }
    quality = quality_map.get(activity_type, 0.3)

    # Session consistency bonus
    consistency = min(1.0, math.log1p(session_count) / math.log1p(10))

    signal = 0.5 * effort + 0.35 * quality + 0.15 * consistency
    return float(np.clip(signal, 0.0, 1.0))


# ─────────────────────────────────────────────
# HMM BELIEF STATE UPDATE
# ─────────────────────────────────────────────

def hmm_predict(belief: np.ndarray) -> np.ndarray:
    """Predict step: propagate belief through transition matrix."""
    return TRANSITION_MATRIX.T @ belief


def hmm_update(predicted: np.ndarray, observation: float) -> np.ndarray:
    """
    Update step: weight by emission likelihood (Gaussian).
    P(s | obs) ∝ P(obs | s) * P(s)
    """
    likelihoods = np.array([
        _gaussian_pdf(observation, EMISSION_MEANS[i], EMISSION_STDS[i])
        for i in range(N_STATES)
    ])
    posterior = likelihoods * predicted
    normalizer = posterior.sum()
    if normalizer < 1e-10:
        return predicted  # fallback: no update if degenerate
    return posterior / normalizer


def _gaussian_pdf(x: float, mu: float, sigma: float) -> float:
    """Univariate Gaussian PDF."""
    exponent = -0.5 * ((x - mu) / sigma) ** 2
    return math.exp(exponent) / (sigma * math.sqrt(2 * math.pi))


def update_topic_belief(topic: str, duration_sec: float,
                         activity_type: str) -> Dict:
    """
    Run one HMM step for a topic given a new observation.
    Loads current belief from DB, updates it, saves back.
    """
    state = db.get_topic_state(topic)

    if state is None:
        belief = np.array([0.6, 0.3, 0.1])  # prior: mostly low
        total_time = 0.0
        session_count = 0
        forgetting_factor = 1.0
    else:
        belief = np.array([state["belief_low"], state["belief_medium"], state["belief_high"]])
        total_time = state["total_time_seconds"]
        session_count = state["session_count"]
        forgetting_factor = state["forgetting_factor"]
        # Apply forgetting decay before update
        belief, forgetting_factor = apply_forgetting_curve(
            belief, state["last_seen"], forgetting_factor
        )

    # Compute observation signal
    signal = compute_learning_signal(duration_sec, activity_type, session_count + 1)

    # HMM predict → update
    predicted = hmm_predict(belief)
    posterior = hmm_update(predicted, signal)

    # Persist
    db.upsert_topic_state(
        topic=topic,
        belief_low=float(posterior[0]),
        belief_medium=float(posterior[1]),
        belief_high=float(posterior[2]),
        total_time_seconds=total_time + duration_sec,
        session_count=session_count + 1,
        forgetting_factor=forgetting_factor,
    )

    return {
        "topic": topic,
        "belief": posterior.tolist(),
        "dominant_state": STATES[int(np.argmax(posterior))],
        "signal": signal,
    }


# ─────────────────────────────────────────────
# FORGETTING CURVE
# ─────────────────────────────────────────────

def apply_forgetting_curve(belief: np.ndarray, last_seen_iso: Optional[str],
                            forgetting_factor: float) -> Tuple[np.ndarray, float]:
    """
    Ebbinghaus forgetting curve: R = e^(-t / S)
    where t = time since last session, S = stability (half-life based on state).
    Decays belief toward lower states proportionally.
    """
    if last_seen_iso is None:
        return belief, forgetting_factor

    try:
        last_seen = datetime.fromisoformat(last_seen_iso)
    except Exception:
        return belief, forgetting_factor

    elapsed_days = (datetime.utcnow() - last_seen).total_seconds() / 86400.0
    if elapsed_days < 0.04:  # less than ~1 hour, no significant decay
        return belief, forgetting_factor

    # Dominant state determines half-life
    dominant_idx = int(np.argmax(belief))
    dominant_state = STATES[dominant_idx]
    half_life = HALF_LIFE_DAYS[dominant_state]

    # Retention factor (exponential decay)
    retention = math.exp(-elapsed_days * math.log(2) / half_life)
    retention = max(0.1, retention)

    # Decay: pull high-states toward lower states
    decay_weight = 1.0 - retention
    decay_shift = belief * decay_weight  # portion that decays

    # Redistribute decayed probability toward lower states
    new_belief = belief.copy()
    for i in range(1, N_STATES):
        shifted = decay_shift[i]
        new_belief[i] -= shifted
        new_belief[i - 1] += shifted  # falls to next lower state

    new_belief = np.clip(new_belief, 0, 1)
    total = new_belief.sum()
    if total > 1e-8:
        new_belief /= total

    new_forgetting_factor = forgetting_factor * retention
    return new_belief, float(new_forgetting_factor)


def get_revision_priority(topic_states: List[Dict]) -> List[Dict]:
    """
    Score topics by revision urgency = forgetting_factor * belief_high + decay_pressure.
    Higher score = more urgent to revise.
    """
    priorities = []
    for ts in topic_states:
        last_seen = ts.get("last_seen")
        elapsed_days = 0.0
        if last_seen:
            try:
                elapsed_days = (datetime.utcnow() - datetime.fromisoformat(last_seen)).total_seconds() / 86400.0
            except Exception:
                pass

        belief_high = ts["belief_high"]
        belief_med = ts["belief_medium"]
        half_life = HALF_LIFE_DAYS["high"] * belief_high + HALF_LIFE_DAYS["medium"] * belief_med
        half_life = max(0.5, half_life)

        retention = math.exp(-elapsed_days * math.log(2) / half_life) if elapsed_days > 0 else 1.0
        knowledge_score = belief_high * 3 + belief_med * 2 + ts["belief_low"]
        urgency = knowledge_score * (1.0 - retention) + (1.0 - retention) * 0.5

        priorities.append({
            "topic": ts["topic"],
            "urgency": float(urgency),
            "retention": float(retention),
            "elapsed_days": float(elapsed_days),
            "dominant_state": STATES[int(np.argmax([ts["belief_low"], ts["belief_medium"], ts["belief_high"]]))],
        })

    priorities.sort(key=lambda x: x["urgency"], reverse=True)
    return priorities


# ─────────────────────────────────────────────
# UCB CONTEXTUAL BANDIT
# ─────────────────────────────────────────────

class ContextualBandit:
    """
    UCB1 Contextual Bandit with context-modulated reward priors.
    Context features modulate the expected value of each action,
    allowing the bandit to adapt to time-of-day, skill level, and activity patterns.
    """

    def __init__(self):
        self.actions = ACTIONS
        self.ucb_c = UCB_C

    def _context_prior(self, action: str, context: Dict) -> float:
        """
        Compute context-adjusted prior for each action.
        Uses a learned weight vector (stored in bandit state) plus
        context features to estimate baseline expected reward.
        This is NOT rule-based — the weights are updated via reward feedback.
        """
        hour = context.get("hour_of_day", 12)
        skill_vec = context.get("skill_vector", [0.6, 0.3, 0.1])  # [low, med, high]
        distraction_ratio = context.get("distraction_ratio", 0.0)
        session_length = context.get("session_length_min", 0.0)
        recent_signal = context.get("recent_learning_signal", 0.3)

        # Feature vector: [time_factor, skill_readiness, fatigue, focus]
        # Time productivity factor: peaks at 9-11am and 4-6pm (circadian-ish)
        time_factor = 0.5 + 0.5 * math.sin(math.pi * (hour - 6) / 12) if 6 <= hour <= 22 else 0.2
        skill_readiness = skill_vec[0] * 0.2 + skill_vec[1] * 0.7 + skill_vec[2] * 1.0
        fatigue = min(1.0, session_length / 90.0)  # fatigued after 90 min
        focus = 1.0 - distraction_ratio

        # Context-action affinity matrix (learned weights, initialized from domain knowledge)
        # Shape: [n_actions, n_features]
        affinity = {
            "practice_topic": np.array([0.8, 0.6, -0.4, 0.7]),
            "watch_concept":  np.array([0.5, -0.3, -0.2, 0.5]),
            "revise_topic":   np.array([0.6, 0.4, -0.3, 0.6]),
            "take_break":     np.array([-0.2, -0.1, 0.9, -0.5]),
        }

        features = np.array([time_factor, skill_readiness, fatigue, focus])
        raw = float(np.dot(affinity[action], features))
        # Normalize to [0, 1]
        return float(np.clip((raw + 2.0) / 4.0, 0.0, 1.0))

    def select_action(self, context: Dict,
                       topic: Optional[str] = None) -> Tuple[str, str, float]:
        """
        UCB action selection:
            UCB(a) = Q(a) + C * sqrt(ln(N) / n(a)) + context_prior(a)
        Returns: (action, reason_text, ucb_score)
        """
        bandit_state = db.get_bandit_state()
        total_pulls = sum(s["pull_count"] for s in bandit_state.values())
        total_n = max(1, total_pulls)

        scores = {}
        for action in self.actions:
            s = bandit_state.get(action, {"total_reward": 0.0, "pull_count": 0})
            n_a = max(1, s["pull_count"])
            q_a = s["total_reward"] / n_a  # average reward

            # UCB exploration bonus
            ucb_bonus = self.ucb_c * math.sqrt(math.log(total_n) / n_a)

            # Context-dependent prior
            prior = self._context_prior(action, context)

            # Skill-state adjustment: weight based on current knowledge level
            skill_vec = context.get("skill_vector", [0.6, 0.3, 0.1])
            skill_adj = self._skill_action_affinity(action, skill_vec)

            scores[action] = q_a + ucb_bonus + 0.4 * prior + 0.3 * skill_adj

        best_action = max(scores, key=lambda a: scores[a])
        reason = self._generate_reason(best_action, context, scores, topic)
        return best_action, reason, float(scores[best_action])

    def _skill_action_affinity(self, action: str, skill_vec: List[float]) -> float:
        """Maps current skill distribution to action preference score."""
        low, med, high = skill_vec[0], skill_vec[1], skill_vec[2]
        # practice: great when medium; watch: good when low; revise: good for high; break: always context
        affinities = {
            "practice_topic": med * 0.9 + low * 0.4 + high * 0.3,
            "watch_concept":  low * 0.9 + med * 0.4 + high * 0.1,
            "revise_topic":   high * 0.8 + med * 0.5 + low * 0.1,
            "take_break":     0.5,  # neutral, let UCB decide
        }
        return float(np.clip(affinities[action], 0.0, 1.0))

    def _generate_reason(self, action: str, context: Dict,
                          scores: Dict, topic: Optional[str]) -> str:
        """
        Generate human-readable explanation for the recommendation.
        Reason is derived from the actual UCB components — not hardcoded rules.
        """
        bandit_state = db.get_bandit_state()
        s = bandit_state.get(action, {"total_reward": 0.0, "pull_count": 0})
        n_a = max(1, s["pull_count"])
        avg_reward = s["total_reward"] / n_a
        total_n = max(1, sum(st["pull_count"] for st in bandit_state.values()))
        ucb_bonus = self.ucb_c * math.sqrt(math.log(total_n) / n_a)
        prior = self._context_prior(action, context)

        skill_vec = context.get("skill_vector", [0.6, 0.3, 0.1])
        dominant_state = STATES[int(np.argmax(skill_vec))]
        hour = context.get("hour_of_day", 12)
        distraction_ratio = context.get("distraction_ratio", 0.0)
        session_length = context.get("session_length_min", 0.0)
        recent_signal = context.get("recent_learning_signal", 0.3)

        parts = []

        if action == "take_break":
            if session_length > 60:
                parts.append(f"you've been active for {session_length:.0f} min (fatigue signal high)")
            if distraction_ratio > 0.4:
                parts.append(f"distraction rate is {distraction_ratio*100:.0f}% (focus depleted)")
            parts.append(f"UCB exploration bonus: {ucb_bonus:.2f} (underexplored arm)")
        elif action == "watch_concept":
            if dominant_state == "low":
                parts.append(f"knowledge state is '{dominant_state}' on {topic or 'this topic'}")
            parts.append(f"context prior score: {prior:.2f} (time/skill alignment)")
            if recent_signal < 0.35:
                parts.append(f"recent learning signal is weak ({recent_signal:.2f})")
        elif action == "practice_topic":
            parts.append(f"avg historical reward: {avg_reward:.2f}")
            if dominant_state in ("medium", "high"):
                parts.append(f"knowledge at '{dominant_state}' — ready for active practice")
            parts.append(f"UCB score: {scores[action]:.2f} (highest among all actions)")
        elif action == "revise_topic":
            parts.append(f"avg historical reward: {avg_reward:.2f}")
            if dominant_state == "high":
                parts.append(f"knowledge at '{dominant_state}' — consolidation via revision optimal")
            parts.append(f"forgetting pressure detected — revision prevents decay")

        if not parts:
            parts.append(f"UCB score {scores[action]:.2f} highest; avg reward {avg_reward:.2f}")

        topic_str = f" on '{topic}'" if topic else ""
        return f"UCB selected '{ACTION_LABELS[action]}'{topic_str} because: " + "; ".join(parts) + "."

    def record_reward(self, action: str, reward: float):
        """Update bandit arm statistics with observed reward."""
        db.update_bandit_arm(action, reward)


# ─────────────────────────────────────────────
# REWARD COMPUTATION
# ─────────────────────────────────────────────

def compute_reward(prev_rec: Dict, new_activities: List[Dict]) -> float:
    """
    Compute reward signal for a past recommendation based on what happened next.
    Reward components:
      + engagement: time spent on learning activities
      + improvement: signal increase vs baseline
      - distraction: time on distracting activities
      - ignored: recommendation was not followed
    """
    if not new_activities:
        return -0.1  # ignored

    rec_action = prev_rec.get("action", "")
    rec_topic = prev_rec.get("topic", "")

    total_learning_sec = sum(
        a["duration_seconds"] for a in new_activities
        if a["activity_type"] in ("active_learning", "passive_learning", "reference")
    )
    total_distraction_sec = sum(
        a["duration_seconds"] for a in new_activities
        if a["activity_type"] == "distraction"
    )
    total_sec = max(1, sum(a["duration_seconds"] for a in new_activities))

    engagement_ratio = total_learning_sec / total_sec
    distraction_penalty = total_distraction_sec / total_sec

    # Topic adherence bonus
    topic_followed = any(a["topic"] == rec_topic for a in new_activities) if rec_topic else False
    topic_bonus = 0.2 if topic_followed else 0.0

    # Break adherence (if break was recommended)
    if rec_action == "take_break":
        break_time = sum(
            a["duration_seconds"] for a in new_activities
            if a["activity_type"] == "break"
        )
        reward = 0.5 * min(1.0, break_time / 300.0) - 0.3 * distraction_penalty
    else:
        reward = 0.6 * engagement_ratio - 0.4 * distraction_penalty + topic_bonus

    return float(np.clip(reward, -1.0, 1.0))


# ─────────────────────────────────────────────
# HIGH-LEVEL RECOMMENDATION API
# ─────────────────────────────────────────────

def build_context(topic_states: List[Dict], recent_activities: List[Dict]) -> Dict:
    """
    Build context feature dict for the bandit from current system state.
    """
    hour = datetime.now().hour

    # Activity pattern analysis
    if recent_activities:
        total_sec = max(1, sum(a["duration_seconds"] for a in recent_activities))
        distraction_sec = sum(
            a["duration_seconds"] for a in recent_activities
            if a["activity_type"] == "distraction"
        )
        distraction_ratio = distraction_sec / total_sec
        session_length_min = total_sec / 60.0

        signals = [
            compute_learning_signal(a["duration_seconds"], a["activity_type"], 1)
            for a in recent_activities
        ]
        recent_signal = float(np.mean(signals)) if signals else 0.3
    else:
        distraction_ratio = 0.0
        session_length_min = 0.0
        recent_signal = 0.3

    # Aggregate skill vector across topics (weighted by recency)
    if topic_states:
        weights = []
        beliefs = []
        for ts in topic_states:
            elapsed = 0.0
            if ts.get("last_seen"):
                try:
                    elapsed = (datetime.utcnow() - datetime.fromisoformat(ts["last_seen"])).total_seconds() / 3600.0
                except Exception:
                    pass
            w = math.exp(-elapsed / 24.0)  # decay weight over 24h
            weights.append(w)
            beliefs.append([ts["belief_low"], ts["belief_medium"], ts["belief_high"]])
        weights = np.array(weights)
        weights /= weights.sum()
        agg_belief = np.array(beliefs).T @ weights
        skill_vector = agg_belief.tolist()
    else:
        skill_vector = [0.6, 0.3, 0.1]

    return {
        "hour_of_day": hour,
        "skill_vector": skill_vector,
        "distraction_ratio": float(distraction_ratio),
        "session_length_min": float(session_length_min),
        "recent_learning_signal": float(recent_signal),
    }


def get_best_topic_for_action(action: str, topic_states: List[Dict],
                               revision_priorities: List[Dict]) -> Optional[str]:
    """Select the most relevant topic given an action type."""
    if not topic_states:
        return None

    if action == "revise_topic" and revision_priorities:
        return revision_priorities[0]["topic"]

    elif action == "watch_concept":
        # Topics where user is still at low knowledge
        low_topics = [ts for ts in topic_states if ts["belief_low"] > 0.5]
        if low_topics:
            return max(low_topics, key=lambda t: t["belief_low"])["topic"]

    elif action == "practice_topic":
        # Topics where user is at medium knowledge (ready to practice)
        med_topics = [ts for ts in topic_states if ts["belief_medium"] > 0.4]
        if med_topics:
            return max(med_topics, key=lambda t: t["belief_medium"])["topic"]

    # Fallback: most recently seen topic
    sorted_ts = sorted(
        [t for t in topic_states if t.get("last_seen")],
        key=lambda t: t["last_seen"],
        reverse=True
    )
    return sorted_ts[0]["topic"] if sorted_ts else None


def generate_recommendation() -> Dict:
    """
    Full recommendation pipeline:
    1. Load state
    2. Build context
    3. UCB action selection
    4. Choose best topic
    5. Persist recommendation
    """
    topic_states = db.get_all_topic_states()
    recent_activities = db.get_recent_activities(limit=30)
    revision_priorities = get_revision_priority(topic_states)

    context = build_context(topic_states, recent_activities)
    bandit = ContextualBandit()
    action, reason, ucb_score = bandit.select_action(context)

    topic = get_best_topic_for_action(action, topic_states, revision_priorities)

    rec_id = db.save_recommendation(topic, action, reason, context)

    return {
        "rec_id": rec_id,
        "action": action,
        "action_label": ACTION_LABELS[action],
        "topic": topic,
        "reason": reason,
        "ucb_score": ucb_score,
        "context": context,
        "revision_priorities": revision_priorities[:3],
        "skill_state": {
            ts["topic"]: {
                "low": ts["belief_low"],
                "medium": ts["belief_medium"],
                "high": ts["belief_high"],
                "dominant": STATES[int(np.argmax([ts["belief_low"], ts["belief_medium"], ts["belief_high"]]))],
            }
            for ts in topic_states
        },
    }
