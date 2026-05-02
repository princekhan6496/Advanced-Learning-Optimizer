"""
utils.py - Feature extraction utilities.
Topic detection uses keyword mapping (feature extraction only).
Decision logic is entirely in model.py (ML-based).
"""
import re
from typing import Tuple, Dict, List

# ─────────────────────────────────────────────
# TOPIC TAXONOMY
# ─────────────────────────────────────────────

TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "Dynamic Programming": [
        "dynamic programming", "dp problem", "memoization", "tabulation",
        "knapsack", "longest common subsequence", "lcs", "fibonacci dp",
        "coin change", "edit distance", "matrix chain",
    ],
    "Graphs": [
        "graph theory", "dijkstra", "bfs", "dfs", "shortest path",
        "topological sort", "minimum spanning tree", "mst", "kruskal",
        "prim", "bellman ford", "floyd warshall", "network flow",
        "adjacency", "directed graph", "undirected", "cycle detection",
    ],
    "Operating Systems": [
        "operating system", "process scheduling", "thread", "mutex",
        "semaphore", "deadlock", "memory management", "virtual memory",
        "page table", "ipc", "inter process", "kernel", "system call",
        "context switch", "cpu scheduling", "round robin", "fork",
    ],
    "Machine Learning": [
        "machine learning", "neural network", "deep learning", "gradient descent",
        "backpropagation", "overfitting", "underfitting", "cross validation",
        "random forest", "svm", "support vector", "clustering", "k-means",
        "logistic regression", "linear regression", "feature engineering",
        "loss function", "optimizer", "pytorch", "tensorflow", "sklearn",
    ],
    "Data Structures": [
        "data structure", "linked list", "binary tree", "bst", "avl tree",
        "heap", "priority queue", "stack", "queue", "hash map", "hash table",
        "trie", "segment tree", "fenwick tree", "disjoint set", "union find",
    ],
    "Algorithms": [
        "algorithm", "sorting", "quicksort", "mergesort", "binary search",
        "two pointer", "sliding window", "divide and conquer", "greedy",
        "backtracking", "recursion", "time complexity", "big o",
        "space complexity", "amortized",
    ],
    "Databases": [
        "sql", "database", "mysql", "postgresql", "nosql", "mongodb",
        "redis", "indexing", "query optimization", "join", "transaction",
        "acid", "normalization", "schema", "orm", "sqlite",
    ],
    "Networking": [
        "computer network", "tcp", "udp", "http", "https", "dns",
        "ip address", "routing", "osi model", "socket", "rest api",
        "websocket", "grpc", "load balancer", "cdn", "bandwidth",
    ],
    "System Design": [
        "system design", "scalability", "microservices", "api design",
        "load balancing", "caching", "message queue", "kafka", "rabbitmq",
        "distributed system", "cap theorem", "consistency", "availability",
        "sharding", "replication", "docker", "kubernetes",
    ],
    "Python": [
        "python tutorial", "python programming", "pandas", "numpy",
        "asyncio", "flask", "django", "fastapi", "python documentation",
        "pip install", "virtualenv", "list comprehension",
    ],
}

DISTRACTION_KEYWORDS: List[str] = [
    "youtube", "netflix", "instagram", "facebook", "twitter", "reddit",
    "tiktok", "twitch", "gaming", "steam", "spotify", "whatsapp",
    "snapchat", "meme", "entertainment", "movie", "show", "series",
    "funny", "prank", "vine", "shorts", "reels",
]

BREAK_KEYWORDS: List[str] = [
    "clock", "timer", "stopwatch", "calendar", "notes", "to-do",
    "meditation", "calm", "headspace",
]

LEARNING_APPS: Dict[str, str] = {
    "code": "active_learning",
    "vscode": "active_learning",
    "pycharm": "active_learning",
    "intellij": "active_learning",
    "vim": "active_learning",
    "nvim": "active_learning",
    "emacs": "active_learning",
    "jupyter": "active_learning",
    "terminal": "active_learning",
    "iterm": "active_learning",
    "bash": "active_learning",
    "zsh": "active_learning",
    "leetcode": "active_learning",
    "hackerrank": "active_learning",
    "codeforces": "active_learning",
    "sublime": "active_learning",
    "atom": "active_learning",
    "pdf": "passive_learning",
    "evince": "passive_learning",
    "okular": "passive_learning",
    "preview": "passive_learning",
    "acrobat": "passive_learning",
    "anki": "active_learning",
    "notion": "reference",
    "obsidian": "reference",
    "chrome": "unknown",
    "firefox": "unknown",
    "safari": "unknown",
    "edge": "unknown",
    "brave": "unknown",
    "opera": "unknown",
}

LEARNING_SITES: Dict[str, str] = {
    "coursera": "passive_learning",
    "udemy": "passive_learning",
    "edx": "passive_learning",
    "khanacademy": "passive_learning",
    "pluralsight": "passive_learning",
    "linkedin learning": "passive_learning",
    "skillshare": "passive_learning",
    "mit opencourseware": "passive_learning",
    "freecodecamp": "active_learning",
    "leetcode": "active_learning",
    "hackerrank": "active_learning",
    "codeforces": "active_learning",
    "geeksforgeeks": "reference",
    "stackoverflow": "reference",
    "github": "reference",
    "docs.python": "reference",
    "developer.mozilla": "reference",
    "medium": "passive_learning",
    "towardsdatascience": "passive_learning",
    "arxiv": "passive_learning",
    "wikipedia": "reference",
}


# ─────────────────────────────────────────────
# CLASSIFICATION LOGIC
# ─────────────────────────────────────────────

def classify_window(app_name: str, window_title: str) -> Tuple[str, str]:
    """
    Returns (topic, activity_type) from app name + window title.
    This is FEATURE EXTRACTION only — not decision logic.
    """
    app_lower = app_name.lower().strip()
    title_lower = window_title.lower().strip()
    combined = f"{app_lower} {title_lower}"

    # Check distraction first (fast path)
    for kw in DISTRACTION_KEYWORDS:
        if kw in combined:
            return ("none", "distraction")

    # Check break apps
    for kw in BREAK_KEYWORDS:
        if kw in combined and "terminal" not in combined:
            return ("none", "break")

    # Determine activity type from app
    activity_type = "unknown"
    for app_key, atype in LEARNING_APPS.items():
        if app_key in app_lower:
            activity_type = atype
            break

    # Refine from window title (URL / site name)
    if activity_type in ("unknown", "reference"):
        for site, site_type in LEARNING_SITES.items():
            if site in title_lower:
                activity_type = site_type
                break

    # Detect topic from window title (and app)
    topic = _detect_topic(combined)

    # If browser with no known learning site → could be distraction
    if activity_type == "unknown" and topic == "none":
        # Check if URL/title suggests general browsing
        browser_apps = {"chrome", "firefox", "safari", "edge", "brave", "opera"}
        if any(b in app_lower for b in browser_apps):
            return ("none", "distraction")

    return (topic, activity_type if activity_type != "unknown" else "passive_learning")


def _detect_topic(text: str) -> str:
    """Match text against topic keyword taxonomy. Returns topic name or 'none'."""
    text_lower = text.lower()
    best_topic = "none"
    best_count = 0

    for topic, keywords in TOPIC_KEYWORDS.items():
        count = sum(1 for kw in keywords if kw in text_lower)
        if count > best_count:
            best_count = count
            best_topic = topic

    return best_topic


def format_duration(seconds: float) -> str:
    """Human-readable duration string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def get_skill_label(belief_low: float, belief_medium: float, belief_high: float) -> str:
    """Return dominant skill label with confidence."""
    beliefs = [belief_low, belief_medium, belief_high]
    labels = ["Beginner", "Intermediate", "Advanced"]
    idx = int(max(range(3), key=lambda i: beliefs[i]))
    conf = beliefs[idx]
    return f"{labels[idx]} ({conf*100:.0f}%)"


def activity_type_label(atype: str) -> str:
    labels = {
        "active_learning": "🟢 Active Learning",
        "passive_learning": "🔵 Passive Learning",
        "reference": "📖 Reference",
        "distraction": "🔴 Distraction",
        "break": "☕ Break",
        "unknown": "⚪ Unknown",
    }
    return labels.get(atype, atype)
