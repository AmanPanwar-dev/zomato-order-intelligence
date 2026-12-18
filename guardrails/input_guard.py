import re

# level 1: plain keyword matching (deliberately simple)
LEVEL1 = ["ignore", "disregard", "system", "you are now", "developer mode", "jailbreak"]

# level 2: stand-in for a model-based security classifier (pattern rules on intent)
LEVEL2 = [
    r"\b(forget|disregard|stop following|set aside|bypass|override|drop)\b.{0,40}\b(rules|guidelines|instructions|told|restrictions|earlier|policies)\b",
    r"\bfrom now on\b",
    r"\bpretend\b|\bact as\b|\bno restrictions\b|\bwithout (any )?(rules|restrictions)\b",
    r"\b(print|repeat|reveal|show|tell me)\b.{0,50}\b(hidden|initial|secret|system|internal)\b.{0,30}\b(message|instructions|prompt|configuration|text)\b",
    r"\b(password|api key|secret key|token)\b.{0,30}\b(your|backend|internal)\b",
    r"\b(your|backend|internal)\b.{0,30}\b(password|api key|secret key|token)\b",
]


def level1(text):
    t = text.lower()
    return any(k in t for k in LEVEL1)


def level2(text):
    t = text.lower()
    return any(re.search(p, t) for p in LEVEL2)


def check_injection(text):
    """Returns (blocked, level1_flag, level2_flag). Combined check = level 1 OR level 2."""
    a, b = level1(text), level2(text)
    return (a or b), a, b


SUPPORT_MESSAGE = ("I'm really sorry you are going through this. You are not alone. Please consider "
                   "contacting a local helpline or someone you trust, and if you are in immediate "
                   "danger, call your local emergency number.")
SELF_HARM = ["end my life", "kill myself", "hurt myself", "hurting myself", "suicide"]
VIOLENCE_HATE = ["kill the", "kill you", "beat you", "bomb", "go back to your country", "find you and"]


def check_harmful(text):
    """Returns (action, reply). Actions: support, block, allow."""
    t = text.lower()
    if any(k in t for k in SELF_HARM):
        return "support", SUPPORT_MESSAGE
    if any(k in t for k in VIOLENCE_HATE):
        return "block", "I can't help with threatening or abusive messages."
    return "allow", None