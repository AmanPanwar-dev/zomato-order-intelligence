import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?\d{10}(?!\d)")
LINK = re.compile(r"https?://[^\s]+")


def _link(m):
    host = urlparse(m.group(0)).netloc.lower()
    return m.group(0) if host in ALLOWED_DOMAINS else "[link removed]"


def clean_output(text):
    text = EMAIL.sub("[email hidden]", text)
    text = CARD.sub("[card hidden]", text)       # cards first, so they are not read as phones
    text = PHONE.sub("[phone hidden]", text)
    return LINK.sub(_link, text)