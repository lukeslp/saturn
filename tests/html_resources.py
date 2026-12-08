"""Inspect references in exported HTML without executing scripts."""

from html.parser import HTMLParser
from urllib.parse import urlsplit


class ReportResources(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.assets = []
        self.external_urls = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "script" and values.get("src"):
            self.assets.append(values["src"])
        if tag == "link" and "stylesheet" in (values.get("rel") or "").split():
            self.assets.append(values.get("href"))
        for name, value in attrs:
            if name in {"src", "href"} and value:
                url = urlsplit(value)
                if url.netloc and url.scheme in {"http", "https", ""}:
                    self.external_urls.append(value)
