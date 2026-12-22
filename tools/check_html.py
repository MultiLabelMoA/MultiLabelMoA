"""Structural validation of REPORT.html using only the stdlib."""
import re
from collections import Counter
from html.parser import HTMLParser

P = r"E:\Desktop\大三上\ML\MultiLabelsMoA\REPORT.html"
s = open(P, encoding="utf-8").read()

VOID = {"br", "img", "meta", "link", "hr", "input"}


class Check(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = []
        self.tables = []      # list of list-of-column-counts
        self.cur_table = None
        self.classes = set()
        self.imgs = 0
        self.h2 = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if d.get("class"):
            self.classes.update(d["class"].split())
        if tag == "img":
            self.imgs += 1
        if tag == "table":
            self.cur_table = []
            self.tables.append(self.cur_table)
        if tag == "tr" and self.cur_table is not None:
            self.cur_table.append(0)
        if tag in ("td", "th") and self.cur_table:
            self.cur_table[-1] += 1
        if tag == "h2":
            self.h2.append("")
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack:
            self.errors.append(f"extra </{tag}>")
            return
        if self.stack[-1] != tag:
            self.errors.append(f"mismatch: open <{self.stack[-1]}> vs close </{tag}>")
            # 尝试恢复
            if tag in self.stack:
                while self.stack and self.stack[-1] != tag:
                    self.stack.pop()
                if self.stack:
                    self.stack.pop()
        else:
            self.stack.pop()

    def handle_data(self, data):
        if self.h2 and not self.h2[-1].strip() and data.strip():
            self.h2[-1] = data.strip()


c = Check()
c.feed(s)
print("unclosed tags:", c.stack if c.stack else "none")
print("errors:", c.errors[:5] if c.errors else "none")

bad_tables = [(i, sorted(set(t))) for i, t in enumerate(c.tables) if len(set(t)) > 1]
print(f"tables: {len(c.tables)}, inconsistent column counts: {bad_tables if bad_tables else 'none'}")

style = re.search(r"<style>(.*?)</style>", s, re.S).group(1)
defined = set(re.findall(r"\.([a-zA-Z][\w-]*)", style))
used = c.classes
missing = sorted(used - defined)
print("classes used but undefined:", missing if missing else "none")

print("h2 sections:", c.h2)
print("img tags:", c.imgs, "| base64:", s.count("data:image/png;base64,"))

body = re.sub(r"<script.*?</script>|<style.*?</style>", "", s, flags=re.S)
body = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]+", "", body)
text = re.sub(r"<[^>]+>", " ", body)
words = text.split()
print("visible words:", len(words))
print("stray braces in text:", text.count("{"), text.count("}"))
print("first 120 chars:", " ".join(words[:40]))
