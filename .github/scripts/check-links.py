#!/usr/bin/env python3
"""Check that the links between the pages of a website lead to a page (not that the rest of the web does).

Usage: .github/scripts/check-links.py <folder>
"""

import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


def main(folder):
    """Print each link that leads nowhere; return the exit status."""
    pages = sorted(folder.rglob("*.html"))
    dead = set()
    for page in pages:
        for link in re.findall(r"""<a\b[^>]*\bhref=["']([^"']*)["']""", page.read_text(encoding="utf-8")):
            url = urlsplit(link)
            if url.scheme or url.netloc or not url.path:
                continue
            # The 404 page's links count from the top, as it is shown for an address in any folder.
            start = folder if url.path.startswith("/") else page.parent
            if not (start / unquote(url.path).lstrip("/")).exists():
                dead.add(f"check-links: {page.relative_to(folder)}: {link} leads nowhere")
    print(*sorted(dead), f"check-links: {len(pages)} pages, {len(dead)} links that lead nowhere", sep="\n")
    return 1 if dead or not pages else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
