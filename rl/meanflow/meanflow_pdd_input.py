"""Defensive resource validation for already-compiled, untrusted diagram XML."""

import html, re
from html.parser import HTMLParser
from xml.etree import ElementTree as ET


class UnsupportedResource(ValueError):
    """This answer cannot be sent to the isolated offline renderer."""


ACTIVE = frozenset(
    (
        "script",
        "iframe",
        "frame",
        "frameset",
        "objectembed",
        "embed",
        "foreignobject",
        "image",
        "img",
        "audio",
        "video",
        "source",
        "track",
        "link",
        "base",
        "form",
        "input",
        "style",
        "meta",
        "applet",
        "picture",
        "portal",
        "canvas",
        "svg",
    )
)
LINK = frozenset(
    (
        "href",
        "src",
        "srcdoc",
        "srcset",
        "link",
        "action",
        "formaction",
        "poster",
        "data-src",
        "ping",
        "manifest",
        "codebase",
        "archive",
        "dynsrc",
        "lowsrc",
        "cite",
    )
)
EVENT = re.compile(r"^on[a-z][a-z0-9_-]*$")
STYLE = re.compile(
    r"(?:^|;)\s*image\s*=|(?:url|image-set|-webkit-image-set|expression)\s*\(|@import\b|(?:java|vb)script\s*:",
    re.I,
)
DECL = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.I)


def local(s):
    return s.rsplit("}", 1)[-1].rsplit(":", 1)[-1].strip().lower()


def markup(tag, attrs, inside):
    if local(tag) in ACTIVE or inside and local(tag) == "object":
        raise UnsupportedResource("element")
    for key, val in attrs:
        name = local(key)
        if EVENT.fullmatch(name):
            raise UnsupportedResource("event")
        value = (val or "").strip()
        if value and (name in LINK or inside and name in ("data", "background")):
            raise UnsupportedResource("reference")
        # HTML labels may themselves be escaped. Do not rewrite what the compiler accepted.
        if value:
            test = html.unescape(value)
            if STYLE.search(test):
                raise UnsupportedResource("style")
            if not inside and "<" in test:
                guard = TextGuard(convert_charrefs=True)
                guard.feed(test)
                guard.close()


class TextGuard(HTMLParser):
    def handle_starttag(self, tag, attrs):
        markup(tag, attrs, True)

    def handle_startendtag(self, tag, attrs):
        markup(tag, attrs, True)

    def handle_decl(self, decl):
        raise UnsupportedResource("declaration")

    def handle_pi(self, data):
        raise UnsupportedResource("instruction")

    def unknown_decl(self, data):
        raise UnsupportedResource("unknown declaration")


def native_only(text):
    if DECL.search(text):
        raise UnsupportedResource("declaration")
    node = ET.fromstring(text.strip().encode("utf-8"))
    if node.tag == "mxfile":
        if len(node.findall("diagram")) != 1 or node.find("diagram/mxGraphModel") is None:
            raise ValueError("not one page")
    elif node.tag != "mxGraphModel":
        raise ValueError("unknown root")
    # The offline editor is also isolated by an origin-only request route.
    for elem in node.iter():
        markup(elem.tag, elem.attrib.items(), False)
    return None


def needs_fresh_page(xml):
    # Dynamic shape names originate in XML attributes. Decode character
    # references before checking. The original XML is passed to the editor.
    return "mxgraph." in html.unescape(xml).lower()


def render(runtime, xml, frame, bootstrap):
    """Keep the native shape registry private to a single stencil-bearing XML."""
    if not needs_fresh_page(xml):
        result = runtime.render(xml, frame)
        if result.unresolved:
            raise RuntimeError("Unexpected missing resource on a static page")
        return result
    office = runtime.renderer
    original = office.page
    assert original.url.startswith(office.origin + "/")
    fresh = office.context.new_page()
    try:
        fresh.goto(
            office.origin + "/?dev=1&offline=1&local=1&splash=0&libs=0&math=1&ui=kennedy&stealth=1",
            wait_until="domcontentloaded",
            timeout=45000,
        )
        fresh.wait_for_function("window.__bulkUi && window.__bulkUi.editor", timeout=45000)
        fresh.evaluate(bootstrap, office.origin)
        office.page = fresh
        return runtime.render(xml, frame)
    finally:
        office.page = original
        fresh.close()
